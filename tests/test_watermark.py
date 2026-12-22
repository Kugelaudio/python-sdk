"""Contract tests for the hosted watermark client."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import subprocess
import sys

import httpx
import numpy as np
import pytest
import soundfile
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from kugelaudio.watermark import (
    WatermarkAudioError,
    WatermarkDetector,
    WatermarkModelError,
    WatermarkRateLimitedError,
    WatermarkServiceError,
    WatermarkUploadNotAllowedError,
)
from kugelaudio.watermark import _detector
from kugelaudio.watermark._detector import validate_audio


def test_importing_the_base_sdk_stays_light() -> None:
    out = subprocess.run(
        [sys.executable, "-c", "import sys, kugelaudio; assert not "
         "{'torch', 'audioseal', 'numpy', 'cryptography'} & sys.modules.keys()"],
        capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr


def _segment(payload: bytes) -> str:
    return base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")


@pytest.mark.parametrize(
    ("verdict", "problem", "error"),
    [
        ("marked", None, None),
        ("not_marked", None, None),
        ("no_speech", None, None),
        ("marked", "audio", "submitted audio"),
        ("marked", "claim", "claims do not match"),
        ("marked", "signature", "signature does not verify"),
        ("marked", "timestamp", "signed timestamp"),
        ("marked", "issuer", "unexpected token issuer"),
    ],
)
def test_signed_result(tmp_path, verdict, problem, error) -> None:
    path = tmp_path / "speech.wav"
    soundfile.write(path, np.zeros(16_000), 16_000)
    key = Ed25519PrivateKey.generate()

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            assert request.url.path == "/v1/watermark/public-key"
            return httpx.Response(200, json={"keys": [{
                "kid": "test", "kty": "OKP", "crv": "Ed25519", "alg": "EdDSA",
                "x": _segment(key.public_key().public_bytes_raw()),
            }]})
        assert request.url.path == "/v1/watermark/detect"
        assert request.content == path.read_bytes()
        marked = verdict == "marked"
        body = {
            "verdict": verdict,
            "marked": marked,
            "confidence": 0.85 if marked else 0.15,
            "threshold": 0.5,
            "speech_seconds": 0.0 if verdict == "no_speech" else 1.0,
            "detector": "test-detector",
            "content_sha256": hashlib.sha256(
                b"other audio" if problem == "audio" else request.content
            ).hexdigest(),
        }
        claims = dict(body, iss=(
            "https://invalid.example" if problem == "issuer"
            else "https://api.kugelaudio.com/v1/watermark"
        ), iat=0)
        header = _segment(b'{"kid":"test","alg":"EdDSA"}')
        data = f"{header}.{_segment(json.dumps(claims).encode())}"
        signer = Ed25519PrivateKey.generate() if problem == "signature" else key
        body["token"] = f"{data}.{_segment(signer.sign(data.encode()))}"
        body["checked_at"] = (
            "1970-01-01T00:00:01Z" if problem == "timestamp" else "1970-01-01T00:00:00Z"
        )
        if problem == "claim":
            body["confidence"] = 0.01
        return httpx.Response(200, json=body)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        detector = WatermarkDetector(allow_upload=True, http_client=client)
        if error:
            with pytest.raises(WatermarkModelError, match=error):
                detector.detect_file(path)
            return
        result = detector.detect_file(path)
    assert result.verdict == verdict
    assert result.ai_generated is (verdict == "marked")
    assert result.marked == result.ai_generated
    assert result.customer_id is None
    assert result.duration_seconds == 1
    assert result.token


def test_a_clip_over_the_hosted_limit_is_refused_before_upload(tmp_path) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise AssertionError("the clip was uploaded")

    samples = np.zeros(41 * 16_000)
    path = tmp_path / "long.wav"
    soundfile.write(path, samples, 16_000)
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        detector = WatermarkDetector(allow_upload=True, http_client=client)
        with pytest.raises(WatermarkAudioError, match="at most 40 seconds"):
            detector.detect(samples, 16_000)
        with pytest.raises(WatermarkAudioError, match="at most 40 seconds"):
            detector.detect_file(path)


def _refuse_every_request(request: httpx.Request) -> httpx.Response:
    raise AssertionError("a request was sent")


def test_no_recording_is_sent_until_the_application_allows_it(tmp_path) -> None:
    path = tmp_path / "speech.wav"
    soundfile.write(path, np.zeros(16_000), 16_000)
    with httpx.Client(transport=httpx.MockTransport(_refuse_every_request)) as client:
        detector = WatermarkDetector(http_client=client)
        with pytest.raises(WatermarkUploadNotAllowedError, match="allow_upload=True"):
            detector.detect(np.zeros(16_000), 16_000)
        with pytest.raises(WatermarkUploadNotAllowedError, match="allow_upload=True"):
            detector.detect_file(path)


@pytest.mark.parametrize(
    "api_url",
    ["http://api.example.com", "api.example.com", "", "https://", "https://a:b@example.com",
     "https://example.com/v1", "https://example.com?x=1", "https://example.com#x",
     "https://example.com:port", "https://example.com:65536", "https://example.com:0",
     "https://example.com:-1", "https://example.com:", "https://example.com/x/..",
     "https://example.com/.", "https://example.com//", "https://example.com/%2e",
     "https://@example.com", "https://example.com\\@other.example", "https://a..example",
     "https://%2e%2e", "https://exa mple.com", "https://example.com\n", "https://[::g]",
     "https://[:::]"],
)
def test_only_an_https_origin_is_accepted(api_url) -> None:
    with httpx.Client(transport=httpx.MockTransport(_refuse_every_request)) as client:
        with pytest.raises(ValueError, match="api_url"):
            WatermarkDetector(
                allow_upload=True, api_url=api_url, http_client=client
            ).detect(np.zeros(16_000), 16_000)


@pytest.mark.parametrize(
    ("options", "origin"),
    [({}, "https://api.par.kugelaudio.com"),
     ({"api_url": "https://detector.example:8443/"}, "https://detector.example:8443"),
     ({"api_url": "https://detector.example:65535"}, "https://detector.example:65535"),
     ({"api_url": "HTTPS://Detector.Example"}, "https://detector.example"),
     ({"api_url": "https://[::1]:8443"}, "https://[::1]:8443")],
)
def test_the_recording_and_the_key_lookup_go_to_the_chosen_origin(options, origin) -> None:
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        return httpx.Response(200 if request.method == "POST" else 503)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(WatermarkServiceError):
            WatermarkDetector(allow_upload=True, http_client=client, **options).detect(
                np.zeros(16_000), 16_000
            )
    assert seen == [
        ("POST", f"{origin}/v1/watermark/detect"),
        ("GET", f"{origin}/v1/watermark/public-key"),
    ]


@pytest.mark.parametrize("dtype", ["float16", "<f4", ">f4", ">f8", "longdouble"])
def test_every_float_width_is_sent_as_the_same_samples(dtype) -> None:
    samples = np.tile([0.0, 0.5, -0.25, 1.0], 8_000).astype(dtype)[::2]

    def handle(request: httpx.Request) -> httpx.Response:
        sent, rate = soundfile.read(io.BytesIO(request.content), dtype="float32")
        assert rate == 16_000
        np.testing.assert_array_equal(sent, samples.astype(np.float32))
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(WatermarkServiceError):
            WatermarkDetector(allow_upload=True, http_client=client).detect(samples, 16_000)


@pytest.mark.parametrize("min_seconds", [0, 0.05, float("nan")])
def test_min_seconds_cannot_go_below_the_hosted_minimum(tmp_path, min_seconds) -> None:
    samples = np.zeros(15_999)
    path = tmp_path / "short.wav"
    soundfile.write(path, samples, 16_000)
    with httpx.Client(transport=httpx.MockTransport(_refuse_every_request)) as client:
        detector = WatermarkDetector(allow_upload=True, http_client=client)
        with pytest.raises(WatermarkAudioError, match="at least 1.000s"):
            detector.detect(samples, 16_000, min_seconds=min_seconds)
        with pytest.raises(WatermarkAudioError, match="at least 1.000s"):
            detector.detect_file(path, min_seconds=min_seconds)


@pytest.mark.parametrize("seconds", [1, 40])
def test_clips_at_the_hosted_limits_are_sent(tmp_path, seconds) -> None:
    samples = np.zeros(seconds * 16_000)
    path = tmp_path / "limit.wav"
    soundfile.write(path, samples, 16_000)
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        detector = WatermarkDetector(allow_upload=True, http_client=client)
        with pytest.raises(WatermarkServiceError):
            detector.detect(samples, 16_000)
        with pytest.raises(WatermarkServiceError):
            detector.detect_file(path)
    assert len(sent) == 2


def _detect_signed(changes: dict, *, returned: "dict | None" = None, published: str = "both"):
    """Detect a clip against a service that signs ``changes`` over a valid verdict.

    ``returned`` changes only the unsigned copy of the fields.
    """
    old, new = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    posts, key_fetches = [], []

    def jwk(kid: str, key: Ed25519PrivateKey) -> dict:
        return {"kid": kid, "kty": "OKP", "crv": "Ed25519", "alg": "EdDSA",
                "x": _segment(key.public_key().public_bytes_raw())}

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            key_fetches.append(request)
            has_old = published == "both" or (published == "later" and len(key_fetches) == 3)
            keys = [jwk("new", new)] + ([jwk("old", old)] if has_old else [])
            return httpx.Response(200, json={"keys": keys})
        posts.append(request)
        claims = {
            "verdict": "marked", "marked": True, "confidence": 0.85, "threshold": 0.5,
            "speech_seconds": 1.0, "detector": "test-detector",
            "content_sha256": hashlib.sha256(request.content).hexdigest(),
            "iss": "https://api.kugelaudio.com/v1/watermark", "iat": 0, **changes,
        }
        header = _segment(b'{"kid":"old","alg":"EdDSA"}')
        data = f"{header}.{_segment(json.dumps(claims).encode())}"
        body = {k: v for k, v in claims.items() if k not in ("iss", "iat")}
        body["token"] = f"{data}.{_segment(old.sign(data.encode()))}"
        body["checked_at"] = "1970-01-01T00:00:00Z"
        body.update(returned or {})
        return httpx.Response(200, content=json.dumps(body))

    try:
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            return WatermarkDetector(allow_upload=True, http_client=client).detect(
                np.zeros(16_000), 16_000
            )
    finally:
        assert len(posts) == 1
        assert len(key_fetches) == {"both": 1, "later": 3, "never": 5}[published]


@pytest.mark.parametrize(
    "changes",
    [
        {"confidence": "0.85"}, {"confidence": True}, {"confidence": 1.01},
        {"confidence": float("nan")}, {"confidence": None}, {"confidence": 0.5},
        {"threshold": -0.1}, {"threshold": 0.9}, {"threshold": "0.5"},
        {"speech_seconds": -1}, {"speech_seconds": float("inf")}, {"speech_seconds": "1"},
        {"detector": ""}, {"detector": 7}, {"marked": 1}, {"marked": False},
        {"verdict": "unknown"}, {"verdict": []}, {"verdict": "not_marked", "marked": False},
        {"iat": 0.0}, {"iat": False}, {"iat": "0"},
    ],
)
def test_a_signed_but_malformed_verdict_is_refused(changes) -> None:
    with pytest.raises(WatermarkModelError):
        _detect_signed(changes)


@pytest.mark.parametrize(
    ("signed", "returned"),
    [
        ({"marked": 1}, {"marked": True}),
        ({"confidence": True}, {"confidence": 1.0}),
        ({"confidence": 1.0}, {"confidence": True}),
        ({"speech_seconds": True}, {"speech_seconds": 1.0}),
    ],
)
def test_equal_values_of_the_wrong_type_are_refused_on_either_side(signed, returned) -> None:
    """In Python ``True == 1``, so comparing the two copies does not check their types."""
    with pytest.raises(WatermarkModelError):
        _detect_signed(signed, returned=returned)


def test_a_verdict_signed_before_a_key_rotation_verifies() -> None:
    assert _detect_signed({}).marked


def test_an_outdated_key_set_is_fetched_again_without_another_upload(monkeypatch) -> None:
    monkeypatch.setattr(_detector.time, "sleep", lambda seconds: None)
    assert _detect_signed({}, published="later").marked


def test_a_verdict_signed_with_an_unpublished_key_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(_detector.time, "sleep", lambda seconds: None)
    with pytest.raises(WatermarkModelError, match="not published"):
        _detect_signed({}, published="never")


def test_default_timeout_outlasts_the_hosted_gateway() -> None:
    """The gateway waits up to 420 s; a 40 s clip takes over 200 s to score."""

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"]["read"] > 420
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(WatermarkServiceError):
            WatermarkDetector(allow_upload=True, http_client=client).detect(np.zeros(16_000), 16_000)


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (307, WatermarkServiceError),
        (413, WatermarkAudioError),
        (415, WatermarkAudioError),
        (422, WatermarkAudioError),
        (429, WatermarkRateLimitedError),
        (503, WatermarkServiceError),
    ],
)
def test_service_errors(status, error_type) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.headers["Content-Type"] == "application/octet-stream"
        assert request.content[:4] == b"RIFF"
        return httpx.Response(
            status, headers={"Retry-After": "3", "Location": "https://other.invalid"}
        )

    with httpx.Client(transport=httpx.MockTransport(handle), follow_redirects=True) as client:
        with pytest.raises(error_type) as exc:
            WatermarkDetector(allow_upload=True, http_client=client).detect(np.zeros(16_000), 16_000)
    if status == 429:
        assert exc.value.retry_after == "3"


class TestValidateAudio:

    def test_rejects_multichannel_instead_of_downmixing(self) -> None:
        with pytest.raises(WatermarkAudioError, match="mono"):
            validate_audio(np.zeros((24_000, 2), dtype=np.float32), 24_000)

    def test_rejects_integer_pcm_instead_of_guessing_the_scale(self) -> None:
        with pytest.raises(WatermarkAudioError, match="int16"):
            validate_audio(np.zeros(24_000, dtype=np.int16), 24_000)


    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    def test_rejects_nonfinite_samples(self, value: float) -> None:
        samples = np.zeros(24_000, dtype=np.float32)
        samples[100] = value
        with pytest.raises(WatermarkAudioError, match="finite"):
            validate_audio(samples, 24_000)

    @pytest.mark.parametrize("value", [1.0001, -1.0001])
    def test_rejects_float_samples_outside_pcm_range(self, value: float) -> None:
        samples = np.zeros(24_000, dtype=np.float32)
        samples[100] = value
        with pytest.raises(WatermarkAudioError, match=r"\[-1, 1\]"):
            validate_audio(samples, 24_000)

    def test_rejects_a_clip_too_short_to_score_reliably(self) -> None:
        with pytest.raises(WatermarkAudioError, match="at least"):
            validate_audio(np.zeros(2_400, dtype=np.float32), 24_000)

    def test_min_seconds_override_is_honoured(self) -> None:
        _, duration = validate_audio(
            np.zeros(2_400, dtype=np.float32), 24_000, min_seconds=0.05
        )
        assert duration == pytest.approx(0.1)
