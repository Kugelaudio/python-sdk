"""Verify audio through the hosted KugelAudio watermark detector."""

from __future__ import annotations

import hashlib
import io
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence, Union

import httpx

from .errors import (
    WatermarkAudioError,
    WatermarkDependencyError,
    WatermarkModelError,
    WatermarkRateLimitedError,
    WatermarkServiceError,
    WatermarkUploadNotAllowedError,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

DETECTOR_RATE = 24_000
MIN_SECONDS = 1.0
MAX_SECONDS = 40.0
PRESENCE_THRESHOLD = 0.5
_API_URL = "https://api.par.kugelaudio.com"
_ORIGIN = re.compile(
    r"https://(?:\[[0-9a-f:.]+\]|[\w-]+(?:\.[\w-]+)*\.?)(?::(?P<port>[0-9]{1,5}))?/?",
    re.IGNORECASE,
)
_MAX_BYTES = 20 * 1024 * 1024
# While the service changes its signing key, a key set can come from a replica or cache
# that does not list the verdict's key yet. Only the keys are fetched again.
_KEY_FETCHES = 5
_KEY_RETRY_SECONDS = 1.0
_VERDICTS = {"marked", "not_marked", "no_speech"}
_SIGNED_FIELDS = (
    "verdict", "marked", "confidence", "threshold", "speech_seconds",
    "detector", "content_sha256",
)

AudioLike = Union["np.ndarray", Sequence[float]]


@dataclass(frozen=True)
class WatermarkResult:
    """Verified verdict. The hosted detector does not report attribution or windows."""

    ai_generated: bool
    confidence: float
    customer_id: Optional[int]
    duration_seconds: float
    windows: Optional[int] = None
    verdict: Optional[str] = None
    threshold: Optional[float] = None
    speech_seconds: Optional[float] = None
    detector: Optional[str] = None
    content_sha256: Optional[str] = None
    checked_at: Optional[str] = None
    token: Optional[str] = None

    @property
    def marked(self) -> bool:
        return self.ai_generated


def validate_audio(
    audio: AudioLike, sample_rate: int, min_seconds: float = MIN_SECONDS
) -> "tuple[np.ndarray, float]":
    """Check a clip is scoreable and return ``(samples, duration_seconds)``.

    Split out from :meth:`WatermarkDetector.detect` so the contract can be
    exercised without any model. Every branch raises rather than coercing: an
    implicit downmix, pad, or integer rescale would quietly change the verdict
    the caller is about to act on.

    Raises:
        WatermarkAudioError: Audio is multi-channel, non-float, empty, or
            shorter than ``min_seconds`` or longer than ``MAX_SECONDS``.
    """
    import numpy as np

    samples = np.asarray(audio)
    if samples.ndim != 1:
        raise WatermarkAudioError(
            f"expected mono 1-D audio, got shape {samples.shape}. Select or "
            "mix down a channel explicitly — an implicit downmix would change "
            "the detector's verdict."
        )
    if not np.issubdtype(samples.dtype, np.floating):
        raise WatermarkAudioError(
            f"expected floating-point samples in [-1, 1], got dtype "
            f"{samples.dtype}. Divide integer PCM by its full-scale value "
            "first (e.g. int16 / 32768.0)."
        )
    if samples.size == 0:
        raise WatermarkAudioError("audio is empty")
    if not np.all(np.isfinite(samples)):
        raise WatermarkAudioError("audio samples must all be finite")
    peak = float(np.max(np.abs(samples)))
    if peak > 1.0:
        raise WatermarkAudioError(
            f"audio samples must be in [-1, 1], got peak magnitude {peak:.6g}"
        )
    if sample_rate <= 0:
        raise WatermarkAudioError(f"sample_rate must be positive, got {sample_rate}")

    duration = samples.size / float(sample_rate)
    if duration < min_seconds:
        raise WatermarkAudioError(
            f"clip is {duration:.3f}s; at least {min_seconds:.3f}s is needed for "
            "a reliable verdict."
        )
    _check_duration(duration)
    return samples, duration


class WatermarkDetector:
    """Upload a clip and verify the signed verdict using the service's public key.

    Args:
        allow_upload: Must be True before a clip is scored. Earlier releases scored
            on the caller's machine; this one sends the recording to KugelAudio.
        api_url: HTTPS origin of the detector.
        timeout: Seconds to wait for each response.
        http_client: Client to send with. Its TLS settings, proxies and hooks see the
            recording, so keep certificate verification on.

    Raises:
        ValueError: ``api_url`` is not an HTTPS origin.
    """

    def __init__(
        self,
        *,
        allow_upload: bool = False,
        api_url: str = _API_URL,
        timeout: float = 435.0,  # the hosted gateway waits up to 420 s
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._allow_upload = allow_upload
        self._api_url = _https_origin(api_url) + "/v1/watermark"
        self._timeout = timeout
        self._http_client = http_client

    def detect(
        self,
        audio: AudioLike,
        sample_rate: int,
        *,
        min_seconds: float = MIN_SECONDS,
    ) -> WatermarkResult:
        """Upload mono floating-point samples as a WAV file and verify the result.

        ``min_seconds`` can raise the detector's 1-second minimum, not lower it.
        """
        self._require_upload_allowed()
        soundfile = _load_dependencies()
        import numpy as np

        samples, duration = validate_audio(
            audio, sample_rate, max(MIN_SECONDS, min_seconds)
        )
        # The WAV holds 32-bit floats, and SoundFile takes no other width than 32 or 64.
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        with io.BytesIO() as payload:
            soundfile.write(payload, samples, sample_rate, format="WAV", subtype="FLOAT")
            return self._submit(payload.getvalue(), duration)

    def detect_file(
        self,
        path: Union[str, Path],
        *,
        min_seconds: float = MIN_SECONDS,
    ) -> WatermarkResult:
        """Upload the original audio file after checking its size and audio format.

        The file is sent byte for byte, including any metadata it holds.
        ``min_seconds`` can raise the detector's 1-second minimum, not lower it.
        """
        self._require_upload_allowed()
        min_seconds = max(MIN_SECONDS, min_seconds)
        soundfile = _load_dependencies()
        with Path(path).open("rb") as file:
            payload = file.read(_MAX_BYTES + 1)
        _check_size(payload)
        try:
            with soundfile.SoundFile(io.BytesIO(payload)) as audio:
                if audio.channels != 1:
                    raise WatermarkAudioError(
                        f"expected mono audio, got {audio.channels} channels"
                    )
                duration = len(audio) / audio.samplerate
                _check_duration(duration)
                if duration < min_seconds:
                    raise WatermarkAudioError(
                        f"clip is {duration:.3f}s; at least {min_seconds:.3f}s is needed"
                    )
                for block in audio.blocks(blocksize=65_536, dtype="float32"):
                    validate_audio(block, audio.samplerate, min_seconds=0)
        except soundfile.SoundFileError as exc:
            raise WatermarkAudioError(f"cannot read the audio: {exc}") from exc
        return self._submit(payload, duration)

    def _require_upload_allowed(self) -> None:
        if self._allow_upload is not True:
            raise WatermarkUploadNotAllowedError()

    def _submit(self, audio: bytes, duration: float) -> WatermarkResult:
        _check_size(audio)
        if self._http_client is not None:
            return self._request(self._http_client, audio, duration)
        with httpx.Client() as client:
            return self._request(client, audio, duration)

    def _request(
        self, client: httpx.Client, audio: bytes, duration: float
    ) -> WatermarkResult:
        try:
            response = client.post(
                self._api_url + "/detect",
                content=audio,
                headers={"Content-Type": "application/octet-stream"},
                timeout=self._timeout,
                follow_redirects=False,
            )
            if response.status_code in (413, 415, 422):
                raise WatermarkAudioError(f"detector refused audio (HTTP {response.status_code})")
            if response.status_code == 429:
                raise WatermarkRateLimitedError(response.headers.get("Retry-After"))
            response.raise_for_status()
            for _ in range(_KEY_FETCHES - 1):
                try:
                    return _verified_result(
                        response, self._fetch_keys(client), audio, duration
                    )
                except WatermarkModelError as exc:
                    if not _is_unknown_key(exc):
                        raise
                time.sleep(_KEY_RETRY_SECONDS)
            return _verified_result(response, self._fetch_keys(client), audio, duration)
        except httpx.HTTPError as exc:
            raise WatermarkServiceError(f"watermark detector request failed: {exc}") from exc

    def _fetch_keys(self, client: httpx.Client) -> httpx.Response:
        response = client.get(
            self._api_url + "/public-key",
            headers={"Cache-Control": "no-cache"},
            timeout=self._timeout,
            follow_redirects=False,
        )
        response.raise_for_status()
        return response


def _is_unknown_key(exc: WatermarkModelError) -> bool:
    from ._signature import UnknownKeyError

    return isinstance(exc.__cause__, UnknownKeyError)


def _https_origin(api_url: str) -> str:
    # Checked as supplied: httpx turns /x/.. into / and takes ports above 65535.
    match = _ORIGIN.fullmatch(api_url)
    if match is None or not 1 <= int(match["port"] or 443) <= 65_535:
        raise ValueError(
            "api_url must be an HTTPS origin such as https://api.example.com, "
            "without credentials, a path or a query"
        )
    try:
        return str(httpx.URL(api_url)).rstrip("/")
    except httpx.InvalidURL as exc:
        raise ValueError(f"api_url is not a valid URL: {exc}") from exc


def _check_duration(duration: float) -> None:
    if duration > MAX_SECONDS:
        raise WatermarkAudioError(
            f"clip is {duration:.3f}s; the hosted detector takes at most "
            f"{MAX_SECONDS:g} seconds. Check a shorter excerpt."
        )


def _check_size(audio: bytes) -> None:
    if len(audio) > _MAX_BYTES:
        raise WatermarkAudioError("audio exceeds the 20 MiB upload limit")


def _load_dependencies():
    try:
        import numpy  # noqa: F401
        import soundfile
        from . import _signature  # noqa: F401
    except ImportError as exc:
        raise WatermarkDependencyError(
            'Watermark detection requires pip install "kugelaudio[watermark]".'
        ) from exc
    return soundfile


def _check_number(body: dict[str, object], field: str, maximum: float) -> float:
    value = body[field]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= maximum
    ):
        raise ValueError(f"invalid {field}")
    return value


def _check_verdict(body: dict[str, object]) -> None:
    """Refuse a verdict whose fields have the wrong type or contradict each other."""
    confidence = _check_number(body, "confidence", 1.0)
    threshold = _check_number(body, "threshold", 1.0)
    _check_number(body, "speech_seconds", math.inf)
    if not isinstance(body["detector"], str) or not body["detector"]:
        raise ValueError("invalid detector")
    marked = body["marked"]
    if body["verdict"] not in _VERDICTS or marked is not (body["verdict"] == "marked"):
        raise ValueError("invalid watermark verdict")
    if marked is not (confidence > threshold):
        raise ValueError("confidence contradicts the watermark verdict")


def _verified_result(
    response: httpx.Response,
    key_response: httpx.Response,
    audio: bytes,
    duration: float,
) -> WatermarkResult:
    from ._signature import ISSUER, parse_jwks, verify

    try:
        body = response.json()
        if not isinstance(body, dict) or not isinstance(body.get("token"), str):
            raise ValueError("missing signed result")
        token = body["token"]
        claims = verify(token, parse_jwks(key_response.json()))
        if claims.get("iss") != ISSUER:
            raise ValueError("unexpected token issuer")
        if any(claims[field] != body[field] for field in _SIGNED_FIELDS):
            raise ValueError("signed claims do not match the response")
        if body["content_sha256"] != hashlib.sha256(audio).hexdigest():
            raise ValueError("result does not match the submitted audio")
        # Equal is not enough: in Python True == 1, so check both copies.
        _check_verdict(claims)
        _check_verdict(body)
        checked_at = datetime.fromisoformat(body["checked_at"].replace("Z", "+00:00"))
        if (
            checked_at.tzinfo is None
            or type(claims.get("iat")) is not int
            or claims["iat"] != int(checked_at.timestamp())
        ):
            raise ValueError("checked_at does not match the signed timestamp")
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise WatermarkModelError(f"could not verify watermark result: {exc}") from exc

    return WatermarkResult(
        ai_generated=body["marked"],
        confidence=body["confidence"],
        customer_id=None,
        duration_seconds=duration,
        verdict=body["verdict"],
        threshold=body["threshold"],
        speech_seconds=body["speech_seconds"],
        detector=body["detector"],
        content_sha256=body["content_sha256"],
        checked_at=body["checked_at"],
        token=token,
    )
