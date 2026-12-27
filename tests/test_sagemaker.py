"""``KugelAudio(sagemaker=...)``: ``client.enhance`` on your own endpoint.

File calls run against ``botocore``'s stubber; live streams against a fake
bidirectional stream speaking the Clarity container's protocol.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import wave
from typing import Any

import pytest

from kugelaudio import (
    AuthenticationError,
    KugelAudio,
    KugelAudioConnectionError,
    KugelAudioError,
    NotFoundError,
    RateLimitError,
    SageMaker,
    ValidationError,
    load_audio,
)

pytest.importorskip("boto3")

from botocore.response import StreamingBody
from botocore.stub import Stubber

LIVE = pytest.mark.skipif(sys.version_info < (3, 12), reason="live needs Python 3.12")


def _wav(pcm: bytes, rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(pcm)
    return buffer.getvalue()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> KugelAudio:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    return KugelAudio(sagemaker=SageMaker(region="eu-central-1", enhance="my-clarity"))


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "call.wav"
    path.write_bytes(_wav(b"\x01\x00" * 1600, 16000))
    return load_audio(path)


# ------------------------------------------------------------------ construction


@pytest.mark.parametrize(
    "extra",
    [{"api_key": "k"}, {"api_url": "https://x"}, {"region": "eu"}, {"telemetry": False}],
)
def test_hosted_settings_are_refused_with_sagemaker(extra: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="do not pass"):
        KugelAudio(sagemaker=SageMaker(region="eu-central-1", enhance="e"), **extra)


@pytest.mark.parametrize("field", ["region", "enhance"])
def test_empty_endpoint_settings_are_refused(field: str) -> None:
    settings = {"region": "eu-central-1", "enhance": "e", field: " "}
    with pytest.raises(ValidationError, match=field):
        SageMaker(**settings)


@pytest.mark.parametrize("name", ["tts", "asr", "voices", "models", "dictionaries"])
def test_other_resources_raise_instead_of_using_the_hosted_api(
    client: KugelAudio, name: str
) -> None:
    with pytest.raises(ValidationError, match=f"client.{name} is not available"):
        getattr(client, name).list  # noqa: B018


async def test_close(client: KugelAudio) -> None:
    client.close()
    await client.aclose()


# ------------------------------------------------------------------------- files


def _answer(data: bytes) -> dict[str, Any]:
    return {"Body": StreamingBody(io.BytesIO(data), len(data)), "ContentType": "audio/wav"}


async def test_generate_invokes_the_endpoint(client: KugelAudio, recording) -> None:
    clean = b"\x02\x00" * 2400
    with Stubber(client.enhance._runtime) as stub:
        stub.add_response(
            "invoke_endpoint",
            _answer(_wav(clean, 24000)),
            {
                "EndpointName": "my-clarity",
                "ContentType": "audio/wav",
                "Accept": "audio/wav",
                "Body": recording.data,
            },
        )
        result = await client.enhance.generate(recording, model="clarity-1")
        stub.assert_no_pending_responses()
    assert (result.audio, result.sample_rate) == (clean, 24000)


def test_generate_sync_invokes_the_endpoint(client: KugelAudio, recording) -> None:
    with Stubber(client.enhance._runtime) as stub:
        stub.add_response("invoke_endpoint", _answer(_wav(b"\x02\x00", 24000)))
        assert client.enhance.generate_sync(recording, model="clarity-1").audio


@pytest.mark.parametrize(
    "code, message, extra, error",
    [
        ("ValidationError", "Endpoint my-clarity of account 1 not found.", {}, NotFoundError),
        ("ValidationError", "Request body too large.", {}, ValidationError),
        ("AccessDeniedException", "not authorized", {}, AuthenticationError),
        ("ThrottlingException", "Rate exceeded", {}, RateLimitError),
        ("InternalFailure", "boom", {}, KugelAudioError),
        (
            "ModelError",
            "Received client error (400)",
            {
                "OriginalStatusCode": 400,
                "OriginalMessage": '{"detail": "audio is too long"}',
            },
            ValidationError,
        ),
    ],
)
def test_aws_errors_become_sdk_errors(
    client: KugelAudio,
    recording,
    code: str,
    message: str,
    extra: dict[str, Any],
    error: type[Exception],
) -> None:
    with Stubber(client.enhance._runtime) as stub:
        stub.add_client_error(
            "invoke_endpoint",
            service_error_code=code,
            service_message=message,
            modeled_fields=None,
            response_meta=None,
            http_status_code=400,
        )
        if extra:
            # The stubber only builds Error{Code, Message}; ModelError adds fields.
            stub._queue[-1]["response"][1].update(extra)
        with pytest.raises(error):
            client.enhance.generate_sync(recording, model="clarity-1")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"model": "clarity-2"}, "clarity-1"),
        ({"model": "clarity-1", "speaker": True}, "speaker"),
    ],
)
async def test_generate_refuses_what_a_file_request_cannot_carry(
    client: KugelAudio, recording, kwargs: dict[str, Any], match: str
) -> None:
    if kwargs.get("speaker"):
        kwargs["speaker"] = recording
    with pytest.raises(ValidationError, match=match):
        await client.enhance.generate(recording, **kwargs)


@pytest.mark.parametrize("call", ["session", "stream_sync"])
def test_unsupported_stream_calls_raise(client: KugelAudio, call: str) -> None:
    with pytest.raises(ValidationError, match="client.enhance.stream"):
        if call == "session":
            client.enhance.session()
        else:
            client.enhance.stream_sync([b""], model="clarity-1", sample_rate=16000)


# ------------------------------------------------------------------------- live


class _Endpoint:
    """A fake duplex stream: answers ``ready``, echoes audio, ``done`` on ``end``."""

    def __init__(self, refusal: dict[str, Any] | None = None, cut: bool = False) -> None:
        self.refusal = refusal
        self.cut = cut
        self.sent: list[tuple[str, bytes]] = []
        self.events: asyncio.Queue[Any] = asyncio.Queue()
        self.input_stream = self
        self.closed = False
        self.answered = False
        self.output_stream: Any = None

    def _reply(self, data: bytes, kind: str) -> None:
        from aws_sdk_sagemaker_runtime_http2.models import (
            ResponsePayloadPart,
            ResponseStreamEventPayloadPart,
        )

        part = ResponsePayloadPart(bytes_=data, data_type=kind, completion_state="COMPLETE")
        self.events.put_nowait(ResponseStreamEventPayloadPart(value=part))

    async def send(self, event: Any) -> None:
        # AWS loses a large message sent before its response headers arrived.
        assert self.answered, "sent before the endpoint answered"
        kind, data = event.value.data_type, event.value.bytes_
        self.sent.append((kind, data))
        if kind == "BINARY":
            self._reply(data, "BINARY")
            return
        message = json.loads(data)
        if message["type"] == "config":
            self._reply(json.dumps(self.refusal or {"type": "ready"}).encode(), "UTF8")
        elif self.cut:
            self.events.put_nowait(None)
        else:
            self._reply(b'{"type": "done"}', "UTF8")

    async def await_output(self) -> tuple[None, _Endpoint]:
        self.answered = True
        self.output_stream = self
        return None, self

    async def receive(self) -> Any:
        return await self.events.get()

    async def close(self) -> None:
        self.closed = True


def _serve(monkeypatch: pytest.MonkeyPatch, endpoint: _Endpoint) -> list[dict[str, Any]]:
    from aws_sdk_sagemaker_runtime_http2.aio.client import (
        AsyncSageMakerRuntimeHTTP2Client,
    )

    calls: list[dict[str, Any]] = []

    async def invoke(self: Any, **kwargs: Any) -> _Endpoint:
        calls.append({**kwargs, "region": self._config.region})
        return endpoint

    monkeypatch.setattr(
        AsyncSageMakerRuntimeHTTP2Client,
        "invoke_endpoint_with_bidirectional_stream",
        invoke,
    )
    return calls


async def _collect(client: KugelAudio, chunks: list[bytes]) -> bytes:
    out = bytearray()
    async for chunk in client.enhance.stream(
        chunks, model="clarity-1", sample_rate=16000
    ):
        out += chunk
    return bytes(out)


@LIVE
async def test_stream_speaks_the_container_protocol(
    client: KugelAudio, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint = _Endpoint()
    calls = _serve(monkeypatch, endpoint)
    chunks = [b"\x01\x00" * 160, b"\x02\x00" * 160]

    assert await _collect(client, chunks) == b"".join(chunks)

    assert calls == [
        {
            "endpoint_name": "my-clarity",
            "model_invocation_path": "invocations-bidirectional-stream",
            "region": "eu-central-1",
        }
    ]
    assert [kind for kind, _ in endpoint.sent] == ["UTF8", "BINARY", "BINARY", "UTF8"]
    assert json.loads(endpoint.sent[0][1])["sample_rate_hz"] == 16000
    assert json.loads(endpoint.sent[-1][1]) == {"type": "end"}
    assert endpoint.closed


@LIVE
async def test_stream_raises_the_containers_refusal(
    client: KugelAudio, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint = _Endpoint(refusal={"type": "error", "code": 400, "error": "bad config"})
    _serve(monkeypatch, endpoint)
    with pytest.raises(ValidationError, match="bad config"):
        await _collect(client, [b"\x00\x00"])
    assert endpoint.closed


@LIVE
async def test_stream_cut_before_done_is_an_error(
    client: KugelAudio, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _Endpoint(cut=True))
    with pytest.raises(KugelAudioConnectionError, match="before all audio"):
        await _collect(client, [b"\x00\x00"])


class _Unanswered(_Endpoint):
    """AWS never gives an answer: it fails, or keeps the caller waiting."""

    def __init__(self, failure: Exception | None) -> None:
        super().__init__()
        self.failure = failure
        self.waiting = asyncio.Event()

    async def await_output(self) -> tuple[None, _Endpoint]:
        self.waiting.set()
        if self.failure is not None:
            raise self.failure
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


def _transports_closed(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    from smithy_http.aio.crt import AWSCRTHTTPClient

    closed: list[Any] = []

    async def close(self: Any) -> None:
        closed.append(self)

    monkeypatch.setattr(AWSCRTHTTPClient, "close", close)
    return closed


@LIVE
async def test_stream_releases_its_connection_when_done(
    client: KugelAudio, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = _transports_closed(monkeypatch)
    _serve(monkeypatch, _Endpoint())
    await _collect(client, [b"\x00\x00"])
    assert len(closed) == 1


@LIVE
async def test_stream_releases_what_it_opened_when_aws_refuses(
    client: KugelAudio, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = _transports_closed(monkeypatch)
    endpoint = _Unanswered(OSError("reset"))
    _serve(monkeypatch, endpoint)
    with pytest.raises(KugelAudioConnectionError, match="reset"):
        await _collect(client, [b"\x00\x00"])
    assert endpoint.closed and len(closed) == 1


@LIVE
async def test_stream_releases_what_it_opened_when_cancelled(
    client: KugelAudio, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = _transports_closed(monkeypatch)
    endpoint = _Unanswered(None)
    _serve(monkeypatch, endpoint)
    task = asyncio.ensure_future(_collect(client, [b"\x00\x00"]))
    await endpoint.waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert endpoint.closed and len(closed) == 1


def _modeled(name: str, **fields: Any) -> Exception:
    from aws_sdk_sagemaker_runtime_http2 import models

    return getattr(models, name)(**fields)


def _unmodeled(status: int, code: str) -> Exception:
    from smithy_core.exceptions import CallError

    return CallError(message=f"Unknown error - status: {status} - id: x#{code}")


@LIVE
@pytest.mark.parametrize(
    "failure, error",
    [
        (lambda: _unmodeled(403, "AccessDeniedException"), AuthenticationError),
        (lambda: _unmodeled(403, "ExpiredTokenException"), AuthenticationError),
        (lambda: _unmodeled(429, "ThrottlingException"), RateLimitError),
        (lambda: _unmodeled(404, "NotFound"), NotFoundError),
        (
            lambda: _modeled("InputValidationError", message="Endpoint e not found."),
            NotFoundError,
        ),
        (lambda: _modeled("InputValidationError", message="bad"), ValidationError),
        (
            lambda: _modeled(
                "ModelError",
                message="client error",
                original_status_code=400,
                original_message='{"detail": "too long"}',
            ),
            ValidationError,
        ),
        (lambda: _modeled("ModelStreamError", message="boom"), KugelAudioError),
        (lambda: OSError("reset"), KugelAudioConnectionError),
    ],
)
@pytest.mark.parametrize("where", ["open", "config", "receive"])
async def test_stream_failures_become_sdk_errors(
    client: KugelAudio,
    monkeypatch: pytest.MonkeyPatch,
    failure: Any,
    error: type[Exception],
    where: str,
) -> None:
    raised = failure()

    class Failing(_Endpoint):
        async def await_output(self) -> tuple[None, _Endpoint]:
            if where == "open":
                raise raised
            return await super().await_output()

        async def send(self, event: Any) -> None:
            if where == "config":
                raise OSError("stream closed")
            await super().send(event)

        async def receive(self) -> Any:
            raise raised

    _serve(monkeypatch, Failing())
    with pytest.raises(error) as caught:
        await _collect(client, [b"\x00\x00"])
    assert type(caught.value) is error


@pytest.mark.skipif(sys.version_info >= (3, 12), reason="only older Python")
def test_stream_on_old_python_says_what_it_needs(client: KugelAudio) -> None:
    with pytest.raises(KugelAudioError, match="Python 3.12"):
        client.enhance.stream([b""], model="clarity-1", sample_rate=16000)
