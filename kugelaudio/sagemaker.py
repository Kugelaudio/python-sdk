"""KugelAudio products on your own Amazon SageMaker endpoint.

``KugelAudio(sagemaker=SageMaker(region=..., enhance=...))`` sends
``client.enhance`` to the endpoint you deployed from AWS Marketplace, with your
AWS credentials. No KugelAudio API key is used and nothing is sent to
KugelAudio. Needs ``pip install "kugelaudio[sagemaker]"``; live streams also
need Python 3.12 or newer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Iterable,
    Iterator,
)
from contextlib import aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn

import httpx
from websockets.exceptions import ConnectionClosedError

from kugelaudio.audio import Audio, AudioStream
from kugelaudio.enhance import (
    EnhancedAudio,
    EnhanceResource,
    EnhanceSession,
    _begin_async,
    _check_model,
    _exchange_async,
    _require_audio,
    _stream_config,
    _stream_rate,
)
from kugelaudio.exceptions import (
    AuthenticationError,
    KugelAudioError,
    NotFoundError,
    RateLimitError,
    ValidationError,
    classify_http_response,
)
from kugelaudio.exceptions import ConnectionError as KugelAudioConnectionError

if TYPE_CHECKING:
    from kugelaudio.client import KugelAudio

logger = logging.getLogger("kugelaudio.sagemaker")

_INSTALL = 'pip install "kugelaudio[sagemaker]"'
#: The one model a Clarity endpoint holds; a file request carries no model name.
_FILE_MODEL = "clarity-1"
_STREAM_PATH = "invocations-bidirectional-stream"
_CLOSE_TIMEOUT_S = 5.0
#: The AWS package ends the request body in a task it gives no handle to;
#: closing the connection before that write logs a traceback for every stream.
_END_OF_INPUT_GRACE_S = 0.1


@dataclass(frozen=True)
class SageMaker:
    """Your SageMaker endpoints: the AWS region and one endpoint name per product.

    Credentials come from the standard AWS chain (environment variables, shared
    config and ``AWS_PROFILE``, or the role of the machine).

    Example:
        client = KugelAudio(
            sagemaker=SageMaker(region="eu-central-1", enhance="my-clarity")
        )
    """

    region: str
    """AWS region the endpoints run in, e.g. ``"eu-central-1"``."""
    enhance: str
    """Name of your Clarity endpoint, used by ``client.enhance``."""

    def __post_init__(self) -> None:
        for name in ("region", "enhance"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValidationError(f"SageMaker({name}=...) must be a non-empty string.")


class UnavailableOnSageMaker:
    """Stands in for a resource a SageMaker client does not have: any use raises,
    so no call ever falls back to the hosted KugelAudio API."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attribute: str) -> NoReturn:
        raise ValidationError(
            f"client.{self._name} is not available with sagemaker=: only "
            "client.enhance runs on your SageMaker endpoint. Use a separate "
            "KugelAudio(api_key=...) client for the hosted API."
        )


def _aws_error(e: Exception, endpoint: str) -> KugelAudioError:
    """The SDK's typed error for a ``boto3`` failure."""
    from botocore import exceptions as aws

    if isinstance(e, (aws.NoCredentialsError, aws.PartialCredentialsError)):
        return AuthenticationError(f"No usable AWS credentials: {e}.")
    if isinstance(e, aws.ClientError):
        response: dict[str, Any] = e.response  # botocore is untyped
        code = response["Error"]["Code"]
        message = response["Error"].get("Message", "")
        if code == "ModelError":
            # The container's own refusal, the same body the hosted API sends.
            return classify_http_response(
                httpx.Response(
                    response["OriginalStatusCode"],
                    content=response.get("OriginalMessage", "").encode(),
                )
            )
        if code in ("AccessDeniedException", "UnrecognizedClientException", "ExpiredTokenException"):
            return AuthenticationError(f"AWS refused the request: {message}")
        if code == "ThrottlingException":
            return RateLimitError(f"SageMaker throttled the request: {message}")
        if code == "ValidationError" and "not found" in message:
            return NotFoundError(f"SageMaker endpoint {endpoint!r} was not found: {message}")
        if code == "ValidationError":
            return ValidationError(f"SageMaker refused the request: {message}")
        return KugelAudioError(f"SageMaker request failed ({code}): {message}")
    return KugelAudioConnectionError(f"Could not reach SageMaker: {e}")


def _stream_error(e: object, endpoint: str) -> KugelAudioError:
    """The SDK's typed error for a failure of the live stream: the same type
    :func:`_aws_error` gives for the equivalent file failure."""
    from aws_sdk_sagemaker_runtime_http2 import models
    from smithy_core.exceptions import CallError

    if isinstance(e, models.ModelError) and e.original_status_code:
        return classify_http_response(
            httpx.Response(
                e.original_status_code,
                content=(e.original_message or "").encode(),
            )
        )
    detail = f"{type(e).__name__}: {e}"
    # An error AWS does not model carries its status and code only in the text.
    status_match = re.search(r"status: (\d{3})", detail) if isinstance(e, CallError) else None
    status = int(status_match.group(1)) if status_match else None
    if status == 429 or "Throttling" in detail:
        return RateLimitError(f"SageMaker throttled the stream: {detail}")
    if status in (401, 403) or any(
        sign in detail
        for sign in ("AccessDenied", "security token", "UnrecognizedClient", "ExpiredToken", "Signature")
    ):
        return AuthenticationError(f"AWS refused the stream: {detail}")
    if status == 404 or (
        (status == 400 or isinstance(e, models.InputValidationError)) and "not found" in detail
    ):
        return NotFoundError(f"SageMaker endpoint {endpoint!r} was not found: {detail}")
    if status == 400 or isinstance(e, models.InputValidationError):
        return ValidationError(f"SageMaker refused the stream: {detail}")
    if status is not None or isinstance(e, models.ServiceError):
        return KugelAudioError(f"The SageMaker stream failed: {detail}")
    return KugelAudioConnectionError(f"The SageMaker stream failed: {detail}")


async def _quietly(close: Awaitable[None]) -> None:
    try:
        await asyncio.wait_for(close, _CLOSE_TIMEOUT_S)
    except Exception as e:
        # KEEP-JUSTIFIED: cleanup of a stream that is finished or already
        # failed; its result or error has reached the caller.
        logger.debug("closing the SageMaker stream failed: %r", e)


async def _release(stream: Any, transport: Any) -> None:
    """Close a stream, answered or not, and the connection it ran on."""
    try:
        if stream is not None:
            # stream.close() would first wait for an answer that may never come.
            answered = stream.output_stream is not None
            await _quietly(stream.close() if answered else stream.input_stream.close())
            # RISK: the traceback returns if that write takes longer than this.
            await asyncio.sleep(_END_OF_INPUT_GRACE_S)
    finally:
        await _quietly(transport.close())


class _StreamSocket:
    """A SageMaker bidirectional stream as the ``send``/``recv`` socket the
    enhancement stream protocol speaks."""

    def __init__(self, stream: Any, events: Any, transport: Any, endpoint: str) -> None:
        # smithy's AsyncDuplexEventStream, its receiver and HTTP client, untyped here
        self._stream = stream
        self._events = events
        self._transport = transport
        self._endpoint = endpoint
        self._received = False

    async def send(self, message: str | bytes) -> None:
        from aws_sdk_sagemaker_runtime_http2.models import (
            RequestPayloadPart,
            RequestStreamEventPayloadPart,
        )

        part = RequestPayloadPart(
            bytes_=message.encode() if isinstance(message, str) else message,
            data_type="UTF8" if isinstance(message, str) else "BINARY",
            completion_state="COMPLETE",
        )
        try:
            await self._stream.input_stream.send(RequestStreamEventPayloadPart(value=part))
        except OSError as e:
            if not self._received:
                # This was the config, so no receive is running yet: ask why.
                await asyncio.wait_for(self.recv(), _CLOSE_TIMEOUT_S)
            # The stream is gone; the receive side reports why.
            raise ConnectionClosedError(None, None) from e

    async def recv(self) -> str | bytes:
        from aws_sdk_sagemaker_runtime_http2.models import ResponseStreamEventPayloadPart

        try:
            event = await self._events.receive()
        except Exception as e:
            raise _stream_error(e, self._endpoint) from e
        if event is None:
            raise KugelAudioConnectionError(
                "SageMaker closed the stream before all audio was enhanced."
            )
        if not isinstance(event, ResponseStreamEventPayloadPart):
            # An error event, or one this package version does not know.
            failure = getattr(event, "value", None)
            if failure is None:
                raise KugelAudioError(f"The SageMaker stream failed: {event}")
            raise _stream_error(failure, self._endpoint)
        self._received = True
        data: bytes = event.value.bytes_
        # RISK: a binary message is decoded as text if SageMaker stops labelling
        # response parts "BINARY"; the decode then raises.
        return data if event.value.data_type == "BINARY" else data.decode()

    async def close(self) -> None:
        await _release(self._stream, self._transport)


class SageMakerEnhanceResource(EnhanceResource):
    """``client.enhance`` on your own Clarity endpoint.

    :meth:`generate` takes one recording (at most 131 s and 6 MB, noise removal
    only); :meth:`stream` is one live connection per audio, at most 30 minutes,
    and also keeps only ``speaker``'s voice. :meth:`session` and
    :meth:`stream_sync` are not available.
    """

    def __init__(self, client: KugelAudio, config: SageMaker) -> None:
        super().__init__(client)
        try:
            import boto3
            from botocore.config import Config
        except ImportError as e:
            raise ImportError(f"sagemaker= needs the AWS packages: {_INSTALL}") from e
        self._config = config
        self._timeout = client._timeout
        self._aws = boto3.Session()
        self._runtime = self._aws.client(
            "sagemaker-runtime",
            region_name=config.region,
            # One attempt: a retried request that did succeed is billed twice.
            config=Config(
                connect_timeout=self._timeout,
                read_timeout=self._timeout,
                retries={"total_max_attempts": 1},
            ),
        )

    def _file_body(self, audio: Audio, model: str, speaker: Audio | None) -> bytes:
        _check_model(model)
        _require_audio(audio, "audio")
        if model != _FILE_MODEL:
            raise ValidationError(f'A Clarity endpoint serves model="{_FILE_MODEL}".')
        if speaker is not None:
            raise ValidationError(
                "speaker= is not available for recordings on SageMaker; use "
                "client.enhance.stream(..., speaker=...)."
            )
        return audio.data

    def _invoke(self, body: bytes) -> EnhancedAudio:
        from botocore import exceptions as aws

        try:
            answer = self._runtime.invoke_endpoint(
                EndpointName=self._config.enhance,
                ContentType="audio/wav",
                Accept="audio/wav",
                Body=body,
            )
            data = answer["Body"].read()
        except (aws.ClientError, aws.BotoCoreError) as e:
            raise _aws_error(e, self._config.enhance) from e
        return EnhancedAudio.from_wav(data)

    async def generate(
        self, audio: Audio, *, model: str, speaker: Audio | None = None
    ) -> EnhancedAudio:
        return await asyncio.to_thread(self._invoke, self._file_body(audio, model, speaker))

    def generate_sync(
        self, audio: Audio, *, model: str, speaker: Audio | None = None
    ) -> EnhancedAudio:
        return self._invoke(self._file_body(audio, model, speaker))

    async def prewarm(self) -> None:
        """Does nothing: your endpoint is always running."""

    def prewarm_sync(self) -> None:
        """Does nothing: your endpoint is always running."""

    def stream(
        self,
        audio: AudioStream | Iterable[bytes] | AsyncIterable[bytes],
        *,
        model: str,
        sample_rate: int | None = None,
        speaker: Audio | None = None,
    ) -> AsyncIterator[bytes]:
        _check_model(model)
        rate = _stream_rate(audio, sample_rate, allow_async=True)
        config = _stream_config(model, rate, speaker)
        if sys.version_info < (3, 12):
            raise KugelAudioError(
                "Live streams to SageMaker need Python 3.12 or newer (an AWS "
                "package requirement); client.enhance.generate() works here."
            )
        return self._live(config, audio)

    async def _live(self, config: dict, audio: Any) -> AsyncIterator[bytes]:
        socket = await self._open()
        try:
            await _begin_async(socket, config, self._timeout, reused=False)
            async with aclosing(_exchange_async(socket, config, audio)) as chunks:
                async for chunk in chunks:
                    yield chunk
        finally:
            await socket.close()

    async def _open(self) -> _StreamSocket:
        try:
            from aws_sdk_sagemaker_runtime_http2.aio.client import (
                AsyncSageMakerRuntimeHTTP2Client,
            )
            from aws_sdk_sagemaker_runtime_http2.aio.config import (
                AsyncSageMakerRuntimeHTTP2Config,
            )
            from smithy_http.aio.crt import AWSCRTHTTPClient
        except ImportError as e:
            raise ImportError(f"Live streams need the AWS packages: {_INSTALL}") from e
        keys = await asyncio.to_thread(self._credentials)
        transport = AWSCRTHTTPClient()
        stream = None
        try:
            config = await AsyncSageMakerRuntimeHTTP2Config.resolve(
                region=self._config.region,
                aws_access_key_id=keys.access_key,
                aws_secret_access_key=keys.secret_key,
                aws_session_token=keys.token,
                transport=transport,
            )
            client = AsyncSageMakerRuntimeHTTP2Client(config)
            stream = await asyncio.wait_for(
                client.invoke_endpoint_with_bidirectional_stream(
                    endpoint_name=self._config.enhance,
                    model_invocation_path=_STREAM_PATH,
                ),
                self._timeout,
            )
            # Wait for AWS's answer before sending: it loses what exceeds some
            # tens of kB sent earlier, such as a config with a speaker sample.
            _, events = await asyncio.wait_for(stream.await_output(), self._timeout)
        except BaseException as e:
            # Also on cancellation: nothing else knows about this stream yet.
            await _release(stream, transport)
            if isinstance(e, Exception):
                raise _stream_error(e, self._config.enhance) from e
            raise
        return _StreamSocket(stream, events, transport, self._config.enhance)

    def _credentials(self) -> Any:
        """Current keys from ``boto3``'s chain, so both paths sign as the same
        identity and temporary credentials are refreshed per stream."""
        from botocore import exceptions as aws

        try:
            credentials = self._aws.get_credentials()
            if credentials is None:
                raise aws.NoCredentialsError()
            return credentials.get_frozen_credentials()
        except aws.BotoCoreError as e:
            raise _aws_error(e, self._config.enhance) from e

    def session(self) -> EnhanceSession:
        raise ValidationError(
            "client.enhance.session() is not available with sagemaker=; call "
            "client.enhance.stream() for each audio."
        )

    def stream_sync(
        self,
        audio: AudioStream | Iterable[bytes],
        *,
        model: str,
        sample_rate: int | None = None,
        speaker: Audio | None = None,
    ) -> Iterator[bytes]:
        raise ValidationError(
            "client.enhance.stream_sync() is not available with sagemaker=; use "
            "the async client.enhance.stream()."
        )


__all__ = ["SageMaker"]
