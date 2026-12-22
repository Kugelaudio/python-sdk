"""Typed errors for watermark detection."""

from __future__ import annotations


class WatermarkError(Exception):
    """Base class for every watermark-detection failure."""


class WatermarkDependencyError(WatermarkError):
    """The optional detection dependencies are not installed."""


class WatermarkAudioError(WatermarkError):
    """The supplied audio cannot be scored as given.

    Raised instead of silently coercing the input (downmixing channels,
    zero-padding a too-short clip, guessing an integer scale), because each
    of those changes the answer the detector returns.
    """


class WatermarkUploadNotAllowedError(WatermarkError):
    """The application has not agreed to send recordings to the hosted detector."""

    def __init__(self) -> None:
        super().__init__(
            "Watermark detection now runs on KugelAudio's hosted detector and uploads "
            "the recording. Nothing was sent. Pass WatermarkDetector(allow_upload=True) "
            "to allow it."
        )


class WatermarkModelError(WatermarkError):
    """The detector response or its signature could not be verified."""


class WatermarkServiceError(WatermarkError):
    """The hosted detector could not complete the request."""


class WatermarkRateLimitedError(WatermarkServiceError):
    """The hosted detector asked this caller to wait before trying again."""

    def __init__(self, retry_after: str | None) -> None:
        self.retry_after = retry_after
        super().__init__("watermark detector rate limit reached")


__all__ = [
    "WatermarkAudioError",
    "WatermarkDependencyError",
    "WatermarkError",
    "WatermarkModelError",
    "WatermarkRateLimitedError",
    "WatermarkServiceError",
    "WatermarkUploadNotAllowedError",
]
