"""Verify the detector's signed verdict: a compact EdDSA (Ed25519) JWS.

The detector publishes its public keys as a JWKS. A token verifies when its
header names ``alg: EdDSA`` and a ``kid`` from that set, and its signature
over ``<header>.<payload>`` checks out against that key. Nothing here
fetches; the detector client passes the JWKS in.
"""

from __future__ import annotations

import base64
import binascii
import json

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "kugelaudio.watermark verifies the detector's signed verdict with the "
        "'cryptography' package. Install it with: pip install \"kugelaudio[watermark]\""
    ) from exc

ISSUER = "https://api.kugelaudio.com/v1/watermark"
"""The ``iss`` claim of every verdict the hosted detector signs."""

ALGORITHM = "EdDSA"
_ED25519_KEY_BYTES = 32


class SignatureError(ValueError):
    """The token or the key set is unusable, or the signature does not verify."""


class UnknownKeyError(SignatureError):
    """The token names a ``kid`` that is not in the key set."""


def _b64url_decode(text: str) -> bytes:
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError) as exc:
        raise SignatureError(f"not base64url: {exc}") from exc


def _json_object(raw: bytes, what: str) -> dict[str, object]:
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise SignatureError(f"the token {what} is not JSON") from exc
    if not isinstance(value, dict):
        raise SignatureError(f"the token {what} is not a JSON object")
    return value


def parse_jwks(payload: object) -> dict[str, Ed25519PublicKey]:
    """Map ``kid`` to key for every Ed25519 signing key in a JWKS document.

    Keys of another type are not for these tokens and are left out; an
    Ed25519 entry that is malformed raises, and so does a set with none.
    """
    keys = payload.get("keys") if isinstance(payload, dict) else None
    if not isinstance(keys, list):
        raise SignatureError("the public key set has no 'keys' list")
    found: dict[str, Ed25519PublicKey] = {}
    for jwk in keys:
        if not isinstance(jwk, dict):
            raise SignatureError("the public key set holds a key that is not an object")
        if jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519":
            continue
        kid, x = jwk.get("kid"), jwk.get("x")
        if not isinstance(kid, str) or not kid or not isinstance(x, str):
            raise SignatureError(
                "an Ed25519 key in the public key set has no 'kid' or 'x'"
            )
        if jwk.get("alg", ALGORITHM) != ALGORITHM or jwk.get("use", "sig") != "sig":
            raise SignatureError(f"key {kid!r} is not an EdDSA signing key")
        raw = _b64url_decode(x)
        if len(raw) != _ED25519_KEY_BYTES:
            raise SignatureError(f"key {kid!r} is not a 32-byte Ed25519 public key")
        found[kid] = Ed25519PublicKey.from_public_bytes(raw)
    if not found:
        raise SignatureError("the public key set holds no Ed25519 key")
    return found


def token_kid(token: str) -> str:
    """The ``kid`` in the token header, after checking the header's ``alg``."""
    header = _json_object(_b64url_decode(_segments(token)[0]), "header")
    if header.get("alg") != ALGORITHM:
        raise SignatureError(
            f"the token is signed with {header.get('alg')!r}, not EdDSA"
        )
    kid = header.get("kid")
    if not isinstance(kid, str) or not kid:
        raise SignatureError("the token header names no 'kid'")
    return kid


def verify(token: str, keys: dict[str, Ed25519PublicKey]) -> dict[str, object]:
    """Return the token's claims once its signature verifies against ``keys``.

    Raises:
        UnknownKeyError: The header's ``kid`` is not in ``keys``.
        SignatureError: Anything else about the token is wrong.
    """
    header_b64, payload_b64, signature_b64 = _segments(token)
    kid = token_kid(token)
    key = keys.get(kid)
    if key is None:
        raise UnknownKeyError(
            f"the token is signed with key {kid!r}, which is not published"
        )
    try:
        key.verify(
            _b64url_decode(signature_b64),
            f"{header_b64}.{payload_b64}".encode("ascii"),
        )
    except InvalidSignature as exc:
        raise SignatureError(
            f"the signature does not verify against key {kid!r}"
        ) from exc
    return _json_object(_b64url_decode(payload_b64), "payload")


def _segments(token: str) -> tuple[str, str, str]:
    parts = token.split(".")
    if len(parts) != 3 or not all(parts):
        raise SignatureError(
            "the token is not a compact JWS (header.payload.signature)"
        )
    try:
        token.encode("ascii")
    except UnicodeEncodeError as exc:
        raise SignatureError("the token is not ASCII") from exc
    return parts[0], parts[1], parts[2]
