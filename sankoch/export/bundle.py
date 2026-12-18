"""Ed25519-signed `.sbundle` builder and verifier with anti-rollback version check."""

from __future__ import annotations

import hashlib
import hmac
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

BUNDLE_MAGIC = b"SNK1"
# Header: magic(4s) + version(I) + device_id(32s) + sha256(32s) + num_rungs(I) + payload_len(I)
HEADER_FORMAT = ">4sI32s32sII"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
SIGNATURE_SIZE = 64


@dataclass
class BundleHeader:
    """Parsed `.sbundle` header."""

    magic: bytes
    version: int
    device_id: str
    payload_sha256: bytes
    num_rungs: int
    payload_len: int


def generate_signing_keypair() -> tuple[bytes, bytes]:
    """Generate an Ed25519 (private_raw_32B, public_raw_32B) keypair."""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_bytes = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_bytes = pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return priv_bytes, pub_bytes


def build_signed_bundle(
    device_id: str,
    version: int,
    rungs: list[dict[str, Any]],
    private_key_bytes: bytes,
    out_path: Path,
) -> Path:
    """Serialize ladder payload, hash with SHA-256, and sign with Ed25519."""
    if version < 1:
        raise ValueError("Bundle monotonic version must be >= 1.")
    dev_bytes = device_id.encode("utf-8")[:32].ljust(32, b"\x00")
    payload = json.dumps({"device": device_id, "rungs": rungs}, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    header = struct.pack(
        HEADER_FORMAT,
        BUNDLE_MAGIC,
        version,
        dev_bytes,
        digest,
        len(rungs),
        len(payload),
    )
    priv = Ed25519PrivateKey.from_private_bytes(private_key_bytes)
    sig = priv.sign(header + payload)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + payload + sig)
    return out_path


def verify_bundle(
    bundle_path: Path,
    public_key_bytes: bytes,
    min_version: int = 1,
    expected_device: str | None = None,
) -> tuple[BundleHeader, dict[str, Any]]:
    """Verify `.sbundle` framing, Ed25519 signature, SHA-256, and anti-rollback version."""
    raw = bundle_path.read_bytes()
    if len(raw) < HEADER_SIZE + SIGNATURE_SIZE:
        raise ValueError("Bundle truncated: smaller than header + signature.")

    header_bytes = raw[:HEADER_SIZE]
    magic, version, dev_raw, digest, num_rungs, payload_len = struct.unpack(
        HEADER_FORMAT, header_bytes
    )
    if magic != BUNDLE_MAGIC:
        raise ValueError(f"Invalid bundle magic: {magic!r}")
    if len(raw) != HEADER_SIZE + payload_len + SIGNATURE_SIZE:
        raise ValueError(
            f"Bundle length mismatch: expected {HEADER_SIZE + payload_len + SIGNATURE_SIZE}, "
            f"got {len(raw)}"
        )

    payload_bytes = raw[HEADER_SIZE : HEADER_SIZE + payload_len]
    sig_bytes = raw[HEADER_SIZE + payload_len :]

    pub = Ed25519PublicKey.from_public_bytes(public_key_bytes)
    try:
        pub.verify(sig_bytes, header_bytes + payload_bytes)
    except InvalidSignature as exc:
        raise ValueError("Ed25519 signature verification failed (bundle tampered).") from exc

    actual_digest = hashlib.sha256(payload_bytes).digest()
    if not hmac.compare_digest(actual_digest, digest):
        raise ValueError("SHA-256 payload digest mismatch.")

    if version < min_version:
        raise ValueError(
            f"Rollback detected: bundle version {version} < min_version {min_version}."
        )

    dev_str = dev_raw.rstrip(b"\x00").decode("utf-8", errors="replace")
    if expected_device is not None and dev_str != expected_device:
        raise ValueError(f"Device mismatch: expected {expected_device}, got {dev_str}")

    payload = json.loads(payload_bytes.decode("utf-8"))
    hdr = BundleHeader(
        magic=magic,
        version=version,
        device_id=dev_str,
        payload_sha256=digest,
        num_rungs=num_rungs,
        payload_len=payload_len,
    )
    return hdr, payload
