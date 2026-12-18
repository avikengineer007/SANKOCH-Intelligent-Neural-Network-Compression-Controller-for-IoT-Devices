"""Dependency-free C codegen and Ed25519-signed `.sbundle` builder/verifier."""

from sankoch.export.bundle import (
    BUNDLE_MAGIC,
    BundleHeader,
    build_signed_bundle,
    generate_signing_keypair,
    verify_bundle,
)
from sankoch.export.codegen import generate_c_ladder_header

__all__ = [
    "BUNDLE_MAGIC",
    "BundleHeader",
    "build_signed_bundle",
    "generate_c_ladder_header",
    "generate_signing_keypair",
    "verify_bundle",
]
