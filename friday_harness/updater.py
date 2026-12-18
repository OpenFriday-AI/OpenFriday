"""
Friday Harness — Decoupled App & Model Updater (Ed25519 + SHA-256 + Atomic Rollback)
====================================================================================
Implements `TECHNICAL_ARCHITECTURE.md` Section 7:

- Decoupled App vs. Model updates via signed `release-manifest.json`
- Ed25519 signature verification (when `cryptography` is installed or via custom
  verifier) + strict SHA-256 checksum verification
- Passive on-demand update checks (zero background polling in offline mode)
- Atomic model replacement with automatic rollback if backend health check fails
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass(frozen=True)
class ArtifactEntry:
    kind: str  # "app" | "model" | "mmproj"
    version: str
    filename: str
    url: str
    sha256: str
    size_bytes: int = 0


@dataclass(frozen=True)
class ReleaseManifest:
    schema_version: int
    published_at: str
    app: Optional[ArtifactEntry]
    models: Tuple[ArtifactEntry, ...]
    signature_ed25519_b64: str = ""

    def canonical_payload_bytes(self) -> bytes:
        body: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "published_at": self.published_at,
            "app": (
                {
                    "kind": self.app.kind,
                    "version": self.app.version,
                    "filename": self.app.filename,
                    "url": self.app.url,
                    "sha256": self.app.sha256,
                    "size_bytes": self.app.size_bytes,
                }
                if self.app
                else None
            ),
            "models": [
                {
                    "kind": m.kind,
                    "version": m.version,
                    "filename": m.filename,
                    "url": m.url,
                    "sha256": m.sha256,
                    "size_bytes": m.size_bytes,
                }
                for m in self.models
            ],
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReleaseManifest":
        app_raw = data.get("app")
        app_entry = (
            ArtifactEntry(
                kind="app",
                version=str(app_raw["version"]),
                filename=str(app_raw["filename"]),
                url=str(app_raw["url"]),
                sha256=str(app_raw["sha256"]).lower(),
                size_bytes=int(app_raw.get("size_bytes", 0)),
            )
            if isinstance(app_raw, dict)
            else None
        )
        models = tuple(
            ArtifactEntry(
                kind=str(m.get("kind", "model")),
                version=str(m["version"]),
                filename=str(m["filename"]),
                url=str(m["url"]),
                sha256=str(m["sha256"]).lower(),
                size_bytes=int(m.get("size_bytes", 0)),
            )
            for m in (data.get("models") or ())
            if isinstance(m, dict)
        )
        return cls(
            schema_version=int(data.get("schema_version", 1)),
            published_at=str(data.get("published_at", "")),
            app=app_entry,
            models=models,
            signature_ed25519_b64=str(data.get("signature_ed25519_b64", "")),
        )


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_sha256(path: Path, expected_hex: str) -> bool:
    if not path.is_file():
        return False
    return compute_file_sha256(path) == expected_hex.strip().lower()


def verify_manifest_signature(
    manifest: ReleaseManifest,
    public_key_bytes: bytes,
    *,
    verifier: Optional[Callable[[bytes, bytes, bytes], bool]] = None,
) -> bool:
    """
    Verify the manifest's Ed25519 signature over its canonical payload.
    Fails closed if signature is missing, malformed, or verification fails.
    """
    if not manifest.signature_ed25519_b64 or not public_key_bytes:
        return False
    try:
        sig = base64.b64decode(manifest.signature_ed25519_b64, validate=True)
    except Exception:
        return False
    payload = manifest.canonical_payload_bytes()

    if verifier is not None:
        return bool(verifier(public_key_bytes, payload, sig))

    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        pub = Ed25519PublicKey.from_public_bytes(public_key_bytes)
        pub.verify(sig, payload)
        return True
    except Exception:
        return False


def check_for_updates(
    manifest: ReleaseManifest,
    *,
    current_app_version: str,
    installed_model_versions: Dict[str, str],
) -> Dict[str, Any]:
    """
    Passive, decoupled comparison of app version vs. installed model versions.
    App patches never force model re-downloads.
    """
    app_update: Optional[ArtifactEntry] = None
    if manifest.app and manifest.app.version != current_app_version:
        app_update = manifest.app

    model_updates = [
        m
        for m in manifest.models
        if installed_model_versions.get(m.filename) != m.version
    ]
    return {
        "app_update_available": app_update is not None,
        "app_update": app_update,
        "model_updates_available": len(model_updates) > 0,
        "model_updates": model_updates,
    }


def atomic_install_model(
    staged_file: Path,
    target_path: Path,
    expected_sha256: str,
    *,
    health_check: Callable[[Path], bool],
) -> Tuple[bool, str]:
    """
    Verify SHA-256 of `staged_file`, atomically swap it into `target_path`,
    run `health_check(target_path)`, and automatically roll back to the prior
    file if verification or health check fails.
    """
    if not verify_sha256(staged_file, expected_sha256):
        return False, "SHA-256 mismatch on staged model file; update aborted."

    target_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path: Optional[Path] = None

    if target_path.exists():
        fd, tmp_backup = tempfile.mkstemp(
            prefix=f".{target_path.name}.bak.", dir=str(target_path.parent)
        )
        os.close(fd)
        backup_path = Path(tmp_backup)
        shutil.copy2(target_path, backup_path)

    try:
        os.replace(staged_file, target_path)
        healthy = bool(health_check(target_path))
        if not healthy:
            if backup_path and backup_path.exists():
                os.replace(backup_path, target_path)
            elif target_path.exists():
                target_path.unlink()
            return False, "Backend health check failed; atomically rolled back to previous model."
        if backup_path and backup_path.exists():
            backup_path.unlink()
        return True, "Model updated and verified."
    except Exception as exc:
        if backup_path and backup_path.exists():
            try:
                os.replace(backup_path, target_path)
            except Exception:
                pass
        return False, f"Atomic model install failed (rolled back): {exc}"
