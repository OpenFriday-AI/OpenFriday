"""
Phase 6 Tests — Telemetry Opt-In Gating, Passive Updater & Rollback, Observability Diagnostics
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

from friday_bridge.omni_adapter import FakeOmniAdapter
from friday_harness.runtime.service import FridayRuntimeService
from friday_harness.telemetry import TelemetryClient, TelemetryConfig
from friday_harness.updater import ArtifactEntry, ReleaseManifest


def test_telemetry_strictly_opt_in_zero_http_when_disabled():
    posted: List[Any] = []
    client = TelemetryClient(
        TelemetryConfig(
            endpoint="https://telemetry.example.invalid",
            share_crashes=False,
            share_usage=False,
            share_conversations=False,
        )
    )
    with patch("urllib.request.urlopen", side_effect=lambda *a, **k: posted.append((a, k))):
        assert client.send_usage(task_category="general", success=True) is False
        assert client.send_crash("boom") is False
    client.close()
    assert posted == []


def test_telemetry_install_id_persisted_only_when_opted_in():
    persisted: List[str] = []
    client = TelemetryClient(
        TelemetryConfig(
            endpoint="https://telemetry.example.invalid",
            share_usage=True,
            install_id="",
        ),
        on_install_id_generated=lambda new_id: persisted.append(new_id),
    )
    with patch.object(client, "_enqueue", return_value=True):
        assert client.send_usage(task_category="general", success=True) is True
    client.close()
    assert len(persisted) == 1 and len(persisted[0]) >= 32


def test_passive_updater_signature_and_atomic_rollback(tmp_path: Path):
    service = FridayRuntimeService(
        adapter=FakeOmniAdapter(),
        memory_db_path=tmp_path / "mem.db",
        project_root=tmp_path,
        enable_mcp=False,
    )
    service.start()
    try:
        manifest = ReleaseManifest(
            schema_version=1,
            published_at="2026-12-18T00:00:00Z",
            app=ArtifactEntry(
                kind="app",
                version="0.5.0",
                filename="openfriday-0.5.0.tar.gz",
                url="https://example.invalid/openfriday-0.5.0.tar.gz",
                sha256="a" * 64,
                size_bytes=1234,
            ),
            models=(
                ArtifactEntry(
                    kind="model",
                    version="1.2.0",
                    filename="lfm3-omni-2b.gguf",
                    url="https://example.invalid/lfm3.gguf",
                    sha256="b" * 64,
                    size_bytes=5678,
                ),
            ),
            signature_ed25519_b64=base64.b64encode(b"fake-sig").decode("ascii"),
        )

        # Reject invalid signature fail-closed
        bad = service.check_updates_passive(
            manifest,
            current_app_version="0.4.0",
            installed_model_versions={},
            public_key_bytes=b"pub",
            verifier=lambda pub, payload, sig: False,
        )
        assert bad["verified"] is False
        assert bad["app_update_available"] is False

        # Accept valid signature
        ok = service.check_updates_passive(
            manifest,
            current_app_version="0.4.0",
            installed_model_versions={"lfm3-omni-2b.gguf": "1.1.0"},
            public_key_bytes=b"pub",
            verifier=lambda pub, payload, sig: True,
        )
        assert ok["verified"] is True
        assert ok["app_update_available"] is True
        assert ok["model_updates_available"] is True

        # Atomic model install + rollback on failed health check
        target = tmp_path / "models" / "lfm3.gguf"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"OLD_GOOD_MODEL")

        staged = tmp_path / "staged.gguf"
        new_bytes = b"NEW_BROKEN_MODEL"
        staged.write_bytes(new_bytes)
        expected_sha = hashlib.sha256(new_bytes).hexdigest()

        installed, msg = service.install_model_update(
            staged,
            target,
            expected_sha,
            health_check=lambda p: False,
        )
        assert installed is False
        assert "rolled back" in msg.lower()
        assert target.read_bytes() == b"OLD_GOOD_MODEL"
    finally:
        service.shutdown()


def test_diagnostics_snapshot_shape(tmp_path: Path):
    service = FridayRuntimeService(
        adapter=FakeOmniAdapter(),
        memory_db_path=tmp_path / "mem.db",
        project_root=tmp_path,
        enable_mcp=False,
    )
    service.start()
    try:
        diag = service.diagnostics_snapshot()
        for key in ("telemetry_v2", "runtime", "capabilities", "mcp", "perception", "audio", "system"):
            assert key in diag
        assert "state_version" in diag["runtime"]
        assert "ui_mode" in diag["runtime"]
        assert "accepted_frames" in diag["perception"]
        assert "queued_playback_chunks" in diag["audio"]
    finally:
        service.shutdown()
