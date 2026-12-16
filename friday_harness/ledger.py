"""
Friday Harness - Workspace Snapshot & Run Ledger
================================================
Provides symlink-safe workspace filesystem snapshots with diffing, and an
append-only JSONL run ledger + atomic JSON report writer with secret redaction.
"""

import hashlib
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

from .safety import redact_secrets

SnapshotEntry = Tuple[bool, int, int, Optional[str]]

_MAX_HASH_BYTES = 5 * 1024 * 1024  # 5 MiB cap for per-file SHA-256 hashing
_SKIP_SNAPSHOT_DIRS = frozenset({
    ".git", "node_modules", "__pycache__", ".venv", "test_venv", ".pytest_cache",
})


def _is_within_root(path: Path, root: Path) -> bool:
    """Returns True if resolved path is equal to or inside root."""
    try:
        resolved = path.resolve()
        return resolved == root or resolved.is_relative_to(root)
    except OSError:
        return False


def _sha256_file(path: Path) -> Optional[str]:
    """Computes SHA-256 hex digest for a regular file, returning None on error."""
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


class WorkspaceSnapshot(dict):
    """
    Mapping of {rel_path: (is_dir, size, mtime_ns, sha256_or_none)} for a workspace root.
    Never follows symlinks pointing outside the root directory.
    """

    @classmethod
    def capture(
        cls,
        root_dir: Union[str, Path],
        max_files: int = 2000,
        exclude_paths: Optional[Iterable[Union[str, Path]]] = None,
    ) -> "WorkspaceSnapshot":
        """Captures a bounded, symlink-safe snapshot of files and directories under root_dir."""
        snapshot = cls()
        root = Path(root_dir).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            return snapshot

        excluded_resolved: List[Path] = []
        for ep in (exclude_paths or ()):
            if ep is not None:
                try:
                    excluded_resolved.append(Path(ep).expanduser().resolve())
                except OSError:
                    continue

        def _is_excluded(p: Path) -> bool:
            if not excluded_resolved:
                return False
            try:
                rp = p.resolve()
                return any(rp == ex or rp.is_relative_to(ex) for ex in excluded_resolved)
            except OSError:
                return False

        count = 0
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            current = Path(dirpath)
            if current.is_symlink() or not _is_within_root(current, root) or _is_excluded(current):
                dirnames[:] = []
                continue

            # Deterministic ordering & symlink filtering for child directories
            safe_dirs: List[str] = []
            for dname in sorted(dirnames):
                if dname in _SKIP_SNAPSHOT_DIRS:
                    continue
                dp = current / dname
                if dp.is_symlink():
                    # Never traverse symlinks, even if internal; skip external symlinks altogether
                    continue
                if not _is_within_root(dp, root) or _is_excluded(dp):
                    continue
                safe_dirs.append(dname)
                if count >= max_files:
                    continue
                try:
                    st = dp.lstat()
                    rel = dp.relative_to(root).as_posix()
                    snapshot[rel] = (True, 0, st.st_mtime_ns, None)
                    count += 1
                except OSError:
                    continue
            dirnames[:] = safe_dirs

            if count >= max_files:
                break

            for fname in sorted(filenames):
                if count >= max_files:
                    break
                fp = current / fname
                if fp.is_symlink():
                    # Never follow symlinks outside root; skip external symlink targets
                    if not _is_within_root(fp, root):
                        continue
                    try:
                        st = fp.lstat()
                        rel = fp.relative_to(root).as_posix()
                        snapshot[rel] = (False, st.st_size, st.st_mtime_ns, None)
                        count += 1
                    except OSError:
                        continue
                    continue

                try:
                    st = fp.lstat()
                    digest = _sha256_file(fp) if st.st_size <= _MAX_HASH_BYTES else None
                    rel = fp.relative_to(root).as_posix()
                    snapshot[rel] = (False, st.st_size, st.st_mtime_ns, digest)
                    count += 1
                except OSError:
                    continue

        return snapshot

    @staticmethod
    def diff(
        before: Mapping[str, SnapshotEntry],
        after: Mapping[str, SnapshotEntry],
    ) -> Dict[str, List[str]]:
        """Computes added, changed, deleted, and type_changed paths between two snapshots."""
        before_keys = set(before.keys())
        after_keys = set(after.keys())

        added = sorted(after_keys - before_keys)
        deleted = sorted(before_keys - after_keys)
        changed: List[str] = []
        type_changed: List[str] = []

        for key in sorted(before_keys & after_keys):
            b_entry = before[key]
            a_entry = after[key]
            if b_entry[0] != a_entry[0]:
                type_changed.append(key)
            elif not b_entry[0] and b_entry != a_entry:
                changed.append(key)

        return {
            "added": added,
            "changed": changed,
            "deleted": deleted,
            "type_changed": type_changed,
        }


class RunLedger:
    """Appends structured, secret-redacted JSONL events/rounds and writes atomic reports."""

    def __init__(
        self,
        run_id: Optional[str] = None,
        run_dir: Optional[Union[str, Path]] = None,
        base_dir: Optional[Union[str, Path]] = None,
        *,
        save_logs: bool = True,
        save_metrics: bool = True,
    ):
        self.save_logs = bool(save_logs)
        self.save_metrics = bool(save_metrics)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = run_id or f"run_{ts}_{uuid.uuid4().hex[:8]}"

        if run_dir is not None:
            self.run_dir = Path(run_dir).expanduser().resolve()
        else:
            if base_dir is not None:
                root = Path(base_dir).expanduser().resolve()
            else:
                root = Path.home() / ".friday" / "runs"
            try:
                root.mkdir(parents=True, exist_ok=True)
            except OSError:
                root = Path(tempfile.gettempdir()) / "friday_runs"
                root.mkdir(parents=True, exist_ok=True)
            self.run_dir = root / self.run_id

        self.run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.events_path = self.run_dir / "events.jsonl"
        self.rounds_path = self.run_dir / "rounds.jsonl"
        self.report_path = self.run_dir / "report.json"
        self.metrics_path = self.run_dir / "metrics.json"
        self.trajectory_path = self.run_dir / "trajectory.jsonl"

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _append_jsonl(self, path: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
        safe_payload = redact_secrets(payload)
        line = json.dumps(safe_payload, ensure_ascii=False, default=str)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return safe_payload

    def append_event(
        self,
        event_type: str,
        data: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> Optional[Dict[str, Any]]:
        """Appends a redacted structured event record to events.jsonl."""
        if not self.save_logs:
            return None
        record: Dict[str, Any] = {
            "timestamp": self._utc_now_iso(),
            "run_id": self.run_id,
            "event_type": event_type,
        }
        if data:
            record.update(data)
        if extra:
            record.update(extra)
        return self._append_jsonl(self.events_path, record)

    def append_round(
        self,
        round_data: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> Optional[Dict[str, Any]]:
        """Appends a redacted round summary record to rounds.jsonl."""
        if not self.save_logs:
            return None
        record: Dict[str, Any] = {
            "timestamp": self._utc_now_iso(),
            "run_id": self.run_id,
        }
        if round_data:
            record.update(round_data)
        if extra:
            record.update(extra)
        return self._append_jsonl(self.rounds_path, record)

    def append_trajectory(self, trajectory_dict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Appends a redacted trajectory record to trajectory.jsonl."""
        if not self.save_logs:
            return None
        record = dict(trajectory_dict)
        record.setdefault("timestamp", self._utc_now_iso())
        record.setdefault("run_id", self.run_id)
        return self._append_jsonl(self.trajectory_path, record)

    def _write_json_atomic(self, path: Path, payload: Dict[str, Any]) -> Path:
        """Atomically writes a secret-redacted JSON file via temp file + os.replace."""
        safe_payload = redact_secrets(payload)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=str(self.run_dir),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(safe_payload, fh, indent=2, ensure_ascii=False, default=str)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except Exception:
            try:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return path

    def write_report(self, report_dict: Dict[str, Any]) -> Optional[Path]:
        """Atomically writes a secret-redacted JSON report via temp file + os.replace."""
        if not self.save_logs:
            return None
        return self._write_json_atomic(self.report_path, report_dict)

    def write_metrics(self, metrics_dict: Dict[str, Any]) -> Optional[Path]:
        """Atomically writes secret-redacted run metrics to metrics.json."""
        if not self.save_metrics:
            return None
        return self._write_json_atomic(self.metrics_path, metrics_dict)
