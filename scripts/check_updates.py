#!/usr/bin/env python3
"""
Passive On-Demand Update Checker CLI for OpenFriday.
Reads a local release manifest JSON file, optionally verifies its Ed25519
signature, and reports available app/model updates without background polling.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from friday_harness.updater import ReleaseManifest, check_for_updates, verify_manifest_signature


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenFriday passive update checker")
    parser.add_argument("--manifest", required=True, help="Path to release manifest JSON file")
    parser.add_argument("--app-version", default="0.4.0", help="Current installed OpenFriday version")
    parser.add_argument("--pubkey-hex", default="", help="Optional Ed25519 public key (hex) for signature check")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest).expanduser().resolve()
    if not manifest_path.is_file():
        print(json.dumps({"error": f"Manifest not found: {manifest_path}"}), file=sys.stderr)
        return 2

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ReleaseManifest.from_dict(raw)

    if args.pubkey_hex:
        pub_bytes = bytes.fromhex(args.pubkey_hex.strip())
        if not verify_manifest_signature(manifest, pub_bytes):
            print(json.dumps({"verified": False, "error": "Signature verification failed."}), file=sys.stderr)
            return 1

    res = check_for_updates(
        manifest,
        current_app_version=args.app_version,
        installed_model_versions={},
    )
    out = {
        "verified": bool(args.pubkey_hex),
        "app_update_available": res["app_update_available"],
        "model_updates_available": res["model_updates_available"],
        "model_updates": [m.filename for m in res["model_updates"]],
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
