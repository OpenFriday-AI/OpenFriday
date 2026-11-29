## Description
Provide a concise explanation of the changes introduced in this pull request. Include context, motivation, and references to related issues.

Fixes #(issue)

---

## Type of Change
- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature (non-breaking change adding functionality)
- [ ] Performance optimization (improving latency or frame rate)
- [ ] Documentation update
- [ ] CI/CD or build tooling enhancement
- [ ] Refactoring (no functional changes)

---

## Cross-Platform Verification
Please specify which operating systems and environments this change was verified on:
- [ ] Linux (Ubuntu/Debian) — Wayland
- [ ] Linux (Ubuntu/Debian) — X11
- [ ] Linux (Fedora/Arch)
- [ ] macOS (Apple Silicon M1-M4)
- [ ] macOS (Intel x86_64)
- [ ] Windows 10/11 (PowerShell/CMD)

---

## Architectural & Quality Checklist
Before submitting, please verify the following:

- [ ] **Python Syntax:** `python -m py_compile` passes across all modified files without error.
- [ ] **Lint & Style:** `flake8 --max-line-length=127 --extend-ignore=E203,W503 --count --statistics` passes.
- [ ] **Unit Tests:** `QT_QPA_PLATFORM=offscreen pytest -v tests/` passes with all tests green.
- [ ] **Model Downloader Dry-Run:** `python scripts/download_models.py --dry-run` succeeds.
- [ ] **Thread Separation:** No blocking I/O, audio streaming, or inference placed on the Qt main GUI thread.
- [ ] **Compositor Integrity:** Window movement respects native Wayland handoff (`windowHandle()->startSystemMove()`) with client-side fallback.
- [ ] **No Large Weights Committed:** Verified that no weights (`*.gguf`, `*.safetensors`) or files >1 GB are staged in Git.
- [ ] **Zero Telemetry & Offline-First:** Verified no cloud dependencies or telemetry are introduced.
