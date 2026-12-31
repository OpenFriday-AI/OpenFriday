# AGENTS.md — OpenFriday

## Core Philosophy
- **Fix root causes, not symptoms.** Never add retry band-aids, sleep hacks, or suppression comments without explicit human approval.
- **Leave the garden cleaner.** Do not copy legacy anti-patterns. If you touch a file with deprecated patterns, refactor them or flag them.
- **Verification is 70% of the job.** A task is complete only when runtime behavior is verified and proof artifacts are attached. Every bug fix must add the type, lint rule, or test that makes recurrence impossible.

## Repository Orientation
- **Feature Map:** [docs/FEATURE_MAP.md](docs/FEATURE_MAP.md) — source of truth for modules, state models, and verify targets.
- **Ecosystem Spec & Root Guide:** [../ARCHITECTURE.md](../ARCHITECTURE.md) · [../AGENTS.md](../AGENTS.md) · [docs/INSTALL.md](docs/INSTALL.md)
- **Verification CLI:** Run `test_venv/bin/python scripts/verify.py --help` (or active `.venv/bin/python` with `pip install -e ".[dev,voice]"`).

## Verification Requirements for PRs
1. Run `test_venv/bin/python scripts/verify.py all --simulate-macos-tmpdir` (static guardrails, `ruff`, `pyright`, headless `pytest` + `hypothesis`, `capture-bench`, and `runtime-proof`).
2. For UI/HUD or flow changes, capture proof artifacts via `scripts/verify.py runtime-proof --artifact-dir <dir>` (`hud_overlay_proof.png` + `runtime_state_trace.json`).
3. Attach verification proof and any new guardrails added to the PR description.

## Human Judgment & Product Taste
1. **OLED Minimalism & 60 FPS UI:** Keep chrome crisp, monochrome, and strictly off the Qt main thread — never block the GUI thread on capture, audio, or inference.
2. **System 0 Owns Deterministic Reflexes:** Keep VAD, barge-in, frame-diffing, coordinate scaling, capture (`p50 < 15 ms`), and `<100 ms` `GuiLease` override deterministic — never push reflexes onto the 2B LLM.
3. **Fail-Closed Safety:** Destructive or untrusted-data-triggered actions stay gated behind `PolicyBroker` and one-shot approvals; user input always wins.
4. **Cross-Platform Parity:** Treat Linux Wayland/X11, macOS, and Windows as first-class citizens; never trade portability for an OS-specific hack.
