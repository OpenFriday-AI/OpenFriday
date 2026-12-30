# Planned Legacy Cleanup: `FRIDAY_RUNTIME_ENGINE=legacy`

The shared persistent `FridayRuntimeService` (`FRIDAY_RUNTIME_ENGINE=runtime`) is the sole production execution path for both Docked Mode and Friday Mode. The `FRIDAY_RUNTIME_ENGINE=legacy` opt-out path and its companion Qt widgets remain only for targeted compatibility tests and should be removed in a dedicated cleanup PR.

## Files to Remove / Audit

### 1. Runtime Flag Plumbing
- `friday_harness/runtime/flags.py` — defines `RUNTIME_ENGINE_ENV = "FRIDAY_RUNTIME_ENGINE"`, `VALID_RUNTIME_ENGINES = ("legacy", "runtime")`, and `resolve_runtime_engine()`.
- `Interface/friday_ui/ui/desktop_window.py` — imports `resolve_runtime_engine` (line 44) and branches on it (line 428); also references `assistant_window` and `input_bar`. Remove the legacy branch and make `FridayRuntimeService` unconditional.

### 2. Legacy Qt UI Modules
Verify whether any widget is still imported by `desktop_window.py`, `desktop_view.py`, or `tray.py` before deleting:
- `Interface/friday_ui/ui/assistant_window.py`
- `Interface/friday_ui/ui/approval_card.py` *(only imported by `assistant_window.py` and `test_desktop_window.py`)*
- `Interface/friday_ui/ui/harness_card.py` *(only imported by `assistant_window.py`)*
- `Interface/friday_ui/ui/input_bar.py` *(imported by `assistant_window.py` and `desktop_window.py` — keep if `desktop_window.py` still uses it)*
- `Interface/friday_ui/ui/task_tabs.py` *(only imported by `assistant_window.py`)*
- `Interface/friday_ui/ui/theme_bridge.py` *(only imported by `assistant_window.py` and `tests/test_ui_state.py`)*
- `Interface/friday_ui/ui/tray.py` — remove any `assistant_window` references while keeping tray support for `desktop_window.py`.

### 3. Packaging & Tests
- `Interface/friday.spec` — drop PyInstaller entries for removed legacy UI modules.
- `Interface/tests/test_desktop_window.py` — remove/migrate tests setting `FRIDAY_RUNTIME_ENGINE=legacy` (line 132) or importing `assistant_window` / `approval_card`.
- `Interface/tests/test_docking_and_stability.py` — remove/migrate the `FRIDAY_RUNTIME_ENGINE=legacy` test (line 239) and `assistant_window` references.
- `tests/test_ui_state.py` — drop `TestThemeBridge` if `theme_bridge.py` is deleted.
- `CONTRIBUTING.md` — remove the `FRIDAY_RUNTIME_ENGINE=legacy` sentence once deleted.

## Verification Checklist
1. Confirm zero remaining matches:
   ```bash
   git grep -n "FRIDAY_RUNTIME_ENGINE\|resolve_runtime_engine\|assistant_window\|approval_card\|harness_card\|task_tabs\|theme_bridge"
   ```
2. Run the full CI test suite and packaging checks:
   ```bash
   FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen pytest -v tests/ Interface/tests/
   ```
3. Verify PyInstaller spec builds cleanly via `.github/workflows/release.yml` or `Interface/build_dist.py`.
