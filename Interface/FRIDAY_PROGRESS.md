# FRIDAY.AI desktop verification

## Milestone 1 · Audit and stabilize

- Confirmed PyQt6, `friday_bridge`, `friday_harness`, and local llama.cpp binaries and model weights in the full checkout. `run.sh --query-input` opened the native Qt event loop offscreen.
- Baseline suite collected 524 tests. 520 passed, one intermittently missed the newest inline approval card, and three failed to bind Unix sockets. A minimal Python `AF_UNIX` bind reproduced permission error 1 in this session.
- Reproduced the approval visibility delay with a direct view render and fixed it by showing newly inserted transcript rows. All 38 desktop tests passed after the fix with the Interface directory on `PYTHONPATH`. Aligned the test imports with the repository package for standalone runs.
- The canonical Git directory is read-only. Created `dev` from `main` and `Interface` from `dev` in `/tmp/friday-interface-git-SDUkZs` and mirrored the changes there. The shared checkout remains on `main`.

## Milestone 2 · Agent functionality

- Real local GGUF inference through the production composer answered a text prompt, grounded a reply in a temporary text attachment, streamed tokens, and recalled a code word from the preceding turn. Fixed routing for explicit references to the previous message after the original follow-up stalled in the planner.
- The real read-only file task emitted plan, tool, audit, and completion events and showed Completed. Its expanded task details contained the fixture filename and actual `list_files` output. The top-level reply gave the harness completion summary.
- Fixed a theme change re-enabling a per-message screen opt-out when the startup default was on. Existing tests cover approval, cancellation, pause/resume, failures, and screen permission gates. Added regression coverage for unavailable and busy microphone states. All 40 desktop tests passed.
- Cached Faster-Whisper transcribed synthetic audio into the native draft. Physical microphone and screen capture remain unverified. Qt speech-dispatcher reported a connection error.

## Milestone 3 · Reference and window controls

- Rendered native welcome, approval, history, light settings, and narrow states offscreen. Compared them with the reference HTML and CSS. All 13 shared palette values matched in each theme. Exercised composer keyboard behavior, scrolling, attachments, theme changes, and task controls in the offscreen view.
- Added a floating-window resize grip. Tested a pointer resize, preservation of the floating dimensions through collapse and expansion, and full-height right docking.
- The browser blocked local file navigation and Qt WebEngine hit a sandbox permission error. A fresh rendered HTML-to-native comparison remains pending, along with desktop compositor behavior.

## Milestone 4 · Lifecycle and state

- Verified native launcher selection, composer focus, and audio-thread exit on normal application quit. Fixed retained completed collapse animations and late success text overwriting the cancellation response. 54 targeted tests passed. The sandbox-blocked Qt IPC test was deselected in that run.

## Milestone 5 · Final verification

- Combined `tests Interface/tests` run using PyQt6, `QT_QPA_PLATFORM=offscreen`, and `FRIDAY_HEADLESS=1` finished with 526 passed and 3 failures. All 42 desktop tests passed. The failures were the two live Qt IPC round-trips and the direct Unix socket round-trip, all blocked at socket bind by this sandbox.
- Verified native Pause and Resume on a live local request that completed. Stop cancelled a second live request, displayed the cancellation reply, and released the worker.
- `git diff --check` passed. The Definition of Done remains open for IPC, compositor behavior, fresh rendered reference comparison, and physical media verification.

## Launcher and synth waves

- Found the installed Linux menu entry pointing to the legacy runner, which starts the bridge daemon. Added `bash Interface/run.sh --install-launcher` and verified that it replaces the shortcut with the current native launcher and its two actions. The home applications directory was read-only in this session, so the installed entry still needs refreshing.
- Normal launch now presents a hidden or minimized window. The resident D-Bus fallback sends `Show` for an ordinary launch and leaves the existing IPC socket intact. Verified native startup, composer focus, wave selection, and shutdown offscreen.
- Ported the four reference waves to native Qt. Tested distinct welcome and compact frames, listening activity, and reduced motion. Inspected idle and listening renders for all four styles.
- Settings → Appearance shows one wave preview with left and right arrows. Verified wraparound, keyboard controls, persistence, and identical control positions across all four styles at 320 px. All 47 Interface tests passed.
- 58 focused tests passed. Automatic review blocked the combined run because a test contacts `news.google.com`.

## Next task

- Refresh the installed menu entry and launch Friday from the desktop menu. Rerun IPC and exercise compositor placement, explicit screen consent, microphone capture, and spoken output in a desktop session.
