# Guide 02: Visual Grounding — AT-SPI2 Accessibility Tree, Set-of-Marks (SoM), OCR & Browser DOM

> **Priority:** High (Critical for real-world desktop app tasks like Spotify, Firefox, LibreOffice, Settings).
> **Primary Files:**
> - New: `friday_harness/grounding.py` (AT-SPI2 + OCR + Set-of-Marks annotator)
> - New (optional): `friday_harness/browser_dom.py` (Playwright/CDP accessibility snapshot bridge)
> - Modified: `friday_harness/agent_loop.py`, `friday_harness/prompt_builder.py`, `friday_harness/computer.py`, `friday_harness/media.py`, `friday_harness/os_control.py`

---

## 1. Problem Statement & Observed Failure Evidence

In `logs/live_probes/task_02_spotify_speak_now_iter2/probe_result.json`, `DesktopGUI` had Spotify Web open on screen, took 5 screenshots, and spent 98 seconds / 22,046 tokens clicking raw coordinates `(792, 293)` until hitting `"Retry budget exceeded without a valid unblocked action"`.

**Root Cause:**
- `LFM3-Omni-2B` is a 2B multimodal model. Asking it to regress exact `(x, y)` pixel coordinates on a dense desktop screenshot (historically a `1024×576` scaled canvas in that legacy probe) has very low precision. Under OpenFriday's current contract, all model-facing GUI coordinates use resolution-invariant `0–1000` normalized coordinates (see `AGENTS.md` §2.5).
- `friday_harness/` currently has **zero** accessibility-tree inspection, **zero** OCR element detection, and **zero** Set-of-Marks (SoM) visual tagging.
- In `friday_harness/media.py`, `open_spotify`, `play_podcast`, and `play_ambient_sound` only open a search URL (`https://open.spotify.com/search/...`) without attempting MPRIS/D-Bus playback control or direct URI resolution.

---

## 2. Target Architecture

Build a **3-tier Grounding Stack** (fastest & most reliable first, graceful fallback downward):

```mermaid
flowchart TD
    A["Incoming GUI / App Action"] --> B{"OS / App-Native Bridge?\n(MPRIS D-Bus, CLI, URI)"}
    B -- Yes --> B1["Execute deterministically\n& verify state"]
    B -- No --> C{"Browser Web App\nwith CDP/Playwright?"}
    C -- Yes --> C1["DOM Accessibility Snapshot\nclick_ref(ref_id) / fill_ref(ref_id, text)"]
    C -- No --> D["Desktop Grounding Layer\n(friday_harness/grounding.py)"]
    D --> D1["1. Linux AT-SPI2 Tree\n(Exact widget boxes & roles)"]
    D1 --> D2["2. OCR Fallback (pytesseract)\nwhen AT-SPI2 returns < 3 elements"]
    D2 --> D3["3. Set-of-Marks (SoM) Overlay\nDraws [1], [2], ... on screenshot copy"]
    D3 --> D4["VLM picks element_id ->\nHarness clicks box center"]
```

### 2.1 `friday_harness/grounding.py` — Unified `UIElement` & `ScreenGrounder`

Define a clean, serializable element contract:

```python
@dataclass
class UIElement:
    id: int                       # 1-based integer tag shown in SoM overlay
    role: str                     # "button" | "text_input" | "link" | "tab" | "menu_item" | "text"
    name: str                     # Accessible label or OCR text (cleaned, <= 60 chars)
    bbox_physical: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in physical screen pixels
    bbox_model: Tuple[int, int, int, int]     # Legacy: (x1, y1, x2, y2) on historical 1024x576 model canvas;
                                              # current model-facing coordinates are normalized 0–1000
    source: str                   # "atspi" | "ocr" | "cv"
    focused: bool = False
    enabled: bool = True

    @property
    def center_model(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox_model
        return ((x1 + x2) // 2, (y1 + y2) // 2)
```

> **Current Coordinate Contract (`0–1000` Normalized):** All model-facing GUI coordinate parameters (`click`, `double_click`, `right_click`, `drag` `to_x`/`to_y`, and `highlight`) use resolution-invariant `0–1000` normalized coordinates with `(0, 0)` at top-left and `(1000, 1000)` at bottom-right. System 0 deterministically maps them to physical screen pixels via `scale_coordinate_args()` (`friday_harness/runtime/policy.py`, using `EnvironmentState.dimensions` and `EnvironmentState.origin` in `ToolExecutor` and `LiveActionLoop`, 0 LLM tokens). The `1024×576` `bbox_model` canvas shown above is legacy/historical.

#### Tier A: Linux AT-SPI2 Provider (`_collect_atspi_elements`)
- Import `pyatspi` (or `gi.repository.Atspi`) lazily inside `try/except ImportError` so headless/macOS/Windows environments never crash.
- Locate the currently active application window (`STATE_ACTIVE`).
- Walk the accessibility tree up to a bounded depth (`max_depth=12`, `max_nodes=400`, `timeout_ms=250`) to guarantee responsiveness.
- Filter for interactive roles (`push button`, `toggle button`, `text`, `entry`, `password text`, `search`, `link`, `menu item`, `page tab`, `check box`, `radio button`, `combo box`, `list item`) that have `STATE_VISIBLE`, `STATE_SHOWING`, `STATE_SENSITIVE`, and non-zero width/height within the active screen bounds.
- Deduplicate overlapping boxes (IoU > 0.85) preferring nodes with non-empty accessible names.

#### Tier B: OCR Fallback Provider (`_collect_ocr_elements`)
- Trigger automatically if AT-SPI2 is unavailable OR returns fewer than 3 interactive elements (common in some Electron/CEF/Wayland/custom-rendered windows or synthetic test frames).
- Use `pytesseract.image_to_data(..., output_type=Output.DICT)` (already installed in `test_venv/bin/pytesseract`) on the scaled screenshot.
- Group adjacent words on the same line into coherent clickable phrases (e.g., `"Play"`, `"Save Event"`, `"Speak Now"`), filtering out low-confidence (`conf < 55`) or tiny noise boxes.
- Cap total returned elements to `max_elements=45` sorted top-to-bottom, left-to-right so the prompt stays compact for `LFM3-Omni-2B`.

#### Tier C: Set-of-Marks (SoM) Image Annotator (`annotate_screenshot_som`)
- Takes the raw PIL `Image` and `List[UIElement]`.
- Draws on a **copy** of the screenshot (never mutating the raw capture):
  - Thin high-contrast bounding box around each element.
  - Compact opaque numbered badge (`1`, `2`, `3`, ...) at the top-left corner of each box (avoiding overlap with adjacent badges).
- Returns `(annotated_b64: str, elements: List[UIElement], compact_index_text: str)`.
- Example `compact_index_text` injected into the VLM user turn (kept under ~350 tokens):
  ```text
  Visible UI Elements (use click_element(id) to click):
  [1] button: "Back"
  [2] text_input: "What do you want to play?" (focused)
  [3] button: "Play Speak Now"
  [4] link: "Taylor Swift"
  ```

### 2.2 New Element-ID Actions in `FridayComputer` & `ActionParser`

Add ID-grounded actions alongside normalized `(x, y)` fallback:
- `click_element(id: int)` — looks up `id` in the current step's `ScreenGrounder` element map and clicks `element.bbox_physical` center directly (avoiding double-rounding; legacy `1024×576` `center_model` → `display.model_to_physical` conversion is historical). Emits the target `bbox_physical` on the UI event bus (which directly feeds the planned `ActionHudOverlay` bounding-box highlight in `pending.md`!).
- `double_click_element(id: int)` — same with double-click.
- `type_into_element(id: int, text: str, enter: bool = False)` — atomic click-to-focus + type + optional Enter. Eliminates the 2-turn "click field → wait → type" failure mode completely!

Keep raw `click(x, y)` (in `0–1000` normalized coordinates, scaled to screen pixels by `scale_coordinate_args()` in `friday_harness/runtime/policy.py`) available ONLY as a fallback when no element ID matches (e.g., clicking an unlabeled icon).

### 2.3 Browser DOM Grounding Bridge (`friday_harness/browser_dom.py`, Optional Progressive Enhancement)

For web-app workflows (Spotify Web, Gmail, Slack Web, Docs, shopping):
- If `playwright` is installed and a Chromium/Firefox remote-debugging port (`localhost:9222`) or managed Playwright context is active, expose:
  - `browser_snapshot()` → returns compact ARIA accessibility tree with `[ref=e12]` IDs.
  - `browser_click(ref: str)` / `browser_fill(ref: str, text: str, enter: bool = False)` / `browser_navigate(url: str)`.
- If CDP/Playwright is unavailable, seamlessly fall back to AT-SPI2 + SoM.

### 2.4 MPRIS / D-Bus First for Media (`friday_harness/media.py`)

Before falling back to visual Spotify clicking:
1. Check `playerctl -l` (or `dbus-send` / `gdbus` on `org.mpris.MediaPlayer2.spotify`).
2. Add `spotify_play_uri_or_search(query: str)`:
   - Clean the query first (strip trailing `"on spotify"` / `"in spotify"` — fixes the `"speak now on spotify"` bug from `probe_result.json`!).
   - If Spotify desktop app is running and responds to MPRIS `OpenUri` / `Play`, try launching `spotify:search:<encoded>` or triggering `Play` via MPRIS after focus.
   - Return structured state: `{"opened": True, "playing": <mpris_status == 'Playing'>, "needs_visual_handoff": <not playing>, "target_window": "Spotify", "visual_goal": f"Click the Play button for '{clean_q}'"}`.

---

## 3. Step-by-Step Implementation Checklist

1. **Create `friday_harness/grounding.py`:**
   - [ ] Implement `UIElement` dataclass and `ScreenGrounder` class with `capture_and_ground(computer) -> GroundedFrame`.
   - [ ] Implement `_collect_atspi_elements(...)` with strict depth/node/time budgets and graceful fallback when `pyatspi` is absent or headless.
   - [ ] Implement `_collect_ocr_elements(...)` using `pytesseract` + line-level box merging.
   - [ ] Implement `annotate_screenshot_som(pil_img, elements)` using Pillow (`ImageDraw`).
   - [ ] Implement `format_element_index(elements, max_items=45)` returning compact text.
2. **Wire into Visual Loop (`friday_harness/agent_loop.py` & `prompt_builder.py`):**
   - [ ] Add `grounding_mode="som"` (Set-of-Marks) as the default for live desktop visual tasks while keeping `"coordinates"` and `"element"` backward-compatible for existing tests.
   - [ ] Store the active `Dict[int, UIElement]` for the current visual step so `click_element(id)` and `type_into_element(id, text, enter)` resolve directly to physical coordinates.
   - [ ] Update `build_visual_gui_messages(...)` to include the SoM-annotated screenshot + compact element index text.
   - [ ] Emit `bbox` metadata in `TOOL_STARTED` / HUD events so the UI overlay can highlight the exact clicked rectangle.
3. **Fix Media Query Cleaning & MPRIS Bridge (`friday_harness/media.py`):**
   - [ ] Sanitize platform suffixes (`"on spotify"`, `"on youtube"`) in `open_spotify` / `open_youtube` when the model includes them in `query`.
   - [ ] Add MPRIS playback check via `playerctl status` / `dbus` and return explicit `needs_visual_handoff` + `visual_goal`.

---

## 4. Invariants & Edge Cases

- **Headless / Test Environment Safety:** When `OsController.is_headless()` is `True` or `capture_fn` is a synthetic mock (as in `scripts/daily_desktop_env.py`), AT-SPI2 must return `[]` immediately without hanging, and OCR should only run when `grounding_mode == "som"`.
- **Latency Budget:** AT-SPI2 + SoM annotation MUST complete in `< 350 ms` per step. Enforce a hard timeout on AT-SPI2 traversal and downscale before OCR if needed.
- **Coordinate Accuracy:** All model-facing GUI coordinates use the `0–1000` normalized contract (`(0, 0)` top-left, `(1000, 1000)` bottom-right), scaled deterministically to screen pixels by System 0 via `scale_coordinate_args()` in `friday_harness/runtime/policy.py` (0 LLM tokens). For SoM actions, click using `element.bbox_physical` center directly to avoid double-rounding error; transforming AT-SPI2 physical coordinates onto a `1024×576` `bbox_model` canvas via `display.physical_to_model` is legacy/historical.
- **Privacy / Secret Redaction:** Redact any password-field text (`ROLE_PASSWORD_TEXT`) from `UIElement.name` before sending to the VLM or ledger.

---

## 5. Verification & Acceptance Criteria

Run existing tests first:
```bash
./test_venv/bin/python -m pytest -q tests/test_media_visual_bridge.py tests/test_friday_harness.py
```

Add new tests in `tests/test_grounding_som.py`:
1. Given a synthetic PNG with 3 labeled buttons (`"Play"`, `"Search"`, `"Save"`), `ScreenGrounder` with OCR fallback detects the buttons, assigns IDs `1..N`, produces a valid annotated PNG, and `click_element(id)` resolves to the exact center of the target button.
2. `type_into_element(id, "Speak Now", enter=True)` clicks the target box center, types `"Speak Now"`, and presses Enter in a single turn.
3. Password-role AT-SPI2 nodes have their text masked (`"***"`) in `format_element_index`.
4. `open_spotify("speak now on spotify")` cleans the query to `"speak now"` before constructing the search URL.
5. Live probe check: re-run `"Open speak now on spotify"` with `grounding_mode="som"` and confirm the VLM selects the numbered Play button ID instead of guessing raw pixel coordinates.
