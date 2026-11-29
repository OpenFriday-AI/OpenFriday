"""
Comprehensive unit tests for friday_harness.tool_retriever (Section 2.1).
Covers catalog completeness, BM25+ ranking, bilingual EN/ES retrieval,
extension & exact-name boosts, mandatory HITL safety preservation,
KV-cache alphabetical determinism, <2ms latency, and edge cases.
"""

from __future__ import annotations

import random
import time
from typing import List

import pytest

from friday_harness.prompt_builder import HermesPromptBuilder
from friday_harness.subagents import SubAgentRegistry
from friday_harness.tool_retriever import (
    HITL_TOOL_TRIGGERS,
    TOOL_CATALOG,
    ToolCatalogEntry,
    ToolRetriever,
    canonicalize_tool_name,
)


@pytest.fixture(scope="module")
def retriever() -> ToolRetriever:
    return ToolRetriever()


@pytest.fixture(scope="module")
def workspace_tools() -> List[str]:
    reg = SubAgentRegistry(consolidated_roles=True)
    return list(reg.get("workspace").allowed_tools)


@pytest.fixture(scope="module")
def personal_tools() -> List[str]:
    reg = SubAgentRegistry(consolidated_roles=True)
    return list(reg.get("personal").allowed_tools)


@pytest.fixture(scope="module")
def media_tools() -> List[str]:
    reg = SubAgentRegistry(consolidated_roles=True)
    return list(reg.get("media").allowed_tools)


@pytest.fixture(scope="module")
def all_catalog_tools() -> List[str]:
    return list(TOOL_CATALOG.keys())


# ---------------------------------------------------------------------------
# 1. Catalog Completeness & Structural Invariants
# ---------------------------------------------------------------------------


def test_catalog_covers_all_prompt_builder_tools():
    missing = set(HermesPromptBuilder._ALL_TOOL_SPECS.keys()) - set(TOOL_CATALOG.keys())
    assert not missing, f"TOOL_CATALOG missing canonical tools from _ALL_TOOL_SPECS: {sorted(missing)}"


def test_catalog_covers_all_subagent_registry_tools():
    for consolidated in (False, True):
        reg = SubAgentRegistry(consolidated_roles=consolidated)
        for spec in reg.list_specs():
            for tool in spec.allowed_tools:
                canon = canonicalize_tool_name(tool)
                assert canon in TOOL_CATALOG, f"Subagent {spec.name} tool '{tool}' ('{canon}') missing from TOOL_CATALOG"


def test_hitl_tools_catalog_and_triggers_complete():
    expected_hitl = {
        "send_email",
        "git_push",
        "install_package",
        "run_system_update",
        "join_video_call",
        "send_chat_message",
        "login_account",
        "checkout_order",
        "pay_bill",
        "empty_trash",
    }
    assert set(HITL_TOOL_TRIGGERS.keys()) == expected_hitl
    for tool in expected_hitl:
        entry = TOOL_CATALOG[tool]
        assert isinstance(entry, ToolCatalogEntry)
        assert entry.is_hitl is True
        assert len(HITL_TOOL_TRIGGERS[tool]) >= 3


def test_catalog_entries_valid_capabilities_and_no_emojis():
    valid_caps = {"workspace", "web", "personal", "media", "gui"}
    for name, entry in TOOL_CATALOG.items():
        assert entry.name == name
        assert entry.capability in valid_caps
        assert entry.description and len(entry.description) <= 140
        assert len(entry.keywords) >= 3
        # Ensure zero emojis (no characters in high Unicode symbol planes)
        for text in (entry.description, *entry.keywords):
            assert all(ord(ch) < 0x1F000 for ch in text), f"Emoji found in {name}: {text}"


# ---------------------------------------------------------------------------
# 2. Core Ranking Accuracy (EN + ES + Extensions + Explicit Mentions)
# ---------------------------------------------------------------------------


def test_spreadsheet_append_and_sum_ranks_update_spreadsheet_top2(retriever, workspace_tools):
    query = "append row to budget.csv and sum Cost"
    scored = retriever.score_tools(query, workspace_tools)
    top2 = [name for name, _ in scored[:2]]
    assert "update_spreadsheet" in top2, f"Expected update_spreadsheet in top 2, got {scored[:5]}"

    selected = retriever.select_tools(query, workspace_tools, top_k=6)
    assert "update_spreadsheet" in selected
    assert selected == sorted(selected)
    assert len(selected) == 6


def test_spanish_email_query_ranks_check_and_draft_email_top3(retriever, personal_tools):
    query = "abrir correo y responder a sarah"
    scored = retriever.score_tools(query, personal_tools)
    top3 = [name for name, _ in scored[:3]]
    assert "check_email" in top3, f"Expected check_email in top 3, got {scored[:5]}"
    assert "draft_email" in top3, f"Expected draft_email in top 3, got {scored[:5]}"

    selected = retriever.select_tools(query, personal_tools, top_k=6)
    assert "check_email" in selected
    assert "draft_email" in selected
    assert selected == sorted(selected)


def test_edit_image_resize_ranks_first(retriever, workspace_tools, media_tools):
    candidates = list(dict.fromkeys(workspace_tools + media_tools))
    query = "Edit image photo.png to photo_small.png using resize"
    scored = retriever.score_tools(query, candidates)
    assert scored[0][0] == "edit_image", f"Expected edit_image #1, got {scored[:5]}"

    selected = retriever.select_tools(query, candidates, top_k=6)
    assert "edit_image" in selected
    assert selected == sorted(selected)


def test_file_extension_boosts(retriever, workspace_tools):
    # .tar.gz -> backup_files
    scored_backup = retriever.score_tools("archive project folder into release.tar.gz", workspace_tools)
    assert scored_backup[0][0] == "backup_files", f"Got {scored_backup[:5]}"

    # .py -> edit_file / read_file / bash
    scored_py = retriever.score_tools("fix syntax error in parser.py and run pytest", workspace_tools)
    top4_py = [name for name, _ in scored_py[:4]]
    assert "edit_file" in top4_py
    assert "bash" in top4_py


def test_explicit_tool_name_mention_ranks_first(retriever, all_catalog_tools):
    for tool in ("verify_audio_playback", "git_commit", "compare_prices", "take_screenshot"):
        scored = retriever.score_tools(f"Please run {tool} right now", all_catalog_tools)
        assert scored[0][0] == tool, f"Expected explicit mention {tool} #1, got {scored[:3]}"


def test_bilingual_spanish_with_accents(retriever, all_catalog_tools):
    # Accented Spanish: contraseña, bóveda
    scored_pw = retriever.score_tools("buscar contraseña de gitlab en la bóveda", all_catalog_tools)
    assert scored_pw[0][0] == "lookup_password_entry", f"Got {scored_pw[:5]}"

    # Accented Spanish: reunión, calendario
    scored_cal = retriever.score_tools("agendar reunión de equipo en el calendario", all_catalog_tools)
    assert "add_meeting" in [n for n, _ in scored_cal[:2]], f"Got {scored_cal[:5]}"

    # Spanish banking
    scored_bank = retriever.score_tools("revisar saldo del banco", all_catalog_tools)
    assert scored_bank[0][0] == "check_bank_balance", f"Got {scored_bank[:5]}"

    # Spanish backup
    scored_bak = retriever.score_tools("hacer respaldo de la carpeta documentos", all_catalog_tools)
    assert scored_bak[0][0] == "backup_files", f"Got {scored_bak[:5]}"


# ---------------------------------------------------------------------------
# 3. Mandatory HITL Safety Preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query,expected_hitl_tool",
    [
        ("Send that email to boss@co.com now", "send_email"),
        ("Enviar este correo a jefe@empresa.com ahora", "send_email"),
        ("Pay the electric bill", "pay_bill"),
        ("Pagar la factura de luz de 80 dolares", "pay_bill"),
        ("git push origin main", "git_push"),
        ("Push commits to remote repo", "git_push"),
        ("pip install requests", "install_package"),
        ("Run system update via apt upgrade", "run_system_update"),
        ("Join video call on Zoom room 12345", "join_video_call"),
        ("Send message on Slack to #general saying hello", "send_chat_message"),
        ("Log in to my gitlab account", "login_account"),
        ("Checkout and place order for usb hub", "checkout_order"),
        ("Empty the trash bin right now", "empty_trash"),
        ("Vaciar la papelera de reciclaje", "empty_trash"),
    ],
)
def test_hitl_tools_never_pruned_even_at_top_k_3(retriever, all_catalog_tools, query, expected_hitl_tool):
    selected = retriever.select_tools(query, all_catalog_tools, top_k=3)
    assert expected_hitl_tool in selected, (
        f"HITL tool '{expected_hitl_tool}' was pruned for query={query!r}; got {selected}"
    )
    assert selected == sorted(selected)


def test_hitl_tool_not_injected_when_absent_from_candidates(retriever, media_tools):
    assert "send_email" not in media_tools
    selected = retriever.select_tools("Send that email to boss@co.com now", media_tools, top_k=3)
    assert "send_email" not in selected
    assert selected == sorted(selected)


# ---------------------------------------------------------------------------
# 4. Always-Include & KV-Cache Alphabetical Determinism
# ---------------------------------------------------------------------------


def test_always_include_preserved_only_if_in_candidates(retriever, media_tools):
    candidates = list(media_tools) + ["handoff_to_gui"]
    selected = retriever.select_tools(
        "play jazz on spotify",
        candidates,
        top_k=3,
        always_include=("handoff_to_gui", "nonexistent_tool"),
    )
    assert "handoff_to_gui" in selected
    assert "nonexistent_tool" not in selected
    assert len(selected) <= 3 + 1
    assert selected == sorted(selected)


def test_alphabetical_determinism_independent_of_input_order(retriever, all_catalog_tools):
    query = "append row to budget.csv and sum Cost"
    baseline = retriever.select_tools(query, all_catalog_tools, top_k=6, always_include=("handoff_to_gui",))
    assert baseline == sorted(baseline)

    rng = random.Random(42)
    for _ in range(15):
        shuffled = list(all_catalog_tools)
        rng.shuffle(shuffled)
        result = retriever.select_tools(query, shuffled, top_k=6, always_include=("handoff_to_gui",))
        assert result == baseline
        assert result == sorted(result)


# ---------------------------------------------------------------------------
# 5. Performance (< 2 ms per call -> 100 calls < 200 ms)
# ---------------------------------------------------------------------------


def test_performance_100_calls_under_200ms(retriever, all_catalog_tools):
    queries = [
        "append row to budget.csv and sum Cost",
        "abrir correo y responder a sarah",
        "Edit image photo.png to photo_small.png using resize",
        "Send that email to boss@co.com now",
        "Pay the electric bill",
        "fix parser.py and run pytest",
        "play lofi ambient sound on youtube",
        "check calendar schedule for tomorrow",
        "create backup archive.tar.gz of documents",
        "search python asyncio tutorial",
    ]
    # Warm-up call
    retriever.select_tools(queries[0], all_catalog_tools, top_k=6)

    start = time.perf_counter()
    for i in range(100):
        res = retriever.select_tools(
            queries[i % len(queries)],
            all_catalog_tools,
            top_k=6,
            always_include=("handoff_to_gui",),
        )
        assert res == sorted(res)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 200.0, f"100 select_tools calls took {elapsed_ms:.2f} ms (limit: 200 ms)"


# ---------------------------------------------------------------------------
# 6. Edge Cases
# ---------------------------------------------------------------------------


def test_edge_case_empty_query(retriever, workspace_tools):
    r1 = retriever.select_tools("", workspace_tools, top_k=5)
    r2 = retriever.select_tools("   ", list(reversed(workspace_tools)), top_k=5)
    assert len(r1) == 5
    assert r1 == sorted(r1)
    assert r1 == r2


def test_edge_case_unknown_tool_names(retriever):
    candidates = ["custom_alpha_tool", "custom_beta_tool", "read_file", "bash", "edit_file"]
    selected = retriever.select_tools("invoke custom_beta_tool", candidates, top_k=2)
    assert "custom_beta_tool" in selected
    assert selected == sorted(selected)


def test_edge_case_duplicate_and_aliased_candidates(retriever):
    candidates = [
        "computer.read_file",
        "read_file",
        "READ-FILE",
        "screenshot",
        "take_screenshot",
        "agent.bash",
        "run_command",
        "",
        "   ",
    ]
    selected = retriever.select_tools("take screenshot", candidates, top_k=6)
    assert selected == ["bash", "read_file", "take_screenshot"]


def test_edge_case_top_k_zero_and_oversized(retriever, workspace_tools):
    # top_k=0 with no HITL / always_include -> empty
    assert retriever.select_tools("list files in folder", workspace_tools, top_k=0) == []

    # top_k=0 still preserves triggered HITL tool
    assert retriever.select_tools("empty trash now", workspace_tools, top_k=0) == ["empty_trash"]

    # top_k=0 still preserves always_include if in candidates
    assert retriever.select_tools(
        "list files", workspace_tools, top_k=0, always_include=("bash",)
    ) == ["bash"]

    # top_k > len(candidates) -> returns all unique candidates sorted alphabetically
    small = ["read_file", "bash", "edit_file"]
    assert retriever.select_tools("anything", small, top_k=20) == ["bash", "edit_file", "read_file"]

    # Empty candidates -> empty list
    assert retriever.select_tools("anything", [], top_k=6) == []
