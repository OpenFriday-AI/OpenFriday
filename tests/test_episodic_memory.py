"""Unit tests for friday_harness.episodic_memory (Lightweight Episodic Recipe Memory)."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from friday_harness.action_parser import ActionParser
from friday_harness.episodic_memory import (
    SENSITIVE_CAPABILITIES,
    SENSITIVE_TOOLS,
    EpisodicMemory,
    EpisodicRecipe,
)


def _dump_raw_sqlite(mem: EpisodicMemory) -> str:
    """Returns a concatenated string of every column of every row in the SQLite DB."""
    with mem._lock:
        rows = mem._conn.execute(
            "SELECT recipe_id, intent_template, capability, tool_sequence_json, keywords_json "
            "FROM recipes"
        ).fetchall()
    return "\n".join(" | ".join(str(col) for col in row) for row in rows)


class TestPrivacyAndAbstraction:
    def test_abstract_trajectory_scrubs_pii_paths_quotes_and_canary_secrets(self) -> None:
        mem = EpisodicMemory(db_path=":memory:")
        try:
            canaries = [
                "sarah.connor@company.com",
                "/home/user/secret.txt",
                "/tmp/budget.csv",
                "~/docs/a.png",
                "sk-test1234567890abcdef",
                "ghp_1234567890abcdef1234567890abcdef1234",
                "AKIAIOSFODNN7EXAMPLE",
                "Top secret Q4 salary",
            ]
            objective = (
                "Email sarah.connor@company.com with 'Top secret Q4 salary' "
                "using key sk-test1234567890abcdef and ghp_1234567890abcdef1234567890abcdef1234 "
                "and AKIAIOSFODNN7EXAMPLE attaching /home/user/secret.txt, /tmp/budget.csv, "
                "and ~/docs/a.png on 2026-11-28 at 14:30 🔥🚀"
            )
            tool_history = [
                {
                    "tool": "draft_email",
                    "args": {
                        "to": "sarah.connor@company.com",
                        "subject": "Top secret Q4 salary",
                        "body": "Key sk-test1234567890abcdef and AKIAIOSFODNN7EXAMPLE",
                        "attachment": "/home/user/secret.txt",
                        "csv_file": "/tmp/budget.csv",
                        "image_path": "~/docs/a.png",
                        "api_key": "ghp_1234567890abcdef1234567890abcdef1234",
                    },
                    "success": True,
                }
            ]

            recipe = mem.record_success(objective, "personal", tool_history)
            assert recipe is not None
            assert isinstance(recipe, EpisodicRecipe)

            # Check placeholders in intent_template and tool_sequence.
            assert "<EMAIL>" in recipe.intent_template
            assert "<PATH>" in recipe.intent_template
            assert "<CSV_PATH>" in recipe.intent_template
            assert "<PNG_PATH>" in recipe.intent_template
            assert "<TEXT>" in recipe.intent_template
            assert "<VALUE>" in recipe.intent_template
            assert "🔥" not in recipe.intent_template
            assert "🚀" not in recipe.intent_template

            seq_str = recipe.tool_sequence[0]
            assert "to=<EMAIL>" in seq_str
            assert "attachment=<PATH>" in seq_str
            assert "csv_file=<CSV_PATH>" in seq_str
            assert "image_path=<PNG_PATH>" in seq_str
            assert "api_key=<REDACTED>" in seq_str

            # Verify ZERO canary PII/secrets appear anywhere in the raw SQLite rows.
            raw_db = _dump_raw_sqlite(mem)
            for canary in canaries:
                assert canary not in raw_db, f"Canary leaked into SQLite: {canary}"
        finally:
            mem.close()

    def test_extension_placeholders_for_all_supported_types(self) -> None:
        mem = EpisodicMemory(db_path=":memory:")
        try:
            objective = (
                "Process /tmp/a.csv /tmp/b.png /tmp/c.pdf /tmp/d.py "
                "/tmp/e.md /tmp/f.tar.gz /tmp/g.bin"
            )
            recipe = mem.abstract_trajectory(
                objective,
                "workspace",
                [
                    {
                        "tool": "process_files",
                        "args": {
                            "csv": "/tmp/a.csv",
                            "png": "/tmp/b.png",
                            "pdf": "/tmp/c.pdf",
                            "py": "/tmp/d.py",
                            "md": "/tmp/e.md",
                            "tar": "/tmp/f.tar.gz",
                            "other": "/tmp/g.bin",
                        },
                    }
                ],
            )
            assert recipe is not None
            assert "<CSV_PATH>" in recipe.intent_template
            assert "<PNG_PATH>" in recipe.intent_template
            assert "<PDF_PATH>" in recipe.intent_template
            assert "<PY_PATH>" in recipe.intent_template
            assert "<MD_PATH>" in recipe.intent_template
            assert "<TAR_PATH>" in recipe.intent_template
            assert "<PATH>" in recipe.intent_template

            assert recipe.tool_sequence == [
                "process_files(csv=<CSV_PATH>, png=<PNG_PATH>, pdf=<PDF_PATH>, "
                "py=<PY_PATH>, md=<MD_PATH>, tar=<TAR_PATH>, other=<PATH>)"
            ]
        finally:
            mem.close()

    def test_update_spreadsheet_exact_tool_sequence_format(self) -> None:
        mem = EpisodicMemory(db_path=":memory:")
        try:
            recipe = mem.abstract_trajectory(
                "Update spreadsheet /tmp/budget.csv by appending row ['Chair', 'Office', 250] and summing column 'Cost'",
                "workspace",
                [
                    {
                        "tool": "update_spreadsheet",
                        "args": {
                            "path": "/tmp/budget.csv",
                            "append_rows": [["Chair", "Office", 250]],
                            "sum_column": "Cost",
                        },
                        "success": True,
                    }
                ],
            )
            assert recipe is not None
            assert recipe.tool_sequence == [
                "update_spreadsheet(path=<CSV_PATH>, append_rows=<LIST>, sum_column=<TEXT>)"
            ]
            assert "<CSV_PATH>" in recipe.intent_template
            assert "<LIST>" in recipe.intent_template
            assert "<TEXT>" in recipe.intent_template
        finally:
            mem.close()


class TestSensitiveExclusion:
    @pytest.mark.parametrize("tool_name", sorted(SENSITIVE_TOOLS))
    def test_sensitive_tools_are_never_persisted(self, tool_name: str) -> None:
        mem = EpisodicMemory(db_path=":memory:")
        try:
            # Direct invocation
            res = mem.record_success(
                f"Run {tool_name} for my account",
                "personal",
                [{"tool": tool_name, "args": {"account": "main"}, "success": True}],
            )
            assert res is None
            assert mem.count() == 0

            # Mixed with benign tools + computer. prefix
            res_mixed = mem.record_success(
                "Check status and proceed",
                "personal",
                [
                    {"tool": "read_file", "args": {"path": "/tmp/a.txt"}, "success": True},
                    {"tool": f"computer.{tool_name}", "args": {}, "success": False},
                ],
            )
            assert res_mixed is None
            assert mem.count() == 0

            # Hidden inside actions_executed
            res_actions = mem.record_success(
                "Run workflow",
                "personal",
                [
                    {
                        "tool": "run_step",
                        "args": {},
                        "actions_executed": [f"computer.{tool_name}(account='main')"],
                        "success": True,
                    }
                ],
            )
            assert res_actions is None
            assert mem.count() == 0
        finally:
            mem.close()

    @pytest.mark.parametrize("capability", sorted(SENSITIVE_CAPABILITIES))
    def test_sensitive_capabilities_are_never_persisted(self, capability: str) -> None:
        mem = EpisodicMemory(db_path=":memory:")
        try:
            res = mem.record_success(
                "Read vault summary",
                capability,
                [{"tool": "read_file", "args": {"path": "/tmp/info.txt"}, "success": True}],
            )
            assert res is None
            assert mem.count() == 0
        finally:
            mem.close()

    def test_empty_or_failed_history_returns_none(self) -> None:
        mem = EpisodicMemory(db_path=":memory:")
        try:
            assert mem.record_success("Do nothing", "workspace", []) is None
            assert (
                mem.record_success(
                    "Failed tool",
                    "workspace",
                    [{"tool": "read_file", "args": {"path": "/tmp/a.txt"}, "success": False}],
                )
                is None
            )
            assert mem.count() == 0
        finally:
            mem.close()


class TestRetrievalAndBilingual:
    def test_spreadsheet_paraphrase_retrieval(self) -> None:
        mem = EpisodicMemory(db_path=":memory:")
        try:
            recorded = mem.record_success(
                "Update spreadsheet /tmp/budget.csv by appending row ['Chair', 'Office', 250] and summing column 'Cost'",
                "workspace",
                [
                    {
                        "tool": "update_spreadsheet",
                        "args": {
                            "path": "/tmp/budget.csv",
                            "append_rows": [["Chair", "Office", 250]],
                            "sum_column": "Cost",
                        },
                        "success": True,
                    }
                ],
            )
            assert recorded is not None

            hits = mem.retrieve(
                "Add a $50 chair to expenses.csv and sum Cost",
                capability="workspace",
                top_k=2,
                min_score=0.35,
            )
            assert len(hits) == 1
            assert hits[0].recipe_id == recorded.recipe_id
            assert hits[0].tool_sequence == [
                "update_spreadsheet(path=<CSV_PATH>, append_rows=<LIST>, sum_column=<TEXT>)"
            ]

            # Unrelated query must NOT match even in the same capability.
            unrelated = mem.retrieve(
                "Play jazz music on Spotify",
                capability="workspace",
                top_k=2,
                min_score=0.35,
            )
            assert unrelated == []
        finally:
            mem.close()

    def test_bilingual_email_draft_retrieval_es_and_en(self) -> None:
        mem = EpisodicMemory(db_path=":memory:")
        try:
            recorded = mem.record_success(
                "Draft an email reply to sarah.connor@company.com with subject 'Re: Q4' saying 'All set'",
                "personal",
                [
                    {
                        "tool": "save_email_draft",
                        "args": {
                            "to": "sarah.connor@company.com",
                            "subject": "Re: Q4",
                            "body": "All set",
                        },
                        "success": True,
                    }
                ],
            )
            assert recorded is not None

            # Spanish query (no accents)
            hits_es = mem.retrieve(
                "guardar borrador de correo",
                capability="personal",
                top_k=2,
                min_score=0.35,
            )
            assert len(hits_es) == 1
            assert hits_es[0].recipe_id == recorded.recipe_id

            # Spanish query with accents and no capability hint
            hits_es_acc = mem.retrieve(
                "Guardar borrador de correo electrónico",
                capability=None,
                top_k=2,
                min_score=0.35,
            )
            assert len(hits_es_acc) == 1
            assert hits_es_acc[0].recipe_id == recorded.recipe_id

            # English query
            hits_en = mem.retrieve(
                "draft email reply",
                capability="personal",
                top_k=2,
                min_score=0.35,
            )
            assert len(hits_en) == 1
            assert hits_en[0].recipe_id == recorded.recipe_id
        finally:
            mem.close()

    def test_retrieval_latency_under_budget_at_500_recipes(self) -> None:
        mem = EpisodicMemory(db_path=":memory:", max_recipes=500)
        try:
            for i in range(500):
                mem.record_success(
                    f"Run workflow number {i} on /tmp/file_{i}.csv and summarize column 'Total'",
                    "workspace",
                    [
                        {
                            "tool": f"tool_variant_{i}",
                            "args": {"path": f"/tmp/file_{i}.csv"},
                            "success": True,
                        }
                    ],
                )
            assert mem.count() == 500

            start = time.perf_counter()
            hits = mem.retrieve("summarize csv column total", capability="workspace", top_k=2)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            assert len(hits) >= 1
            # Generous upper bound for CI/container jitter; typically ~1-2 ms.
            assert elapsed_ms < 25.0, f"Retrieval too slow: {elapsed_ms:.2f} ms"
        finally:
            mem.close()


class TestDeduplicationAndLRU:
    def test_deduplication_increments_success_count(self) -> None:
        mem = EpisodicMemory(db_path=":memory:")
        try:
            r1 = mem.record_success(
                "Resize /tmp/a.png to 120x60",
                "media",
                [{"tool": "resize_image", "args": {"path": "/tmp/a.png", "width": 120, "height": 60}}],
            )
            r2 = mem.record_success(
                "Resize ~/docs/b.png to 800x600",
                "media",
                [{"tool": "resize_image", "args": {"path": "~/docs/b.png", "width": 800, "height": 600}}],
            )
            assert r1 is not None and r2 is not None
            assert r1.recipe_id == r2.recipe_id
            assert r2.success_count == 2
            assert r2.last_used_at > r1.last_used_at
            assert mem.count() == 1
        finally:
            mem.close()

    def test_lru_eviction_at_max_recipes(self) -> None:
        mem = EpisodicMemory(db_path=":memory:", max_recipes=3)
        try:
            r1 = mem.record_success(
                "Resize /tmp/photo.png thumbnail",
                "media",
                [{"tool": "resize_image", "args": {"path": "/tmp/photo.png"}}],
            )
            r2 = mem.record_success(
                "Draft email to bob@example.com",
                "personal",
                [{"tool": "draft_email", "args": {"to": "bob@example.com"}}],
            )
            r3 = mem.record_success(
                "Update spreadsheet /tmp/budget.csv",
                "workspace",
                [{"tool": "update_spreadsheet", "args": {"path": "/tmp/budget.csv"}}],
            )
            assert r1 and r2 and r3
            assert mem.count() == 3

            # Touch r1 via retrieve so r2 becomes the least recently used.
            touched = mem.retrieve("resize photo png thumbnail", capability="media", top_k=1)
            assert len(touched) == 1 and touched[0].recipe_id == r1.recipe_id

            # Insert r4 -> r2 should be evicted, keeping r1, r3, r4.
            r4 = mem.record_success(
                "Compress /tmp/assets.tar.gz archive",
                "workspace",
                [{"tool": "create_archive", "args": {"path": "/tmp/assets.tar.gz"}}],
            )
            assert r4 is not None
            assert mem.count() == 3

            with mem._lock:
                remaining_ids = {
                    row["recipe_id"]
                    for row in mem._conn.execute("SELECT recipe_id FROM recipes").fetchall()
                }
            assert remaining_ids == {r1.recipe_id, r3.recipe_id, r4.recipe_id}
            assert r2.recipe_id not in remaining_ids
        finally:
            mem.close()


class TestConcurrencyAndFormatting:
    def test_concurrent_record_and_retrieve_thread_safe(self, tmp_path: Path) -> None:
        db_file = tmp_path / "episodic_concurrent.db"
        mem = EpisodicMemory(db_path=db_file, max_recipes=100)
        errors: list[Exception] = []
        lock = threading.Lock()

        def worker(idx: int) -> None:
            try:
                for step in range(15):
                    mem.record_success(
                        f"Update spreadsheet /tmp/t{idx}_{step}.csv and sum column 'Cost'",
                        "workspace",
                        [
                            {
                                "tool": f"update_spreadsheet_{idx % 5}",
                                "args": {"path": f"/tmp/t{idx}_{step}.csv", "sum_column": "Cost"},
                                "success": True,
                            }
                        ],
                    )
                    hits = mem.retrieve(
                        "update spreadsheet csv sum cost",
                        capability="workspace",
                        top_k=2,
                        min_score=0.35,
                    )
                    assert isinstance(hits, list)
                    _ = mem.count()
            except Exception as exc:  # pragma: no cover - asserted empty below
                with lock:
                    errors.append(exc)

        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(worker, i) for i in range(8)]
                for f in futures:
                    f.result()

            assert errors == []
            assert 1 <= mem.count() <= 5
        finally:
            mem.close()

    def test_format_for_prompt_and_to_dict(self) -> None:
        mem = EpisodicMemory(db_path=":memory:")
        try:
            assert mem.format_for_prompt([]) == ""

            recipe = mem.record_success(
                "Resize /tmp/photo.png and pack into /tmp/assets.tar.gz 🎉",
                "workspace",
                [
                    {"tool": "resize_image", "args": {"path": "/tmp/photo.png", "width": 120}},
                    {"tool": "create_archive", "args": {"path": "/tmp/assets.tar.gz"}},
                ],
            )
            assert recipe is not None

            d = recipe.to_dict()
            assert d["recipe_id"] == recipe.recipe_id
            assert d["capability"] == "workspace"
            assert d["success_count"] == 1
            assert len(d["tool_sequence"]) == 2

            formatted = mem.format_for_prompt([recipe], max_chars=450)
            assert formatted.startswith(
                "Verified Past Patterns (for reference, adapt exact values from Step Instruction):"
            )
            assert " -> resize_image(path=<PNG_PATH>, width=<VALUE>) ; create_archive(path=<TAR_PATH>)" in formatted
            assert len(formatted) <= 450
            assert formatted == ActionParser.strip_emojis(formatted)

            # Respects tight max_chars budget
            truncated = mem.format_for_prompt([recipe], max_chars=100)
            assert len(truncated) <= 100
        finally:
            mem.close()
            # Idempotent close
            mem.close()
