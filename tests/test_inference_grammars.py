#!/usr/bin/env python3
"""Unit tests for constrained decoding (GBNF & JSON Schema) on llama-server."""

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_bridge.inference_connector import InferenceConnector
from friday_harness.grammars import (
    DEFAULT_PLANNER_ROLES,
    PLANNER_JSON_SCHEMA,
    build_planner_json_schema,
    build_xml_tool_grammar,
)
from lfm3_inference_engines.engines.llamacpp_engine import LlamaCppInferenceEngine


class _FakeSSEResponse:
    """Mock response for persistent keep-alive http.client.HTTPConnection SSE streams."""

    def __init__(self, lines):
        self._stream = io.BytesIO(
            "".join(f"{line}\n" for line in lines).encode("utf-8")
        )
        self.status = 200
        self._closed = False

    def isclosed(self):
        return self._closed

    def read(self):
        return self._stream.read()

    def close(self):
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __iter__(self):
        return iter(self._stream)


def _fake_http_conn(captured, lines):
    """Build a fake HTTPConnection class capturing path and JSON payload."""

    class _FakeConn:
        def __init__(self, host, port, timeout=45):
            self.host = host
            self.port = port
            self.timeout = timeout
            self.sock = None

        def request(self, method, path, body=None, headers=None):
            captured["url"] = f"http://{self.host}:{self.port}{path}"
            captured["payload"] = json.loads((body or b"{}").decode("utf-8"))
            captured["headers"] = dict(headers or {})

        def getresponse(self):
            return _FakeSSEResponse(lines)

        def close(self):
            pass

    return _FakeConn


class TestPlannerJsonSchema(unittest.TestCase):
    def test_default_planner_schema_structure(self):
        self.assertEqual(PLANNER_JSON_SCHEMA["type"], "object")
        self.assertEqual(PLANNER_JSON_SCHEMA["required"], ["steps"])

        steps = PLANNER_JSON_SCHEMA["properties"]["steps"]
        self.assertEqual(steps["type"], "array")
        self.assertEqual(steps["minItems"], 1)
        self.assertEqual(steps["maxItems"], 6)

        item = steps["items"]
        self.assertEqual(item["type"], "object")
        self.assertEqual(item["required"], ["title", "description", "role"])
        props = item["properties"]
        self.assertEqual(props["title"], {"type": "string"})
        self.assertEqual(props["description"], {"type": "string"})
        self.assertEqual(props["verification"], {"type": "string"})
        self.assertEqual(
            props["role"],
            {
                "type": "string",
                "enum": ["workspace", "web", "personal", "media", "gui"],
            },
        )

    def test_build_planner_json_schema_custom_and_sanitized_roles(self):
        schema = build_planner_json_schema([" files ", "email", "files", "", "  "])
        role_enum = schema["properties"]["steps"]["items"]["properties"]["role"]["enum"]
        self.assertEqual(role_enum, ["files", "email"])

    def test_build_planner_json_schema_empty_falls_back_to_defaults(self):
        schema = build_planner_json_schema(["", "   "])
        role_enum = schema["properties"]["steps"]["items"]["properties"]["role"]["enum"]
        self.assertEqual(role_enum, list(DEFAULT_PLANNER_ROLES))


class TestXmlToolGrammar(unittest.TestCase):
    def test_grammar_contains_exact_allowed_tools(self):
        grammar = build_xml_tool_grammar(
            ["list_files", "computer.open_app", "handoff_to_gui"]
        )
        self.assertIn("root ::= thought-prefix? (tool-call | plain-text)", grammar)
        self.assertIn(
            'allowed-tool ::= "list_files" | "computer.open_app" | "handoff_to_gui"',
            grammar,
        )
        self.assertIn("<tool_call>", grammar)
        self.assertIn("<function=", grammar)
        self.assertIn("<parameter=", grammar)

    def test_grammar_deduplicates_and_sanitizes_tool_names(self):
        grammar = build_xml_tool_grammar(
            [
                " read_file ",
                "read_file",
                "",
                "bad tool name",
                'inject"; root ::= "x',
                "edit_image",
            ]
        )
        self.assertIn('allowed-tool ::= "read_file" | "edit_image"', grammar)
        self.assertNotIn("bad tool name", grammar)
        self.assertNotIn("inject", grammar)

    def test_grammar_handles_empty_or_invalid_tool_list(self):
        for tools in ([], ["", "   ", "invalid tool!"]):
            grammar = build_xml_tool_grammar(tools)
            self.assertIn("root ::= thought-prefix? plain-text", grammar)
            self.assertNotIn("allowed-tool ::=", grammar)
            self.assertNotIn("<tool_call>", grammar)


class TestLlamaCppConstrainedDecoding(unittest.TestCase):
    def _make_cli_server_engine(self) -> LlamaCppInferenceEngine:
        engine = LlamaCppInferenceEngine(backend="mock", dry_run=True)
        engine.active_backend = "cli"
        engine.use_server = True
        engine.server_bin = "/usr/bin/llama-server"
        engine.model_path = "/tmp/fake-model.gguf"
        engine._ensure_server_running = MagicMock(return_value=True)
        return engine

    def test_completion_endpoint_includes_json_schema_and_grammar_when_provided(self):
        engine = self._make_cli_server_engine()
        captured = {}
        fake_conn_cls = _fake_http_conn(
            captured,
            [
                'data: {"content": "{\\"steps\\": []}", "stop": false}',
                'data: {"content": "", "stop": true, "timings": {"prompt_n": 10, "predicted_n": 4}}',
            ],
        )

        grammar = build_xml_tool_grammar(["list_files"])
        with patch("http.client.HTTPConnection", fake_conn_cls):
            res = engine.generate(
                prompt="Plan this task",
                max_new_tokens=64,
                json_schema=PLANNER_JSON_SCHEMA,
                grammar=grammar,
            )

        self.assertTrue(captured["url"].endswith("/completion"))
        self.assertEqual(captured["payload"]["json_schema"], PLANNER_JSON_SCHEMA)
        self.assertEqual(captured["payload"]["grammar"], grammar)
        self.assertEqual(captured["headers"].get("Connection"), "keep-alive")
        self.assertEqual(res["text"], '{"steps": []}')

    def test_completion_endpoint_omits_constraints_when_none(self):
        engine = self._make_cli_server_engine()
        captured = {}
        fake_conn_cls = _fake_http_conn(
            captured,
            [
                'data: {"content": "Hello", "stop": true, "timings": {"prompt_n": 5, "predicted_n": 1}}'
            ],
        )

        with patch("http.client.HTTPConnection", fake_conn_cls):
            res = engine.generate(prompt="Say hello", max_new_tokens=16)

        self.assertTrue(captured["url"].endswith("/completion"))
        self.assertNotIn("json_schema", captured["payload"])
        self.assertNotIn("grammar", captured["payload"])
        self.assertNotIn("response_format", captured["payload"])
        self.assertEqual(res["text"], "Hello")

    def test_chat_completions_endpoint_includes_response_format_and_grammar(self):
        engine = self._make_cli_server_engine()
        captured = {}
        fake_conn_cls = _fake_http_conn(
            captured,
            [
                'data: {"choices": [{"delta": {"content": "{\\"steps\\": []}"}, "finish_reason": null}]}',
                'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
                "data: [DONE]",
            ],
        )

        grammar = build_xml_tool_grammar(["read_file"])
        messages = [{"role": "user", "content": "Create a plan"}]
        with patch("http.client.HTTPConnection", fake_conn_cls):
            res = engine.generate(
                prompt="",
                messages=messages,
                max_new_tokens=64,
                json_schema=PLANNER_JSON_SCHEMA,
                grammar=grammar,
            )

        self.assertTrue(captured["url"].endswith("/v1/chat/completions"))
        self.assertEqual(
            captured["payload"]["response_format"],
            {"type": "json_object", "schema": PLANNER_JSON_SCHEMA},
        )
        self.assertEqual(captured["payload"]["grammar"], grammar)
        self.assertNotIn("json_schema", captured["payload"])
        self.assertEqual(res["text"], '{"steps": []}')

    def test_chat_completions_endpoint_omits_constraints_when_none(self):
        engine = self._make_cli_server_engine()
        captured = {}
        fake_conn_cls = _fake_http_conn(
            captured,
            [
                'data: {"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]}',
                "data: [DONE]",
            ],
        )

        with patch("http.client.HTTPConnection", fake_conn_cls):
            res = engine.generate(
                prompt="",
                messages=[{"role": "user", "content": "Hi"}],
                max_new_tokens=16,
            )

        self.assertTrue(captured["url"].endswith("/v1/chat/completions"))
        self.assertNotIn("response_format", captured["payload"])
        self.assertNotIn("grammar", captured["payload"])
        self.assertEqual(res["text"], "OK")

    def test_dry_run_mode_safely_ignores_constraints(self):
        engine = LlamaCppInferenceEngine(backend="mock", dry_run=True)
        res = engine.generate(
            prompt="Test prompt",
            max_new_tokens=16,
            json_schema=PLANNER_JSON_SCHEMA,
            grammar=build_xml_tool_grammar(["list_files"]),
        )
        self.assertIn("text", res)
        self.assertEqual(res["backend"], "mock (dry-run)")

    def test_python_backend_safely_ignores_constraints(self):
        engine = LlamaCppInferenceEngine(backend="mock", dry_run=True)
        engine.active_backend = "python"
        fake_model = MagicMock()
        fake_model.tokenize.return_value = [1, 2, 3]
        fake_model.create_completion.return_value = iter(
            [{"choices": [{"text": "done"}]}]
        )
        engine.model = fake_model

        res = engine.generate(
            prompt="Test python",
            max_new_tokens=16,
            json_schema=PLANNER_JSON_SCHEMA,
            grammar=build_xml_tool_grammar(["list_files"]),
        )
        self.assertEqual(res["text"], "done")
        _, call_kwargs = fake_model.create_completion.call_args
        self.assertNotIn("json_schema", call_kwargs)
        self.assertNotIn("grammar", call_kwargs)


class TestInferenceConnectorConstrainedDecoding(unittest.TestCase):
    def test_forwards_json_schema_and_grammar_to_llamacpp_engine(self):
        connector = InferenceConnector(
            project_root=PROJECT_ROOT,
            preferred_engine="simulation",
        )
        fake_engine = MagicMock()
        fake_engine.generate.return_value = {"text": '{"steps": []}', "streamed": True}
        connector._engine = fake_engine
        connector._engine_type = "llamacpp"
        connector._is_loaded = True

        grammar = build_xml_tool_grammar(["list_files", "read_file"])
        res = connector.generate(
            prompt="Plan my work",
            max_new_tokens=128,
            json_schema=PLANNER_JSON_SCHEMA,
            grammar=grammar,
        )

        self.assertEqual(res["text"], '{"steps": []}')
        fake_engine.generate.assert_called_once()
        _, kwargs = fake_engine.generate.call_args
        self.assertEqual(kwargs["json_schema"], PLANNER_JSON_SCHEMA)
        self.assertEqual(kwargs["grammar"], grammar)

    def test_simulation_mode_safely_ignores_constraints(self):
        connector = InferenceConnector(
            project_root=PROJECT_ROOT,
            preferred_engine="simulation",
        )
        res = connector.generate(
            prompt="Hola Friday",
            json_schema=PLANNER_JSON_SCHEMA,
            grammar=build_xml_tool_grammar(["list_files"]),
        )
        self.assertIn("text", res)
        self.assertGreater(len(res["text"]), 0)
        self.assertEqual(res["engine"], "simulated_local")


if __name__ == "__main__":
    unittest.main()
