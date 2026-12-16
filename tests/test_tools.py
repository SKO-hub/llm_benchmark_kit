import pytest

from llm_benchmark_kit.tools import ToolError, calculate, call_tool, read_file, search_local


def test_calculate_simple():
    assert calculate("144 / 12") == "12.0"


def test_calculate_power():
    assert calculate("2 ** 10") == "1024.0"


def test_calculate_rejects_names():
    with pytest.raises((ToolError, ValueError)):
        calculate("__import__('os').system('ls')")


def test_search_local_hit():
    assert "Guido" in search_local("Python")


def test_search_local_miss():
    assert search_local("zzz_nonexistent_zzz") == "not found"


def test_read_file_ok():
    assert "Sarah" in read_file("notes.txt")


def test_read_file_traversal():
    with pytest.raises(ToolError):
        read_file("../pyproject.toml")


def test_read_file_absolute():
    with pytest.raises(ToolError):
        read_file("/etc/passwd")


def test_registry_call():
    assert call_tool("calculate", {"expression": "17 * 23"}) == "391.0"


def test_json_schema_for_calculate():
    from llm_benchmark_kit.tools import json_schema_for
    schema = json_schema_for("calculate")
    assert schema["type"] == "object"
    assert "expression" in schema["properties"]


def test_call_tool_unknown():
    with pytest.raises(ToolError):
        call_tool("nonexistent", {})