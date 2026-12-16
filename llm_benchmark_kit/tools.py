"""Tool registry for the benchmark kit."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

WORKSPACE_DIR = Path(__file__).resolve().parent.parent / "workspace"
CORPUS_PATH = WORKSPACE_DIR / "corpus.json"

# Regex: only digits, whitespace, and the operators we allow.
_ALLOWED_EXPR_RE = re.compile(r"^[0-9+\-*/().\s]+$")

_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


class ToolError(Exception):
    """Raised when a tool cannot complete its call."""


class CalculateArgs(BaseModel):
    expression: str = Field(..., description="A math expression, e.g. '144 / 12'.")

    @field_validator("expression")
    @classmethod
    def _validate_chars(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("expression must not be empty")
        if not _ALLOWED_EXPR_RE.match(v):
            raise ValueError("expression may only contain digits and + - * / ( ) .")
        return v


class SearchLocalArgs(BaseModel):
    query: str = Field(..., description="A short search query string.")

    @field_validator("query")
    @classmethod
    def _validate_query(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be empty")
        return v


class ReadFileArgs(BaseModel):
    path: str = Field(..., description="Relative path under the workspace directory.")


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ToolError(f"unsupported constant: {node.value!r}")
    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return +operand
        raise ToolError("unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left**right
        raise ToolError("unsupported binary operator")
    raise ToolError(f"unsupported expression node: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Evaluate a restricted math expression and return the result as a string."""
    CalculateArgs(expression=expression)  # validates characters
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"invalid expression: {exc.msg}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ToolError(f"disallowed expression element: {type(node).__name__}")

    try:
        value = _eval_node(tree)
    except ZeroDivisionError as exc:
        raise ToolError("division by zero") from exc

    return str(float(value))


def search_local(query: str) -> str:
    """Return the best-matching paragraph from the local corpus, or 'not found'."""
    SearchLocalArgs(query=query)
    if not CORPUS_PATH.exists():
        raise ToolError(f"corpus file missing: {CORPUS_PATH}")

    data = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    paragraphs: list[dict[str, Any]] = data.get("paragraphs", [])

    q = query.lower().strip()
    for para in paragraphs:
        if q in para["text"].lower():
            return para["text"]

    words = [w for w in q.split() if len(w) > 2]
    best: tuple[int, str] | None = None
    for para in paragraphs:
        text_lower = para["text"].lower()
        hits = sum(1 for w in words if w in text_lower)
        if hits > 0 and (best is None or hits > best[0]):
            best = (hits, para["text"])

    return best[1] if best else "not found"


def read_file(path: str) -> str:
    """Read a file under workspace/, truncated to 2000 chars."""
    ReadFileArgs(path=path)

    if ".." in Path(path).parts or path.startswith(("/", "\\")):
        raise ToolError("path traversal rejected")

    target = (WORKSPACE_DIR / path).resolve()
    workspace_resolved = WORKSPACE_DIR.resolve()

    if not target.is_relative_to(workspace_resolved):
        raise ToolError("path traversal rejected")

    if not target.is_file():
        raise ToolError(f"file not found: {path}")

    return target.read_text(encoding="utf-8", errors="replace")[:2000]


class ToolSpec(BaseModel):
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[..., str]


REGISTRY: dict[str, ToolSpec] = {
    "calculate": ToolSpec(
        name="calculate",
        description="Evaluate a math expression with + - * / and parentheses.",
        args_model=CalculateArgs,
        fn=calculate,
    ),
    "search_local": ToolSpec(
        name="search_local",
        description="Search the local corpus. Returns 'not found' if nothing matches.",
        args_model=SearchLocalArgs,
        fn=search_local,
    ),
    "read_file": ToolSpec(
        name="read_file",
        description="Read a file under the workspace directory (max 2000 chars).",
        args_model=ReadFileArgs,
        fn=read_file,
    ),
}


def json_schema_for(name: str) -> dict[str, Any]:
    """Return the JSON schema for a tool's arguments."""
    spec = REGISTRY[name]
    schema = spec.args_model.model_json_schema()
    schema.pop("title", None)
    schema["type"] = "object"
    return schema


def call_tool(name: str, arguments: dict[str, Any]) -> str:
    """Execute a tool by name. Raises ToolError on failure."""
    if name not in REGISTRY:
        raise ToolError(f"unknown tool: {name}")
    spec = REGISTRY[name]
    try:
        validated = spec.args_model(**arguments)
        return spec.fn(**validated.model_dump())
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"{name} failed: {exc}") from exc