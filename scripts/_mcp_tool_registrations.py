"""Shared reading of the tools an MCP server module registers (audit scripts)."""

from __future__ import annotations

import ast
from pathlib import Path


def _is_mcp_attribute(node: ast.AST, attribute: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attribute
        and isinstance(node.value, ast.Name)
        and node.value.id == "mcp"
    )


def _explicit_name(call: ast.AST) -> str | None:
    if isinstance(call, ast.Call):
        for keyword in call.keywords:
            if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                return str(keyword.value.value)
    return None


def registered_tool_names(path: Path) -> list[str]:
    """Return the tool names a module registers on its ``mcp`` instance.

    FastMCP publishes a tool from either form: an ``@mcp.tool`` decorator
    (bare or called) on a function, or an ``mcp.add_tool(fn)`` call. Each is
    published under ``name=`` when given, else under the function's own name.
    An ``add_tool`` argument whose name cannot be read raises, so an audit
    never silently miscounts.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                if _is_mcp_attribute(target, "tool"):
                    names.append(_explicit_name(decorator) or node.name)
                    break
        elif isinstance(node, ast.Call) and _is_mcp_attribute(node.func, "add_tool"):
            name = _explicit_name(node)
            if name is None and node.args:
                function = node.args[0]
                if isinstance(function, ast.Name):
                    name = function.id
                elif isinstance(function, ast.Attribute):
                    name = function.attr
            if name is None:
                raise ValueError(f"{path}:{node.lineno}: cannot read the tool name mcp.add_tool registers")
            names.append(name)
    return names
