"""Shared reading of the tools an MCP server module registers (audit scripts)."""

from __future__ import annotations

import ast
from pathlib import Path


class UnreadableRegistration(ValueError):
    """A registration whose published name cannot be read from the source."""


def _is_mcp_attribute(node: ast.AST, attribute: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attribute
        and isinstance(node.value, ast.Name)
        and node.value.id == "mcp"
    )


def _published_name(call: ast.Call | None, name_position: int, default: str | None) -> str:
    """The name FastMCP publishes for one registration call.

    FastMCP's ``name`` parameter is positional slot ``name_position``
    (``tool(name, ...)`` is 0, ``add_tool(fn, name, ...)`` is 1) or the
    ``name=`` keyword. Absent or ``None`` means the function's own name. Only a
    string literal is readable; anything else (a variable, a call, an
    f-string, ``**kwargs``, or a ``*args`` that lands in the name slot) could
    publish another name, so it is refused rather than guessed.
    """
    expression: ast.expr | None = None
    if call is not None:
        for keyword in call.keywords:
            if keyword.arg is None:
                raise UnreadableRegistration("**kwargs may carry the tool name")
            if keyword.arg == "name":
                expression = keyword.value
        if expression is None and len(call.args) > name_position:
            expression = call.args[name_position]
    if expression is None or (isinstance(expression, ast.Constant) and expression.value is None):
        if default is None:
            raise UnreadableRegistration("the registered function's name is not a plain name")
        return default
    if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
        return expression.value
    raise UnreadableRegistration("the name= value is not a string literal")


def _function_name(expression: ast.expr | None) -> str | None:
    if isinstance(expression, ast.Name):
        return expression.id
    if isinstance(expression, ast.Attribute):
        return expression.attr
    return None


def registered_tool_names(path: Path) -> list[str]:
    """Return the tool names a module registers on its ``mcp`` instance.

    FastMCP publishes a tool from either form: an ``@mcp.tool`` decorator
    (bare or called) on a function, or an ``mcp.add_tool(fn)`` call. A
    registration whose published name cannot be read raises
    ``UnreadableRegistration``, so an audit never miscounts or misnames.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        try:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for decorator in node.decorator_list:
                    call = decorator if isinstance(decorator, ast.Call) else None
                    target = call.func if call is not None else decorator
                    if _is_mcp_attribute(target, "tool"):
                        names.append(_published_name(call, 0, node.name))
                        break
            elif isinstance(node, ast.Call) and _is_mcp_attribute(node.func, "add_tool"):
                function = node.args[0] if node.args and not isinstance(node.args[0], ast.Starred) else None
                if function is None:
                    function = next((k.value for k in node.keywords if k.arg == "fn"), None)
                names.append(_published_name(node, 1, _function_name(function)))
        except UnreadableRegistration as exc:
            raise UnreadableRegistration(
                f"{path}:{node.lineno}: cannot read the tool name this registration publishes ({exc})"
            ) from None
    return names
