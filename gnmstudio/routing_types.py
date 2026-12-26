"""Recognize the fitter's deferred Key annotations without running Python code."""
from __future__ import annotations

import ast
import types
import typing


def key_annotation(text, key, namespace=None):
    """Match a Key, a Key alias or an optional/union member, not a container.

    The contents of Key[...] describe the payload, never the route. Leave
    them untouched, including jaxtyping's quoted dimension expressions.
    """
    symbols = namespace or {}

    def lookup(node):
        if isinstance(node, ast.Name):
            return key if node.id == "Key" else symbols.get(node.id)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = symbols.get(node.value.id)
            if type(module) is types.ModuleType:
                return vars(module).get(node.attr)
        return None

    def match(node, depth=0):
        if depth > 32:
            return False
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return match(ast.parse(node.value.strip(), mode="eval").body, depth + 1)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return match(node.left, depth + 1) or match(node.right, depth + 1)
        head = node.value if isinstance(node, ast.Subscript) else node
        target = lookup(head)
        if target is key or typing.get_origin(target) is key:
            return True
        if isinstance(node, ast.Subscript):
            if target is typing.Optional or target is typing.Union:
                parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else (node.slice,)
                return any(match(part, depth + 1) for part in parts)
        if typing.get_origin(target) in (typing.Union, types.UnionType):
            return any(t is key or typing.get_origin(t) is key for t in typing.get_args(target))
        return False

    try:
        return match(ast.parse(text.strip(), mode="eval").body)
    except (SyntaxError, ValueError, RecursionError):
        return False
