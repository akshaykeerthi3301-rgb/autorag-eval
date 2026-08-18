"""Arithmetic tool for derived metrics (YoY growth, margin deltas, ratios).

Security note: evaluates expressions via a whitelisted AST walker, never
`eval()`/`exec()` — only numeric literals and +-*/** operators are reachable,
so there is no code-injection surface even though the expression string can
originate from an LLM-authored plan.
"""
from __future__ import annotations

import ast
import operator

from pydantic import BaseModel, Field

from src.tools.base import Tool, ToolError

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


class CalculatorInput(BaseModel):
    expression: str = Field(min_length=1, max_length=200)


class CalculatorTool(Tool):
    name = "calculator"
    input_model = CalculatorInput

    def _run(self, validated_input: CalculatorInput) -> dict:
        try:
            tree = ast.parse(validated_input.expression, mode="eval")
            result = self._eval(tree.body)
        except (SyntaxError, TypeError, ZeroDivisionError, ValueError) as exc:
            raise ToolError(f"could not evaluate expression: {exc}") from exc
        return {"expression": validated_input.expression, "result": result}

    def _eval(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            return _ALLOWED_BINOPS[type(node.op)](self._eval(node.left), self._eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[type(node.op)](self._eval(node.operand))
        raise ValueError(f"unsupported expression syntax near: {ast.dump(node)[:80]}")
