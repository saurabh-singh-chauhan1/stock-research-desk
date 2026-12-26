"""A safe sandbox for custom indicators the Technical Analyst (or you) asks for.

Expressions are parsed with `ast` and evaluated by walking the tree. Only whitelisted names, functions and
operators are allowed: there is no `eval`, no attribute access, no imports and no loops, so model-written
formulas cannot run arbitrary code. Sizes are capped so a formula can't hang the process.

    close / sma(close, 100) - 1
    (close - min(low, 20)) / (max(high, 20) - min(low, 20))
    zscore(volume, 50)
    rsi(close, 7) - rsi(close, 28)
"""

from __future__ import annotations

import ast
import math
import operator

import numpy as np
import pandas as pd

from . import indicators as ind

MAX_LEN = 300
MAX_NODES = 80
MAX_WINDOW = 1000


class SandboxError(ValueError):
    pass


def _window(n) -> int:
    if isinstance(n, pd.Series) or not float(n).is_integer() or not 1 <= int(n) <= MAX_WINDOW:
        raise SandboxError(f"window must be a whole number from 1 to {MAX_WINDOW}")
    return int(n)


def _series(x) -> pd.Series:
    if not isinstance(x, pd.Series):
        raise SandboxError("expected a price/volume series as the first argument")
    return x


FUNCS = {
    "sma": lambda x, n: ind.sma(_series(x), _window(n)),
    "ema": lambda x, n: ind.ema(_series(x), _window(n)),
    "rsi": lambda x, n=14: ind.rsi(_series(x), _window(n)),
    "std": lambda x, n: _series(x).rolling(_window(n)).std(),
    "max": lambda x, n: _series(x).rolling(_window(n)).max(),
    "min": lambda x, n: _series(x).rolling(_window(n)).min(),
    "sum": lambda x, n: _series(x).rolling(_window(n)).sum(),
    "shift": lambda x, n: _series(x).shift(_window(n)),  # backwards only: no peeking at the future
    "pct": lambda x, n=1: ind.pct_return(_series(x), _window(n)),
    "zscore": lambda x, n: ind.zscore(_series(x).astype(float), _window(n)),
    "vol": lambda x, n=20: ind.realized_vol(_series(x), _window(n)),
    "log": lambda x: np.log(x),
    "abs": lambda x: abs(x),
    "sqrt": lambda x: np.sqrt(x),
}

BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
          ast.Pow: operator.pow, ast.Mod: operator.mod}
CMPOPS = {ast.Gt: operator.gt, ast.Lt: operator.lt, ast.GtE: operator.ge, ast.LtE: operator.le}
UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def evaluate(expression: str, df: pd.DataFrame) -> pd.Series:
    """Evaluate an indicator expression over OHLCV data. Comparisons give 1.0 / 0.0 series."""
    expr = (expression or "").strip()
    if not expr or len(expr) > MAX_LEN:
        raise SandboxError(f"expression must be 1-{MAX_LEN} characters")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise SandboxError(f"not a valid expression: {e.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise SandboxError("expression is too long")
    names = {"open": df["Open"], "high": df["High"], "low": df["Low"], "close": df["Close"],
             "volume": df["Volume"].astype(float)}

    def run(node):
        if isinstance(node, ast.Expression):
            return run(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise SandboxError(f"unknown name '{node.id}' (use open, high, low, close, volume)")
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
            left, right = run(node.left), run(node.right)
            if isinstance(node.op, ast.Pow) and not isinstance(right, pd.Series) and abs(right) > 8:
                raise SandboxError("exponent too large")
            with np.errstate(all="ignore"):
                return BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            return UNARY[type(node.op)](run(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMPOPS:
            out = CMPOPS[type(node.ops[0])](run(node.left), run(node.comparators[0]))
            return out.astype(float) if isinstance(out, pd.Series) else float(out)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = FUNCS.get(node.func.id)
            if fn is None:
                raise SandboxError(f"unknown function '{node.func.id}' (allowed: {', '.join(sorted(FUNCS))})")
            try:
                return fn(*[run(a) for a in node.args])
            except TypeError:
                raise SandboxError(f"wrong number of arguments for {node.func.id}()") from None
        raise SandboxError(f"'{ast.unparse(node)}' is not allowed")

    result = run(tree)
    if not isinstance(result, pd.Series):
        result = pd.Series(float(result), index=df.index)
    return result.replace([np.inf, -np.inf], np.nan)


def last_value(expression: str, df: pd.DataFrame) -> float | None:
    v = evaluate(expression, df).dropna()
    return float(v.iloc[-1]) if len(v) and math.isfinite(v.iloc[-1]) else None
