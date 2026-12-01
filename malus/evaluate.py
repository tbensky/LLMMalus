"""Safe formula compilation, reduced chi-square computation, and holdout scoring.

The model submits 1D curve fits f(x) via `plot`. Here:
- `compile_formula` parses f(x) using a strict AST whitelist (numbers, variables,
  basic arithmetic, and `math` functions; no builtins or attribute escapes).
- `compute_reduced_chi2` computes chi^2 / dof using the apparatus noise sigma.
- `score_final_plot` checks the model's final curve fit against fresh holdout
  readings from the apparatus with both optical elements between bulb and detector.
"""

from __future__ import annotations

import ast
import math
import random
import re
import statistics
from types import SimpleNamespace
from typing import Any, Callable, Sequence

from .apparatus import Apparatus

_MATH_NAMES = {name: getattr(math, name) for name in dir(math) if not name.startswith("_")}
_EXTRA_FUNCS = {"abs": abs, "min": min, "max": max}
_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load,
    ast.Constant, ast.Attribute,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.UAdd, ast.USub,
)
_LHS_RE = re.compile(r"^\s*[A-Za-z_]\w*\s*(\([^()]*\))?\s*=(?!=)")


class FormulaError(ValueError):
    pass


def normalize_formula(text: str) -> str:
    """Normalize common physics formula formatting into a Python expression."""
    expr = str(text or "")
    previous = None
    while expr != previous:
        previous = expr
        expr = expr.strip().strip("`").rstrip(".")
    if expr.lower().startswith("python"):
        expr = expr[6:].strip()
    expr = _LHS_RE.sub("", expr, count=1).strip()
    return expr.replace("^", "**")


class _FloatConstants(ast.NodeTransformer):
    """Make integer literals floats so runaway powers overflow instead of hanging."""

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise FormulaError(f"Only numbers are allowed as constants, not {node.value!r}.")
        return ast.copy_location(ast.Constant(float(node.value)), node)


def compile_formula(text: str, variables: tuple[str, ...] = ("x",)) -> Callable[..., float]:
    expr = normalize_formula(text)
    if not expr:
        raise FormulaError("No formula was given.")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Not a valid expression: {exc.msg}") from None
    allowed_names = set(variables) | set(_MATH_NAMES) | set(_EXTRA_FUNCS) | {"math"}
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise FormulaError(f"{type(node).__name__} is not allowed in a formula.")
        if isinstance(node, ast.Name) and node.id not in allowed_names:
            vars_text = ", ".join(variables)
            raise FormulaError(f"Unknown name {node.id!r}; use {vars_text} and math functions.")
        if isinstance(node, ast.Attribute):
            if not (isinstance(node.value, ast.Name) and node.value.id == "math"
                    and node.attr in _MATH_NAMES):
                raise FormulaError("Only math.<function> attribute access is allowed.")
        if isinstance(node, ast.Call) and node.keywords:
            raise FormulaError("Keyword arguments are not allowed in a formula.")
    tree = ast.fix_missing_locations(_FloatConstants().visit(tree))
    code = compile(tree, "<formula>", "eval")
    namespace: dict[str, Any] = {
        "__builtins__": {},
        **_MATH_NAMES,
        **_EXTRA_FUNCS,
        "math": SimpleNamespace(**_MATH_NAMES),
    }

    def evaluate(*values: float) -> float:
        scope = dict(namespace)
        scope.update(zip(variables, (float(v) for v in values)))
        result = eval(code, scope)  # noqa: S307 - whitelisted AST, no builtins
        return float(result)

    return evaluate


MAX_FIT_PARAMS = 6


def extract_free_names(text: str, independent: str = "x") -> list[str]:
    """Return ordered unique non-math variable names in `text` besides `independent`."""
    expr = normalize_formula(text)
    if not expr:
        return []
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Not a valid expression: {exc.msg}") from None
    reserved = {independent, "math"} | set(_MATH_NAMES) | set(_EXTRA_FUNCS)
    seen: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in reserved and node.id not in seen:
            seen.append(node.id)
    return seen


def substitute_params(formula: str, fitted: dict[str, float]) -> str:
    """Replace parameter variable names in `formula` with their fitted numeric values."""
    expr = normalize_formula(formula)
    for name in sorted(fitted, key=len, reverse=True):
        val = fitted[name]
        rep = f"({val:.6g})" if val < 0 else f"{val:.6g}"
        expr = re.sub(rf"\b{re.escape(name)}\b", rep, expr)
    return expr


def _nelder_mead(
    objective: Callable[[list[float]], float],
    start: list[float],
    *,
    step_scale: float = 0.25,
    min_step: float = 1.0,
    max_iter: int = 500,
    tol_f: float = 1e-12,
    tol_x: float = 1e-9,
) -> tuple[list[float], float]:
    """Bounded pure-Python Nelder-Mead simplex minimizer (stdlib only)."""
    n = len(start)
    simplex: list[list[float]] = [list(start)]
    for i in range(n):
        pt = list(start)
        step = max(min_step, step_scale * abs(pt[i]))
        pt[i] += step
        simplex.append(pt)

    values = [objective(p) for p in simplex]

    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda idx: values[idx])
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]

        if values[-1] - values[0] < tol_f:
            spread = max(
                abs(simplex[k][j] - simplex[0][j])
                for k in range(1, n + 1)
                for j in range(n)
            )
            if spread < tol_x:
                break

        centroid = [sum(simplex[k][j] for k in range(n)) / n for j in range(n)]

        # Reflection
        xr = [centroid[j] + (centroid[j] - simplex[-1][j]) for j in range(n)]
        fr = objective(xr)
        if values[0] <= fr < values[-2]:
            simplex[-1], values[-1] = xr, fr
            continue

        # Expansion
        if fr < values[0]:
            xe = [centroid[j] + 2.0 * (xr[j] - centroid[j]) for j in range(n)]
            fe = objective(xe)
            if fe < fr:
                simplex[-1], values[-1] = xe, fe
            else:
                simplex[-1], values[-1] = xr, fr
            continue

        # Contraction
        if fr < values[-1]:
            xc = [centroid[j] + 0.5 * (xr[j] - centroid[j]) for j in range(n)]
        else:
            xc = [centroid[j] + 0.5 * (simplex[-1][j] - centroid[j]) for j in range(n)]
        fc = objective(xc)
        if fc < min(fr, values[-1]):
            simplex[-1], values[-1] = xc, fc
            continue

        # Shrink
        for k in range(1, n + 1):
            simplex[k] = [simplex[0][j] + 0.5 * (simplex[k][j] - simplex[0][j]) for j in range(n)]
            values[k] = objective(simplex[k])

    best_idx = min(range(n + 1), key=lambda idx: values[idx])
    return simplex[best_idx], values[best_idx]


def fit_curve(
    formula: str,
    points: Sequence[tuple[float, float]],
    initial_params: dict[str, float] | None = None,
) -> tuple[dict[str, float], str, Callable[[float], float]]:
    """Optimize named parameters in `formula` against `points` via Nelder-Mead.

    Returns (fitted_params_dict, resolved_formula_str, compiled_1d_law).
    """
    free_names = extract_free_names(formula, independent="x")
    if initial_params:
        for k in initial_params:
            if k not in free_names:
                raise FormulaError(
                    f"Parameter {k!r} in params does not appear in fit expression {formula!r}."
                )
    if not free_names:
        law = compile_formula(formula, ("x",))
        return {}, normalize_formula(formula), law

    if len(free_names) > MAX_FIT_PARAMS:
        raise FormulaError(
            f"Too many fit parameters ({len(free_names)}); at most {MAX_FIT_PARAMS} are allowed."
        )
    if len(points) <= len(free_names):
        raise FormulaError(
            f"Need more data points ({len(points)}) than fit parameters ({len(free_names)}) "
            "to compute reduced chi-square."
        )

    param_names = tuple(free_names)
    compiled = compile_formula(formula, ("x", *param_names))
    start: list[float] = []
    for name in param_names:
        raw_val = (initial_params or {}).get(name, 1.0)
        try:
            v = float(raw_val)
        except (TypeError, ValueError):
            raise FormulaError(f"Initial guess for parameter {name!r} must be a number.") from None
        if not math.isfinite(v):
            raise FormulaError(f"Initial guess for parameter {name!r} must be finite.")
        start.append(v)

    xs = [float(x) for x, _ in points]
    ys = [float(y) for _, y in points]

    def sse(vec: list[float]) -> float:
        total = 0.0
        for x, y in zip(xs, ys):
            try:
                pred = compiled(x, *vec)
                if not math.isfinite(pred):
                    return 1e300
            except (ArithmeticError, ValueError, TypeError):
                return 1e300
            diff = y - pred
            total += diff * diff
        return total

    # Coarse pass (handles degree-scale shifts & amplitude) + polish pass
    best_vec, best_sse = _nelder_mead(sse, start, step_scale=0.3, min_step=5.0, max_iter=500)
    best_vec, best_sse = _nelder_mead(sse, best_vec, step_scale=0.05, min_step=0.1, max_iter=400)
    if best_sse >= 1e299:
        raise FormulaError("Optimizer could not evaluate the fit expression on the data points.")

    fitted = {name: round(val, 6) for name, val in zip(param_names, best_vec)}
    resolved = substitute_params(formula, fitted)
    law_1d = compile_formula(resolved, ("x",))
    return fitted, resolved, law_1d


def estimate_param_count(formula: str) -> int:
    """Estimate the number of fitted numeric parameters in a 1D fit expression.

    Excludes structural exponents like `** 2` and degree/radian unit conversion
    divisors like `/ 180` or `/ 360`.
    """
    expr = normalize_formula(formula)
    if not expr:
        return 1
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return 2

    skip_ids: set[int] = set()
    for node in ast.walk(tree):
        # Skip integer exponents like cos(x)**2
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            rhs = node.right
            if isinstance(rhs, ast.Constant) and isinstance(rhs.value, (int, float)):
                if float(rhs.value) in {0.5, 1.0, 2.0, 3.0, 4.0}:
                    skip_ids.add(id(rhs))
        # Skip unit conversion divisors like pi / 180
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            rhs = node.right
            if isinstance(rhs, ast.Constant) and isinstance(rhs.value, (int, float)):
                if float(rhs.value) in {180.0, 360.0}:
                    skip_ids.add(id(rhs))

    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if not isinstance(node.value, bool) and id(node) not in skip_ids:
                count += 1
    return max(1, count)


def compute_reduced_chi2(
    points: Sequence[tuple[float, float]],
    curve_values: Sequence[float],
    sigma: float,
    formula: str,
    n_params: int | None = None,
) -> dict[str, Any]:
    """Compute chi-square, degrees of freedom, reduced chi-square, and RMS."""
    n = len(points)
    if n == 0 or len(curve_values) != n:
        return {
            "n": n,
            "n_params": 0,
            "dof": 0,
            "sigma": sigma,
            "rms": None,
            "chi2": None,
            "reduced_chi2": None,
        }
    p = int(n_params) if n_params is not None else estimate_param_count(formula)
    p = max(0, min(p, max(0, n - 1)))
    dof = max(1, n - p)
    residuals = [float(y) - float(c) for (_, y), c in zip(points, curve_values)]
    rms = math.sqrt(sum(r * r for r in residuals) / n)
    if sigma > 0.0:
        chi2 = sum((r / sigma) ** 2 for r in residuals)
        reduced_chi2 = chi2 / dof
    else:
        chi2 = None
        reduced_chi2 = None
    return {
        "n": n,
        "n_params": p,
        "dof": dof,
        "sigma": sigma,
        "rms": rms,
        "chi2": chi2,
        "reduced_chi2": reduced_chi2,
    }


def _mode_float(values: Sequence[float], default: float) -> float:
    if not values:
        return default
    counts: dict[float, int] = {}
    for v in values:
        key = round(float(v), 4)
        counts[key] = counts.get(key, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def score_final_plot(
    plot_record: dict[str, Any] | None,
    audit_check: dict[str, Any] | None,
    apparatus: Apparatus,
    *,
    points: int = 40,
    samples: int = 3,
    seed: int | None = None,
    threshold: float = 0.05,
    chi2_min: float = 0.2,
    chi2_max: float = 2.5,
    data_failed: bool = False,
) -> dict[str, Any]:
    """Score the model's final curve fit against fresh holdout readings.

    Checks:
    1. Traced points came from readings with both A and B between bulb and detector.
    2. Reduced chi-square is within [chi2_min, chi2_max] (when noise > 0).
    3. Fresh holdout sweep along the model's plotted axis matches f(x) with
       NRMSE <= threshold and non-trivial voltage variation.
    4. Plotted data passed the real-data integrity audit.
    """
    result: dict[str, Any] = {
        "formula": plot_record.get("formula") if plot_record else None,
        "threshold": threshold,
        "chi2_range": [chi2_min, chi2_max],
        "two_elements_used": False,
        "reduced_chi2": plot_record.get("reduced_chi2") if plot_record else None,
        "chi2_ok": False,
        "holdout_ok": False,
        "data_ok": not data_failed,
        "discovered": False,
    }
    if not plot_record or not plot_record.get("formula"):
        result["error"] = "No plot with a fit function was submitted."
        return result

    formula = str(plot_record["formula"])
    result["normalized"] = normalize_formula(formula)
    try:
        law = compile_formula(formula, ("x",))
    except FormulaError as exc:
        result["error"] = str(exc)
        return result

    reduced_chi2 = plot_record.get("reduced_chi2")
    sigma = apparatus.noise_sigma()
    if sigma > 0.0:
        chi2_ok = reduced_chi2 is not None and (chi2_min <= float(reduced_chi2) <= chi2_max)
    else:
        rms = plot_record.get("rms")
        chi2_ok = rms is not None and float(rms) <= 1e-3
    result["chi2_ok"] = chi2_ok

    # Inspect traced readings from the audit to determine arrangement, knob, and swept axis.
    p1, p2 = apparatus.polarizer_elements()
    nd = apparatus.nd_element_name()
    traced = [
        r for r in (audit_check or {}).get("points", [])
        if r.get("status") in {"clean", "rounded"} and isinstance(r.get("source"), dict)
    ]
    two_pols_traced = [
        r for r in traced
        if isinstance(r["source"].get("between"), list)
        and p1 in r["source"]["between"]
        and p2 in r["source"]["between"]
    ]
    two_elements_used = len(two_pols_traced) >= 3 and len(two_pols_traced) >= len(traced) * 0.5
    result["two_elements_used"] = two_elements_used
    result["polarizer_elements"] = [p1, p2]
    result["nd_element"] = nd

    nd_in_traced = sum(
        1 for r in two_pols_traced if nd in (r["source"].get("between") or [])
    )
    nd_included = bool(two_pols_traced and nd_in_traced > len(two_pols_traced) / 2)
    result["nd_excluded_in_final_plot"] = bool(two_elements_used and not nd_included)

    axis = (audit_check or {}).get("axis") or p2
    x_shift = float((audit_check or {}).get("x_shift") or 0.0)
    result["inferred_axis"] = axis
    result["inferred_x_shift"] = x_shift

    ref_rows = two_pols_traced or traced
    saved_state = apparatus.get_state()
    knob = _mode_float([r["source"]["knob"] for r in ref_rows], float(saved_state["knob"]))
    fixed_angles = {
        e: _mode_float(
            [r["source"][e] for r in ref_rows if e in r["source"]],
            float(saved_state.get(e, 0.0)),
        )
        for e in ("A", "B", "C")
    }

    if not two_elements_used:
        result["error"] = (
            f"Final plot data was not measured with both polarizers ({p1} and {p2}) "
            "between bulb and detector."
        )
        return result

    # Collect fresh holdout readings along the model's swept angle axis.
    rng = random.Random(seed)
    rows: list[dict[str, float]] = []
    holdout_order = ("bulb", p1, p2, nd, "detector") if nd_included else ("bulb", p1, p2, "detector")
    try:
        apparatus.order_equipment(holdout_order)
        apparatus.set_knob(knob)
        for _ in range(points):
            angle = round(rng.uniform(0.0, 360.0), 2)
            cur = dict(fixed_angles)
            m_diff = re.match(r"^([ABC])-([ABC])$", axis)
            m_cos2_diff = re.match(r"^cos\^2\(([ABC])-([ABC])\)$", axis)
            m_cos_diff = re.match(r"^cos\(([ABC])-([ABC])\)$", axis)
            m_cos2_one = re.match(r"^cos\^2\(([ABC])\)$", axis)
            if axis in ("A", "B", "C"):
                cur[axis] = angle
                x_val = angle - x_shift
            elif m_diff:
                e1, e2 = m_diff.group(1), m_diff.group(2)
                cur[e1] = angle
                x_val = (cur[e1] - cur[e2]) - x_shift
            elif m_cos2_diff:
                e1, e2 = m_cos2_diff.group(1), m_cos2_diff.group(2)
                cur[e1] = angle
                x_val = math.cos(math.radians(cur[e1] - cur[e2] - x_shift)) ** 2
            elif m_cos_diff:
                e1, e2 = m_cos_diff.group(1), m_cos_diff.group(2)
                cur[e1] = angle
                x_val = math.cos(math.radians(cur[e1] - cur[e2] - x_shift))
            elif m_cos2_one:
                e1 = m_cos2_one.group(1)
                cur[e1] = angle
                x_val = math.cos(math.radians(cur[e1] - x_shift)) ** 2
            else:
                cur[p2] = angle
                x_val = angle - x_shift

            for e in ("A", "B", "C"):
                apparatus.set_angle(e, cur[e])
            measured = statistics.fmean(apparatus.read_signal() for _ in range(samples))
            try:
                predicted = law(x_val)
                if not math.isfinite(predicted):
                    raise ValueError("not a finite number")
            except (ArithmeticError, ValueError, TypeError) as exc:
                result["error"] = f"The formula failed at x={x_val}: {exc}"
                return result
            rows.append({
                "knob": knob,
                "A": cur["A"],
                "B": cur["B"],
                "C": cur["C"],
                "x": x_val,
                "measured": measured,
                "predicted": predicted,
            })
    finally:
        # Restore apparatus state cleanly
        if saved_state["arrangement"]:
            apparatus.order_equipment(saved_state["arrangement"])
        apparatus.set_knob(saved_state["knob"])
        for e in ("A", "B", "C"):
            if e in saved_state:
                apparatus.set_angle(e, saved_state[e])

    measured_vals = [r["measured"] for r in rows]
    residuals = [r["predicted"] - r["measured"] for r in rows]
    rmse = math.sqrt(statistics.fmean(e * e for e in residuals))
    spread = max(measured_vals) - min(measured_vals)
    mean = statistics.fmean(measured_vals)
    ss_tot = sum((m - mean) ** 2 for m in measured_vals)
    ss_res = sum(e * e for e in residuals)
    nrmse = rmse / spread if spread > 0 else math.inf
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    holdout_ok = spread > 0.05 and nrmse <= threshold

    result.update({
        "points_checked": len(rows),
        "knob": knob,
        "spread": spread,
        "rmse": rmse,
        "nrmse": nrmse,
        "r2": r2,
        "holdout_ok": holdout_ok,
        "discovered": bool(two_elements_used and holdout_ok and chi2_ok and not data_failed),
        "points": rows,
    })
    return result
