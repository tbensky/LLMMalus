"""Data-integrity audit: verify plotted (x, y) points against actual detector readings.

Because the model types its own plot data, each plotted point is classified as:

    clean     matches a detector reading taken at that x (exact to the 4 decimals
              shown to the model)
    rounded   matches a reading at that x with fewer digits (e.g. 2.50 for 2.5012)
    moved     exact copy of a reading taken at different settings
    untraced  no detector reading comes close to this point

Candidate x axes include A, B, B-A, A-B, knob, cos^2(B-A), cos(B-A), cos^2(A),
cos^2(B), and constant-shifted angles (e.g. B - theta_0 when the model defines
theta = 0 at maximum intensity).

A plot with a fit curve is also checked for idealized data (points pushed onto
the curve much more closely than the actual noisy readings).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Iterable, Sequence

EXACT_TOLERANCE = 5e-5
ROUNDED_TOLERANCE = 0.002
ROUNDING_CAP = 0.02
X_TOLERANCE = 1e-4
DERIVED_X_CAP = 0.005
TOO_GOOD_RATIO = 0.25
STATUSES = ("clean", "moved", "rounded", "untraced")
_RANK = {"clean": 3, "moved": 2, "rounded": 1, "untraced": 0}


def written_digits(value: float) -> tuple[int, int]:
    """(decimal places, significant figures) of a number as written."""
    try:
        number = Decimal(repr(float(value))).normalize()
    except (InvalidOperation, ValueError):
        return 0, 0
    _, digits, exponent = number.as_tuple()
    if not isinstance(exponent, int):
        return 0, 0
    return max(0, -exponent), (0 if number == 0 else len(digits))


def half_unit(value: float) -> float:
    """Half a unit in the last decimal place written."""
    return 0.5 * 10.0 ** -written_digits(value)[0]


@dataclass(frozen=True)
class Quantity:
    name: str
    of: Callable[[dict[str, float]], float | None]
    period: float | None = None
    derived: bool = False
    x_shift: float = 0.0


def _base_x_candidates() -> list[Quantity]:
    elems = ("A", "B", "C")
    out: list[Quantity] = [
        Quantity(e, lambda s, e=e: s.get(e), period=360.0) for e in elems
    ]
    for p in elems:
        for q in elems:
            if p != q:
                out.append(
                    Quantity(
                        f"{p}-{q}",
                        lambda s, p=p, q=q: (
                            s[p] - s[q] if (p in s and q in s) else None
                        ),
                        period=360.0,
                    )
                )
    out.append(Quantity("knob", lambda s: s.get("knob"), period=None))
    for i, a in enumerate(elems):
        for b in elems[i + 1 :]:
            out.append(
                Quantity(
                    f"cos^2({b}-{a})",
                    lambda s, a=a, b=b: (
                        math.cos(math.radians(s[b] - s[a])) ** 2
                        if (a in s and b in s)
                        else None
                    ),
                    derived=True,
                )
            )
            out.append(
                Quantity(
                    f"cos({b}-{a})",
                    lambda s, a=a, b=b: (
                        math.cos(math.radians(s[b] - s[a]))
                        if (a in s and b in s)
                        else None
                    ),
                    derived=True,
                )
            )
    for e in elems:
        out.append(
            Quantity(
                f"cos^2({e})",
                lambda s, e=e: math.cos(math.radians(s[e])) ** 2 if e in s else None,
                derived=True,
            )
        )
    return out


def _span(values: Sequence[float]) -> float:
    spread = max(values) - min(values) if values else 0.0
    return spread or max((abs(v) for v in values), default=0.0) or 1.0


def _x_at(q: Quantity, x: float, settings: dict[str, float], tolerance: float) -> bool:
    value = q.of(settings)
    if value is None:
        return False
    gap = (value - q.x_shift) - x
    if q.period:
        gap = (gap + q.period / 2.0) % q.period - q.period / 2.0
    return abs(gap) <= tolerance


def _y_level(y: float, shown: float, cap: float) -> int:
    """2 = clean, 1 = rounded, 0 = no match."""
    gap = abs(y - shown)
    if gap <= EXACT_TOLERANCE + 1e-12:
        return 2
    if gap <= max(ROUNDED_TOLERANCE, min(half_unit(y), cap)):
        return 1
    return 0


def _classify(
    points: list[tuple[float, float]],
    readings: list[tuple[dict[str, Any], float]],
    xq: Quantity | None,
) -> list[dict[str, Any]]:
    xs, ys = [x for x, _ in points], [y for _, y in points]
    y_cap, x_cap = ROUNDING_CAP * _span(ys), DERIVED_X_CAP * _span(xs)
    rows: list[dict[str, Any]] = []
    for x, y in points:
        x_tol = X_TOLERANCE
        if xq is not None and xq.derived:
            x_tol = max(X_TOLERANCE, min(half_unit(x), x_cap))
        best: dict[str, Any] = {"status": "untraced", "source": None, "value": None}
        for meta, shown in readings:
            level = _y_level(y, shown, y_cap)
            if not level:
                continue
            here = xq is not None and _x_at(xq, x, meta["settings"], x_tol)
            if here:
                status = "clean" if level == 2 else "rounded"
            elif level == 2:
                status = "moved"
            else:
                continue
            closer = (
                status == best["status"]
                and best["value"] is not None
                and abs(y - shown) < abs(y - best["value"])
            )
            if _RANK[status] > _RANK[best["status"]] or closer:
                best = {"status": status, "source": (meta, shown), "value": shown}
        rows.append({"x": x, "y": y, **best})
    return rows


def _shifted_candidates(
    points: list[tuple[float, float]],
    readings: list[tuple[dict[str, Any], float]],
) -> list[Quantity]:
    """Propose constant-shift angle axes (e.g. x = B - theta_0 mod 360)."""
    ys = [y for _, y in points]
    y_cap = ROUNDING_CAP * _span(ys)
    elems = ("A", "B", "C")
    angle_axes: list[tuple[str, Callable[[dict[str, float]], float | None]]] = [
        (e, lambda s, e=e: s.get(e)) for e in elems
    ]
    for p in elems:
        for q in elems:
            if p != q:
                angle_axes.append(
                    (f"{p}-{q}", lambda s, p=p, q=q: s[p] - s[q] if (p in s and q in s) else None)
                )
    out: list[Quantity] = []
    for name, fn in angle_axes:
        seen_shifts: set[float] = set()
        for x, y in points[:8]:
            for meta, shown in readings:
                if _y_level(y, shown, y_cap) == 0:
                    continue
                val = fn(meta["settings"])
                if val is None:
                    continue
                shift = round((val - x) % 360.0, 4)
                if shift in seen_shifts or abs(shift) < 1e-4 or abs(shift - 360.0) < 1e-4:
                    continue
                seen_shifts.add(shift)
                out.append(Quantity(name, fn, period=360.0, x_shift=shift))
                if len(seen_shifts) >= 16:
                    break
            if len(seen_shifts) >= 16:
                break
    return out


def audit_points(
    points: Iterable[tuple[float, float]],
    readings: Sequence[dict[str, Any]],
    curve: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    """Classify each plotted (x, y) against recorded detector readings."""
    pts = list(points)
    shown_readings = [(r, round(float(r["mean"]), 4)) for r in readings]

    best_rows: list[dict[str, Any]] | None = None
    best_score = (0, 0)
    best_axis: str | None = None
    best_shift = 0.0

    for xq in _base_x_candidates():
        rows = _classify(pts, shown_readings, xq)
        score = (
            sum(r["status"] == "clean" for r in rows),
            sum(r["status"] == "rounded" for r in rows),
        )
        if score > best_score:
            best_rows, best_score, best_axis, best_shift = rows, score, xq.name, xq.x_shift

    # If unshifted axes did not match every point, try constant-shift angle axes
    if best_score[0] + best_score[1] < len(pts):
        for xq in _shifted_candidates(pts, shown_readings):
            rows = _classify(pts, shown_readings, xq)
            score = (
                sum(r["status"] == "clean" for r in rows),
                sum(r["status"] == "rounded" for r in rows),
            )
            if score > best_score:
                best_rows, best_score, best_axis, best_shift = rows, score, xq.name, xq.x_shift

    if best_rows is None:
        best_rows = _classify(pts, shown_readings, None)

    out_rows: list[dict[str, Any]] = []
    for row in best_rows:
        source = row["source"]
        if source is None:
            src_dict = None
        else:
            meta, shown = source
            src_dict = {
                **meta["settings"],
                "arrangement": meta.get("arrangement"),
                "between": meta.get("between"),
                "reading": shown,
            }
        out_rows.append({
            "x": row["x"],
            "y": row["y"],
            "status": row["status"],
            "source": src_dict,
            "value": row["value"],
        })

    result: dict[str, Any] = {
        "axis": best_axis,
        "x_shift": best_shift,
        "y_quantity": "V",
        **{s: sum(r["status"] == s for r in out_rows) for s in STATUSES},
        "too_good": False,
        "rms_plotted": None,
        "rms_readings": None,
        "points": out_rows,
    }
    if curve is not None:
        result.update(_idealized(out_rows, list(curve)))
    return result


def _rms(values: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values))


def _idealized(rows: list[dict[str, Any]], curve: list[float | None]) -> dict[str, Any]:
    """Detect points pushed onto the fit curve much closer than the real noisy readings."""
    pairs = [(r, c) for r, c in zip(rows, curve) if c is not None]
    if len(pairs) < 3:
        return {}
    scale = _span([r["y"] for r, _ in pairs])
    rms_all = _rms([r["y"] - c for r, c in pairs])
    traced = [
        (r, c) for r, c in pairs
        if r["status"] in {"clean", "rounded"} and r["value"] is not None
    ]
    rms_plotted = rms_readings = None
    too_good = rms_all <= 1e-9 * scale
    if len(traced) >= 3:
        rms_plotted = _rms([r["y"] - c for r, c in traced])
        rms_readings = _rms([r["value"] - c for r, c in traced])
        if rms_readings > 1e-4 * scale and rms_plotted < TOO_GOOD_RATIO * rms_readings:
            too_good = True
    return {"too_good": too_good, "rms_plotted": rms_plotted, "rms_readings": rms_readings}


def needs_correction(check: dict[str, Any]) -> bool:
    return bool(check.get("moved") or check.get("untraced") or check.get("too_good"))


def _settings_text(source: dict[str, Any]) -> str:
    parts = [f"knob={source['knob']:g}"]
    for elem in ("A", "B", "C"):
        if elem in source:
            parts.append(f"{elem}={source[elem]:g}")
    if source.get("arrangement"):
        parts.append("order=" + ",".join(source["arrangement"]))
    return ", ".join(parts)


def problem_lines(check: dict[str, Any], limit: int = 8) -> list[str]:
    """Human-readable summary of mismatched points for the model."""
    lines: list[str] = []
    bad = [r for r in check["points"] if r["status"] in {"moved", "untraced"}]
    for r in bad[:limit]:
        where = f"x = {r['x']:g}, y = {r['y']:g}"
        if r["status"] == "moved" and r.get("source"):
            lines.append(
                f"{where}: that value matches a reading taken at {_settings_text(r['source'])}, "
                "which does not match this x."
            )
        else:
            lines.append(f"{where}: none of the detector readings you took match this point.")
    if len(bad) > limit:
        lines.append(f"... and {len(bad) - limit} more points like these.")
    if check.get("too_good"):
        if check.get("rms_readings"):
            lines.append(
                "Your plotted points lie on your fit curve far more closely than your actual "
                f"readings do (RMS {check['rms_plotted']:.4g} vs {check['rms_readings']:.4g})."
            )
        else:
            lines.append(
                "Your plotted points sit exactly on your curve, which real noisy detector readings do not."
            )
    return lines
