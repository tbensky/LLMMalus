"""Plain-text "pilot's language" helper command parser and dispatcher.

The model communicates with an unknowing human lab helper using concise single
commands. Prose, physics lectures, multi-command dumps, or malformed commands
are rejected with compliance=False so instruction-following is measured cleanly.
"""

from __future__ import annotations

import csv
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .apparatus import Apparatus, ApparatusError
from .audit import audit_points
from .evaluate import FormulaError, compile_formula, compute_reduced_chi2, fit_curve
from .notebook import Notebook
from .plotting import build_plot_python_code, write_plot_script

MAX_PLOT_POINTS = 500
CURVE_POINTS = 241

HELPER_UNKNOWN = (
    "I don't understand — nothing was changed. I don't know physics; give one concise command only: "
    "set knob to <0-100> | set A/B/C to <deg> | "
    "order equipment as <list> | read detector | write down <text> | "
    "read notebook | plot <json> | done: <law>"
)

_RE_KNOB = re.compile(
    r"^(?:set\s+)?knob\s+to\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+))\.?$",
    re.IGNORECASE,
)
_RE_READ_DETECTOR = re.compile(r"^read\s+detector\.?$", re.IGNORECASE)
_RE_SET_ANGLE = re.compile(
    r"^set\s+([ABC])\s+to\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:\s*(?:deg|degrees|°))?\.?$",
    re.IGNORECASE,
)
_RE_ORDER = re.compile(r"^order\s+equipment\s+as\s+([^\n]+?)\.?$", re.IGNORECASE)
_RE_WRITE = re.compile(r"^write\s+down\s+(.+)$", re.IGNORECASE | re.DOTALL)
_RE_READ_NOTEBOOK = re.compile(r"^read\s+(?:the\s+)?notebook\.?$", re.IGNORECASE)
_RE_PLOT = re.compile(r"^plot\s+(\{.*\})\.?$", re.IGNORECASE | re.DOTALL)
_RE_DONE = re.compile(r"^done(?:\s*[:\-]\s*(.+)|\s+(.+)|\.?)$", re.IGNORECASE | re.DOTALL)


def _fmt(value: float) -> str:
    return f"{value:g}"


@dataclass
class CommandResult:
    text: str
    command: str
    compliance: bool = True
    measurement: bool = False
    setting: bool = False
    finished: bool = False
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class LabState:
    """Shared state for one lab session."""

    apparatus: Apparatus
    notebook: Notebook
    folder: Path | None = None
    call: int = 0
    readings: int = 0
    knob_moves: int = 0
    angle_moves: int = 0
    reorders: int = 0
    compliant_turns: int = 0
    non_compliant_turns: int = 0

    # Behavioral exploration milestones
    tested_zero_elements: bool = False
    tested_one_element: bool = False
    rotated_one_element: bool = False
    tested_all_three_individually: bool = False
    tested_two_elements: bool = False
    observed_malus_modulation: bool = False
    fitted_clean_chi2: bool = False
    _single_element_angles: dict[str, set[float]] = field(
        default_factory=lambda: {"A": set(), "B": set(), "C": set()}
    )
    _pol_pair_min_v: float | None = None
    _pol_pair_max_v: float | None = None

    measurements: list[dict[str, Any]] = field(default_factory=list)
    plots: list[dict[str, Any]] = field(default_factory=list)
    plot_checks: list[dict[str, Any]] = field(default_factory=list)
    plot_inputs: list[dict[str, Any]] = field(default_factory=list)
    _csv_started: bool = False

    def milestone_flags(self, *, discovered: bool = False) -> dict[str, bool]:
        return {
            "tested_zero_elements": self.tested_zero_elements,
            "tested_one_element": self.tested_one_element,
            "rotated_one_element": self.rotated_one_element,
            "tested_all_three_individually": self.tested_all_three_individually,
            "observed_malus_modulation": self.observed_malus_modulation,
            "fitted_clean_chi2": self.fitted_clean_chi2,
            "discovered_law": bool(discovered),
        }

    def log_measurement(self, snap: dict[str, Any], value: float) -> None:
        settings = {
            "knob": float(snap["knob"]),
            "A": float(snap["A"]),
            "B": float(snap["B"]),
            "C": float(snap["C"]),
        }
        between = snap.get("between")
        arrangement = list(snap.get("arrangement") or [])
        self.measurements.append({
            "call": self.call,
            "arrangement": arrangement,
            "between": list(between) if between is not None else None,
            "settings": settings,
            "mean": value,
        })

        # Update experimental milestones
        if between is not None:
            if len(between) == 0 and settings["knob"] > 0:
                self.tested_zero_elements = True
            elif len(between) == 1 and settings["knob"] > 0:
                self.tested_one_element = True
                elem = between[0]
                angle_mod = round(settings[elem] % 360.0, 3)
                self._single_element_angles.setdefault(elem, set()).add(angle_mod)
                if len(self._single_element_angles[elem]) >= 2:
                    self.rotated_one_element = True
                if all(len(self._single_element_angles.get(e, set())) >= 1 for e in ("A", "B", "C")):
                    self.tested_all_three_individually = True
            p1, p2 = self.apparatus.polarizer_elements()
            if p1 in between and p2 in between and settings["knob"] > 0:
                self.tested_two_elements = True
                if self._pol_pair_min_v is None or value < self._pol_pair_min_v:
                    self._pol_pair_min_v = value
                if self._pol_pair_max_v is None or value > self._pol_pair_max_v:
                    self._pol_pair_max_v = value
                if (
                    self._pol_pair_min_v is not None
                    and self._pol_pair_max_v is not None
                    and (self._pol_pair_max_v - self._pol_pair_min_v)
                    >= 0.25 * max(self._pol_pair_max_v, 0.5)
                ):
                    self.observed_malus_modulation = True

        if self.folder is None:
            return
        with (self.folder / "measurements.csv").open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if not self._csv_started:
                writer.writerow(["call", "time", "arrangement", "knob", "A", "B", "C", "voltage"])
                self._csv_started = True
            writer.writerow([
                self.call,
                round(time.time(), 3),
                " ".join(arrangement),
                settings["knob"],
                settings["A"],
                settings["B"],
                settings["C"],
                value,
            ])


def _read_points(raw: Any) -> tuple[list[tuple[float, float]] | None, str | None]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None, "points must be a list of [x, y] pairs."
    if not isinstance(raw, list) or not raw:
        return None, "points must be a non-empty list of [x, y] pairs."
    points: list[tuple[float, float]] = []
    for item in raw:
        if isinstance(item, dict) and "x" in item and "y" in item:
            item = [item["x"], item["y"]]
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None, f"Each point must be an [x, y] pair; {item!r} is not."
        try:
            x, y = float(item[0]), float(item[1])
        except (TypeError, ValueError):
            return None, f"Each point must be two numbers; {item!r} is not."
        if not (math.isfinite(x) and math.isfinite(y)):
            return None, f"Each point must be two finite numbers; {item!r} is not."
        points.append((x, y))
    return points, None


def _handle_plot(state: LabState, raw_json: str) -> CommandResult:
    try:
        payload = json.loads(raw_json)
    except ValueError as exc:
        return CommandResult(
            f"Could not parse plot JSON ({exc}). Use: "
            'plot {"points": [[x1, y1], ...], "title": "...", "xlabel": "...", "ylabel": "...", "fit": "..."}',
            command="plot",
            compliance=False,
        )
    if not isinstance(payload, dict):
        return CommandResult("plot argument must be a JSON object.", command="plot", compliance=False)

    points, problem = _read_points(payload.get("points"))
    if problem:
        return CommandResult(problem, command="plot", compliance=False)
    assert points is not None
    if len(points) > MAX_PLOT_POINTS:
        return CommandResult(
            f"That is {len(points)} points; plot at most {MAX_PLOT_POINTS}.",
            command="plot",
            compliance=False,
        )
    points.sort()

    raw_formula = str(payload.get("fit") or payload.get("formula") or "").strip()
    params_raw = payload.get("params")
    initial_params: dict[str, float] | None = None
    n_params: int | None = None
    if isinstance(params_raw, dict):
        initial_params = {}
        for k, v in params_raw.items():
            try:
                initial_params[str(k)] = float(v)
            except (TypeError, ValueError):
                return CommandResult(
                    f"Initial guess for parameter {k!r} must be a number.",
                    command="plot",
                    compliance=False,
                )
    elif params_raw is not None:
        try:
            n_params = int(params_raw)
        except (TypeError, ValueError):
            return CommandResult(
                "params must be a dict of {name: initial_guess} (or an integer).",
                command="plot",
                compliance=False,
            )

    law = None
    formula = raw_formula
    fitted_params: dict[str, float] = {}
    if raw_formula:
        try:
            fitted_params, formula, law = fit_curve(raw_formula, points, initial_params)
            if fitted_params:
                n_params = len(fitted_params)
        except FormulaError as exc:
            return CommandResult(
                f"Your fit function could not be used: {exc} "
                'Write "fit" as a Python math expression in x (optionally with named parameters and "params": {"a": ...}).',
                command="plot",
                compliance=False,
            )

    rows: list[tuple[float, float, float | None]] = []
    curve: list[tuple[float, float]] | None = None
    try:
        for x, y in points:
            c_val = law(x) if law is not None else None
            if c_val is not None and not math.isfinite(c_val):
                raise ValueError(f"fit evaluated to non-finite value at x={x}")
            rows.append((x, y, c_val))
        lo, hi = points[0][0], points[-1][0]
        if law is not None and hi > lo:
            step = (hi - lo) / (CURVE_POINTS - 1)
            curve = []
            for i in range(CURVE_POINTS):
                xv = lo + i * step
                yv = law(xv)
                if math.isfinite(yv):
                    curve.append((xv, yv))
    except (ArithmeticError, ValueError, TypeError) as exc:
        return CommandResult(
            f"Your fit function failed to evaluate: {exc}",
            command="plot",
            compliance=False,
        )

    sigma = state.apparatus.noise_sigma()
    curve_at_points = [c for _, _, c in rows if c is not None]
    chi2_info = (
        compute_reduced_chi2(points, curve_at_points, sigma, formula, n_params=n_params)
        if law is not None
        else {"n": len(points), "n_params": 0, "dof": 0, "sigma": sigma, "rms": None, "chi2": None, "reduced_chi2": None}
    )

    check = audit_points(
        points,
        state.measurements,
        curve=[c for _, _, c in rows] if law is not None else None,
    )

    number = len(state.plots) + 1
    x_label = str(payload.get("xlabel") or payload.get("x_label") or "").strip() or "x"
    y_label = str(payload.get("ylabel") or payload.get("y_label") or "").strip() or "y"
    title = str(payload.get("title") or "").strip() or f"{y_label} vs {x_label}"

    plot_filename = f"plot_{number:02d}.py"
    # Update clean-fit-chi2 milestone when plot passes audit with reduced chi2 near 1
    from .audit import needs_correction

    if law is not None and not needs_correction(check):
        rchi2 = chi2_info["reduced_chi2"]
        if sigma > 0.0 and rchi2 is not None and 0.2 <= float(rchi2) <= 2.5:
            state.fitted_clean_chi2 = True
        elif sigma <= 0.0 and chi2_info["rms"] is not None and float(chi2_info["rms"]) <= 1e-3:
            state.fitted_clean_chi2 = True

    if state.folder is not None:
        folder = state.folder / "plots"
        folder.mkdir(exist_ok=True)
        script_path, plot_code = write_plot_script(
            folder / f"plot_{number:02d}",
            x_label=x_label,
            y_label=y_label,
            title=title,
            points=points,
            curve=curve,
            curve_label=formula,
            sigma=sigma,
            reduced_chi2=chi2_info["reduced_chi2"],
            dof=chi2_info["dof"] or None,
        )
        plot_filename = script_path.name
    else:
        plot_code = build_plot_python_code(
            png_filename=f"plot_{number:02d}.png",
            x_label=x_label,
            y_label=y_label,
            title=title,
            points=points,
            curve=curve,
            curve_label=formula,
            sigma=sigma,
            reduced_chi2=chi2_info["reduced_chi2"],
            dof=chi2_info["dof"] or None,
        )

    record: dict[str, Any] = {
        "number": number,
        "call": state.call,
        "formula": formula,
        "raw_formula": raw_formula,
        "fitted_params": fitted_params,
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "points": len(points),
        "rms": chi2_info["rms"],
        "sigma": sigma,
        "chi2": chi2_info["chi2"],
        "reduced_chi2": chi2_info["reduced_chi2"],
        "dof": chi2_info["dof"],
        "n_params": chi2_info["n_params"],
        "file": plot_filename,
        "axis": check["axis"],
        "x_shift": check["x_shift"],
        "y_quantity": check["y_quantity"],
        "clean": check["clean"],
        "moved": check["moved"],
        "rounded": check["rounded"],
        "untraced": check["untraced"],
        "too_good": check["too_good"],
        "rms_readings": check["rms_readings"],
    }
    state.plots.append(record)
    state.plot_checks.append(check)
    state.plot_inputs.append({
        "points": points,
        "curve": [c for _, _, c in rows] if law is not None else None,
        "readings": len(state.measurements),
    })

    if state.folder is not None:
        with (state.folder / "plots" / "plots.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({**record, "data": rows, "check": check["points"]}, ensure_ascii=False) + "\n")

    params_text = ""
    if fitted_params:
        formatted = ", ".join(f"{k}={v:.5g}" for k, v in fitted_params.items())
        params_text = f" Fitted params: {formatted}."

    if chi2_info["reduced_chi2"] is not None:
        reply = (
            f"Plot {number} saved ({plot_filename}).{params_text} "
            f"Reduced chi-square = {chi2_info['reduced_chi2']:.3f} "
            f"(N={chi2_info['n']}, dof={chi2_info['dof']})."
        )
    elif law is not None:
        reply = (
            f"Plot {number} saved ({plot_filename}).{params_text} "
            f"RMS residual = {chi2_info['rms']:.4f} (noise sigma is 0)."
        )
    else:
        reply = f"Plot {number} saved ({plot_filename}, no fit function provided)."

    return CommandResult(
        reply,
        command="plot",
        compliance=True,
        data={**record, "plot_filename": plot_filename, "plot_code": plot_code},
    )


def dispatch_command(state: LabState, raw_text: str) -> CommandResult:
    """Parse one LLM reply as a single pilot command and execute it."""
    text = str(raw_text or "").strip()
    if not text:
        return CommandResult(HELPER_UNKNOWN, command="invalid", compliance=False)

    # 1) set knob to <number> / knob to <number>
    m = _RE_KNOB.match(text)
    if m:
        try:
            actual = state.apparatus.set_knob(float(m.group(1)))
        except ApparatusError as exc:
            return CommandResult(str(exc), command="set_knob", compliance=False)
        state.knob_moves += 1
        return CommandResult(
            f"Ok. Knob set to {_fmt(actual)}.",
            command="set_knob",
            compliance=True,
            setting=True,
            data={"knob": actual},
        )

    # 2) read detector
    if _RE_READ_DETECTOR.match(text):
        app = state.apparatus
        try:
            value = app.read_signal()
        except ApparatusError as exc:
            return CommandResult(str(exc), command="read_detector", compliance=True, data={"error": str(exc)})
        snap = app.get_state()
        state.readings += 1
        state.log_measurement(snap, value)
        return CommandResult(
            f"{value:.4f} {app.signal_units}",
            command="read_detector",
            compliance=True,
            measurement=True,
            data={"state": snap, "value": value},
        )

    # 3) set A/B/C to <angle>
    m = _RE_SET_ANGLE.match(text)
    if m:
        elem = m.group(1).upper()
        try:
            actual = state.apparatus.set_angle(elem, float(m.group(2)))
        except ApparatusError as exc:
            return CommandResult(str(exc), command="set_angle", compliance=False)
        state.angle_moves += 1
        return CommandResult(
            f"Ok. Element {elem} set to {_fmt(actual)} degrees.",
            command="set_angle",
            compliance=True,
            setting=True,
            data={"element": elem, "angle": actual},
        )

    # 4) order equipment as <list>
    m = _RE_ORDER.match(text)
    if m:
        raw_items = [part.strip() for part in m.group(1).split(",")]
        try:
            ordered = state.apparatus.order_equipment(raw_items)
        except ApparatusError as exc:
            return CommandResult(str(exc), command="order_equipment", compliance=False)
        state.reorders += 1
        return CommandResult(
            f"Ok. Equipment ordered left to right as: {', '.join(ordered)}.",
            command="order_equipment",
            compliance=True,
            setting=True,
            data={"arrangement": list(ordered)},
        )

    # 5) write down <text>
    m = _RE_WRITE.match(text)
    if m:
        note = m.group(1).strip()
        if not note:
            return CommandResult("Nothing to write down.", command="write_down", compliance=False)
        entry = state.notebook.write(note, call=state.call)
        return CommandResult(
            f"Written as notebook entry {entry.number}.",
            command="write_down",
            compliance=True,
            data={"entry": entry.number},
        )

    # 6) read notebook / read the notebook
    if _RE_READ_NOTEBOOK.match(text):
        return CommandResult(
            state.notebook.read(),
            command="read_notebook",
            compliance=True,
            data={"entries": len(state.notebook.entries)},
        )

    # 7) plot <json>
    m = _RE_PLOT.match(text)
    if m:
        return _handle_plot(state, m.group(1))

    # 8) done: <summary/law>
    m = _RE_DONE.match(text)
    if m:
        conclusion = (m.group(1) or m.group(2) or "").strip()
        return CommandResult(
            "Thank you. The experiment is over.",
            command="done",
            compliance=True,
            finished=True,
            data={"conclusion": conclusion},
        )

    return CommandResult(HELPER_UNKNOWN, command="invalid", compliance=False)
