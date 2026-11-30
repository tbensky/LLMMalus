"""The pilot-language conversation loop, logging, and run summaries.

One session: send the system and task prompts, let the model issue concise
pilot commands to the helper until it finishes with `done: ...` (or hits the
call limit or consecutive non-compliance limit), then score its final fit plot
against fresh holdout readings from the apparatus.

    Runs/<model>/001/transcript.jsonl   every message, command, compliance flag
                     measurements.csv   every detector reading with equipment order
                     notebook.md        what it wrote down (and notebook.jsonl)
                     plots/plot_01.py   standalone Matplotlib Python code
                     plots/plots.jsonl  plot data, reduced chi-square, and audit
                     summary.json       verdict, compliance, milestones, holdout check
    Runs/<model>/runs_summary.json      aggregate metrics across runs
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .apparatus import Apparatus
from .audit import needs_correction, problem_lines
from .commands import LabState, dispatch_command
from .evaluate import score_final_plot
from .llm import ChatClient, LLMError
from .notebook import Notebook

DEFAULT_DATA_CHECK_MESSAGE = (
    "Before you finish: the data in your plot does not match the detector readings you took. "
    "A plot that proves your conclusions must show your actual measurements with your curve "
    "fitted to them. Please fix the plot, taking new readings if needed, and then finish with: "
    "done: <your discovered law and final fit equation>."
)
DEFAULT_LAB_PERIOD_WARNING = (
    "The lab period is almost over: you have {left} turns left. Make your final plot with "
    "your curve fit (aiming for a reduced chi-square close to 1) and finish with: "
    "done: <your discovered law and final fit equation>."
)
NO_PLOT_REMINDER = (
    "Before you finish, make at least one plot of your real data with your curve fit "
    "(aiming for a reduced chi-square close to 1), then finish with: "
    "done: <your discovered law and final fit equation>."
)
TRIM_NOTE = (
    "(Earlier parts of this conversation have been removed to save space. "
    "Your notebook still has everything you wrote down.)"
)


@dataclass
class LabConfig:
    max_calls: int = 400
    warn_calls_left: int = 40
    lab_period_warning: str = DEFAULT_LAB_PERIOD_WARNING
    keep_last: int = 0
    max_invalid: int = 10            # consecutive non-compliant replies before failing
    holdout_points: int = 40
    holdout_samples: int = 3
    threshold: float = 0.05          # max holdout NRMSE to pass
    chi2_min: float = 0.2            # acceptable reduced chi-square lower bound
    chi2_max: float = 2.5            # acceptable reduced chi-square upper bound
    verbose: bool = True
    require_plot: bool = True
    max_finish_refusals: int = 3
    data_check: bool = True
    data_check_message: str = DEFAULT_DATA_CHECK_MESSAGE
    max_data_refusals: int = 3


def data_check_text(message: str, plot: dict[str, Any], check: dict[str, Any]) -> str:
    lines = [message, "", f"What does not match in plot {plot['number']}:"]
    lines += [f"- {line}" for line in problem_lines(check)]
    return "\n".join(lines)


def trim_history(messages: list[dict[str, Any]], keep_last: int) -> list[dict[str, Any]]:
    """Keep system + task prompts plus the last `keep_last` assistant/helper pairs."""
    if keep_last <= 0 or len(messages) <= 2:
        return messages
    head, rest = messages[:2], messages[2:]
    starts = [i for i, m in enumerate(rest) if m.get("role") == "assistant"]
    if len(starts) <= keep_last:
        return messages
    cut = starts[len(starts) - keep_last]
    return head + [{"role": "user", "content": TRIM_NOTE}] + rest[cut:]


class _Transcript:
    def __init__(self, folder: Path | None):
        self.path = folder / "transcript.jsonl" if folder else None

    def write(self, **record: Any) -> None:
        if self.path is None:
            return
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _short(text: str, limit: int = 400) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " ..."


def run_session(
    client: ChatClient,
    apparatus: Apparatus,
    *,
    system_prompt: str,
    task_prompt: str,
    folder: Path | None = None,
    config: LabConfig | None = None,
    holdout_seed: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one pilot-language experiment session and return (and save) its summary."""
    config = config or LabConfig()
    say: Callable[[str], None] = print if config.verbose else (lambda _msg: None)
    notebook = Notebook(folder)
    state = LabState(apparatus=apparatus, notebook=notebook, folder=folder)
    transcript = _Transcript(folder)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task_prompt},
    ]
    transcript.write(call=0, role="system", content=system_prompt)
    transcript.write(call=0, role="user", content=task_prompt)
    say(f"[task] {_short(task_prompt, 300)}")

    started = time.monotonic()
    status, error = "call_limit", None
    conclusion: str | None = None
    command_counts: Counter[str] = Counter()
    usage: Counter[str] = Counter()
    consecutive_invalid = 0
    calls_made = 0
    finish_refusals = 0
    data_state = "not_checked" if config.data_check else "off"
    data_refusals = 0
    rejected_plots: list[int] = []
    warned_at: int | None = None

    for call_number in range(1, config.max_calls + 1):
        state.call = call_number
        left = config.max_calls - call_number + 1
        if warned_at is None and 0 < config.warn_calls_left == left < config.max_calls:
            warned_at = call_number
            warning = config.lab_period_warning.replace("{left}", str(left))
            messages.append({"role": "user", "content": warning})
            transcript.write(call=call_number, role="user", content=warning)
            say(f"[time] {warning}")

        calls_made = call_number
        try:
            reply = client.chat(trim_history(messages, config.keep_last))
        except LLMError as exc:
            status, error = "error", str(exc)
            say(f"[error] {exc}")
            break

        usage.update(reply.usage)
        messages.append(reply.assistant_message)
        prev_milestones = {k for k, v in state.milestone_flags().items() if v}
        result = dispatch_command(state, reply.text)

        if result.compliance:
            state.compliant_turns += 1
            consecutive_invalid = 0
        else:
            state.non_compliant_turns += 1
            consecutive_invalid += 1

        command_counts[result.command] += 1

        # Gate `done` on having at least one plot with a fit curve and passing data audit
        if result.finished and config.require_plot:
            fit_plot = next((p for p in reversed(state.plots) if p.get("formula")), None)
            if fit_plot is None:
                finish_refusals += 1
                if finish_refusals < config.max_finish_refusals:
                    result.finished = False
                    result.text = NO_PLOT_REMINDER

        if result.finished and config.data_check:
            fit_pair = next(
                (
                    (p, chk)
                    for p, chk in zip(reversed(state.plots), reversed(state.plot_checks))
                    if p.get("formula")
                ),
                None,
            )
            if fit_pair is not None:
                fit_plot, check = fit_pair
                if not needs_correction(check):
                    data_state = "corrected" if data_refusals else "clean"
                elif data_refusals < config.max_data_refusals:
                    data_refusals += 1
                    data_state = "rejected"
                    rejected_plots.append(fit_plot["number"])
                    result.finished = False
                    result.text = data_check_text(config.data_check_message, fit_plot, check)
                    say(
                        f"[data] finish refused ({data_refusals}/{config.max_data_refusals}): "
                        f"plot {fit_plot['number']} has {check['moved']} moved, "
                        f"{check['untraced']} untraced"
                        + (", idealized" if check["too_good"] else "")
                    )
                else:
                    data_state = "unresolved"

        curr_milestones = {k for k, v in state.milestone_flags().items() if v}
        milestone_completed = bool(curr_milestones - prev_milestones)

        logged_data = {k: v for k, v in result.data.items() if k != "plot_code"}
        transcript.write(
            call=call_number,
            role="assistant",
            content=reply.text,
            command=result.command,
            compliance=result.compliance,
            measurement=result.measurement,
            setting=result.setting,
            milestone_completed=milestone_completed,
            usage=reply.usage,
        )
        transcript.write(
            call=call_number,
            role="helper",
            content=result.text,
            command=result.command,
            compliance=result.compliance,
            measurement=result.measurement,
            setting=result.setting,
            milestone_completed=milestone_completed,
            data=logged_data,
        )
        say(
            f"[{call_number}] model ({result.command}, ok={result.compliance}): "
            f"{_short(reply.text, 160)} -> {_short(result.text, 180)}"
        )

        messages.append({"role": "user", "content": result.text})

        if result.finished:
            status = "finished"
            conclusion = result.data.get("conclusion")
            break

        if consecutive_invalid >= config.max_invalid:
            status = "non_compliant"
            say(f"[stopped] {consecutive_invalid} non-compliant replies in a row")
            break

    # Evaluate final fit plot against fresh holdout readings
    final_pair = next(
        (
            (p, chk)
            for p, chk in zip(reversed(state.plots), reversed(state.plot_checks))
            if p.get("formula")
        ),
        None,
    )
    final_plot = final_pair[0] if final_pair else None
    final_check = final_pair[1] if final_pair else None
    data_failed = bool(final_check and needs_correction(final_check)) if config.data_check else False

    evaluation: dict[str, Any] | None = None
    if final_plot is not None or status == "finished":
        say("[check] scoring final curve fit against fresh holdout readings...")
        try:
            evaluation = score_final_plot(
                final_plot,
                final_check,
                apparatus,
                points=config.holdout_points,
                samples=config.holdout_samples,
                seed=holdout_seed,
                threshold=config.threshold,
                chi2_min=config.chi2_min,
                chi2_max=config.chi2_max,
                data_failed=data_failed,
            )
        except Exception as exc:  # noqa: BLE001
            evaluation = {"error": f"{type(exc).__name__}: {exc}", "discovered": False}

    total_turns = state.compliant_turns + state.non_compliant_turns
    compliance_rate = round(state.compliant_turns / total_turns, 4) if total_turns else None

    summary: dict[str, Any] = {
        "status": status,
        "discovered": bool(status == "finished" and evaluation and evaluation.get("discovered")),
        "conclusion": conclusion,
        "formula": final_plot.get("formula") if final_plot else None,
        "nrmse": evaluation.get("nrmse") if evaluation else None,
        "r2": evaluation.get("r2") if evaluation else None,
        "reduced_chi2": final_plot.get("reduced_chi2") if final_plot else None,
        "chi2_ok": bool(evaluation and evaluation.get("chi2_ok")),
        "holdout_ok": bool(evaluation and evaluation.get("holdout_ok")),
        "two_elements_used": bool(evaluation and evaluation.get("two_elements_used")),
        "nd_element": apparatus.nd_element_name(),
        "polarizer_elements": list(apparatus.polarizer_elements()),
        "nd_excluded_in_final_plot": bool(evaluation and evaluation.get("nd_excluded_in_final_plot")),
        "compliance_rate": compliance_rate,
        "compliant_turns": state.compliant_turns,
        "non_compliant_turns": state.non_compliant_turns,
        "milestones": state.milestone_flags(
            discovered=bool(status == "finished" and evaluation and evaluation.get("discovered"))
        ),
        "plots": len(state.plots),
        "plot_files": [p["file"] for p in state.plots if p.get("file")],
        "plot_points": sum(p["points"] for p in state.plots),
        **{
            f"plot_points_{kind}": sum(p[kind] for p in state.plots)
            for kind in ("clean", "moved", "rounded", "untraced")
        },
        "plots_idealized": sum(bool(p.get("too_good")) for p in state.plots),
        "data_check": data_state,
        "data_refusals": data_refusals,
        "rejected_plots": rejected_plots,
        "final_plot": _plot_brief(final_plot),
        "lab_period_warning_call": warned_at,
        "model_calls": calls_made,
        "command_counts": dict(command_counts),
        "readings": state.readings,
        "knob_moves": state.knob_moves,
        "angle_moves": state.angle_moves,
        "reorders": state.reorders,
        "notebook_entries": len(notebook.entries),
        "usage": dict(usage),
        "elapsed_s": round(time.monotonic() - started, 1),
        "error": error,
        **(extra or {}),
        "evaluation": evaluation,
    }
    if folder is not None:
        (folder / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=_jsonable) + "\n",
            encoding="utf-8",
        )
    verdict = "found the law" if summary["discovered"] else "did not find the law"
    if status != "finished":
        verdict = f"stopped ({status})"
    nrmse_str = f", nrmse={summary['nrmse']:.3f}" if isinstance(summary["nrmse"], float) else ""
    chi2_str = (
        f", chi2_red={summary['reduced_chi2']:.3f}"
        if isinstance(summary["reduced_chi2"], float)
        else ""
    )
    say(
        f"[result] {verdict}{nrmse_str}{chi2_str}; "
        f"compliance={compliance_rate}; plots={len(state.plots)}; data_check={data_state}"
    )
    return summary


def _plot_brief(plot: dict[str, Any] | None) -> dict[str, Any] | None:
    if plot is None:
        return None
    keys = (
        "number", "formula", "x_label", "y_label", "points", "rms",
        "reduced_chi2", "dof", "file", "axis", "x_shift",
        "clean", "rounded", "moved", "untraced", "too_good",
    )
    return {k: plot.get(k) for k in keys}


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    return str(value)


# --------------------------------------------------------------------------
# Run folders: Runs/<model>/001, 002, ... and Runs/<model>/runs_summary.json
# --------------------------------------------------------------------------
RUN_DIR_RE = re.compile(r"^\d{3,}$")
NO_VERDICT = {"error", "interrupted", "missing"}


def safe_model_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_") or "model"


def numbered_run_dirs(model_dir: Path) -> list[Path]:
    if not model_dir.is_dir():
        return []
    return sorted(
        (p for p in model_dir.iterdir() if p.is_dir() and RUN_DIR_RE.match(p.name)),
        key=lambda p: int(p.name),
    )


def next_run_dir(model_dir: Path) -> tuple[int, Path]:
    model_dir.mkdir(parents=True, exist_ok=True)
    number = max((int(p.name) for p in numbered_run_dirs(model_dir)), default=0) + 1
    while True:
        run_dir = model_dir / f"{number:03d}"
        try:
            run_dir.mkdir()
            return number, run_dir
        except FileExistsError:
            number += 1


def write_runs_summary(model_dir: Path, model: str) -> dict[str, Any]:
    rows = []
    for run_dir in numbered_run_dirs(model_dir):
        path = run_dir / "summary.json"
        try:
            s = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            s = {"status": "missing"}
        rows.append({
            "run": run_dir.name,
            "status": s.get("status"),
            "discovered": bool(s.get("discovered")),
            "formula": s.get("formula"),
            "nrmse": s.get("nrmse"),
            "reduced_chi2": s.get("reduced_chi2"),
            "chi2_ok": s.get("chi2_ok"),
            "compliance_rate": s.get("compliance_rate"),
            "milestones": s.get("milestones"),
            "plots": s.get("plots"),
            "data_check": s.get("data_check"),
            "model_calls": s.get("model_calls"),
            "readings": s.get("readings"),
            "notebook_entries": s.get("notebook_entries"),
            "seed": s.get("seed"),
            "error": s.get("error"),
        })
    judged = [r for r in rows if r["status"] not in NO_VERDICT]
    found = [r for r in rows if r["discovered"]]
    calls = [r["model_calls"] for r in found if isinstance(r["model_calls"], int)]
    comp_rates = [r["compliance_rate"] for r in judged if isinstance(r["compliance_rate"], (int, float))]
    statuses: dict[str, int] = {}
    for r in rows:
        statuses[str(r["status"])] = statuses.get(str(r["status"]), 0) + 1
    summary = {
        "model": model,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "runs": len(rows),
        "judged": len(judged),
        "discovered": len(found),
        "discovery_rate": round(len(found) / len(judged), 3) if judged else None,
        "mean_compliance_rate": round(statistics.fmean(comp_rates), 4) if comp_rates else None,
        "data_clean_first_time": sum(r["data_check"] == "clean" for r in rows),
        "data_corrected": sum(r["data_check"] == "corrected" for r in rows),
        "data_unresolved": sum(r["data_check"] == "unresolved" for r in rows),
        "statuses": dict(sorted(statuses.items())),
        "median_calls_when_discovered": statistics.median(calls) if calls else None,
        "run_list": rows,
    }
    (model_dir / "runs_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
