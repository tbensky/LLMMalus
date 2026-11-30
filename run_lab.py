#!/usr/bin/env python3
"""Run an LLM on the disassembled optical-bench Malus's law experiment.

The model talks to an unknowing lab helper in concise pilot's language to
assemble {bulb, detector, A, B}, explore the bench, measure voltage, plot
curve fits (saving standalone Matplotlib `.py` scripts with reduced chi-square),
and finish with its discovered physical law.

Examples:
    export LLM_API_KEY=...
    python3 run_lab.py --provider nrp --model deepseek-v4-flash

    # Local Ollama model, 5 runs with randomized bench calibration
    python3 run_lab.py --provider ollama --model qwen3:8b --runs 5 --randomize-calibration
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from malus.apparatus import HardwareApparatus, SimulatedPolarizerApparatus, SimulationConfig  # noqa: E402
from malus.lab import (  # noqa: E402
    DEFAULT_DATA_CHECK_MESSAGE,
    DEFAULT_LAB_PERIOD_WARNING,
    LabConfig,
    next_run_dir,
    run_session,
    safe_model_name,
    write_runs_summary,
)
from malus.llm import make_client  # noqa: E402

MAX_CONSECUTIVE_ERRORS = 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    llm = p.add_argument_group("model")
    llm.add_argument(
        "--provider",
        default=os.environ.get("LLM_PROVIDER", "nrp"),
        choices=("nrp", "openai", "deepseek", "ollama"),
        help="nrp/openai/deepseek: OpenAI-compatible host; ollama: local /api/chat",
    )
    llm.add_argument("--llm-url", default=os.environ.get("LLM_URL"), help="Endpoint URL")
    llm.add_argument("--model", default=os.environ.get("LLM_MODEL", "deepseek-v4-flash"))
    llm.add_argument(
        "--llm-api-key",
        default=os.environ.get("LLM_API_KEY", ""),
        help="API key for a hosted model (default: $LLM_API_KEY)",
    )
    llm.add_argument("--temperature", type=float, default=None)
    llm.add_argument("--num-ctx", type=int, default=16384, help="Ollama context window")
    llm.add_argument("--think", choices=("on", "off"), default=None, help="Ollama thinking mode")
    llm.add_argument("--timeout", type=float, default=300.0, help="Seconds per model call")
    llm.add_argument("--retries", type=int, default=8, help="Attempts per model call")

    lab = p.add_argument_group("session")
    lab.add_argument("--runs", type=int, default=1, help="Independent runs to execute")
    lab.add_argument("--max-calls", type=int, default=400, help="Max model calls per run")
    lab.add_argument(
        "--warn-calls-left",
        type=int,
        default=40,
        help="Warn the model when this many turns remain (0 = never)",
    )
    lab.add_argument(
        "--max-invalid",
        type=int,
        default=10,
        help="Consecutive non-compliant turns before stopping the run",
    )
    lab.add_argument("--keep-last", type=int, default=0, help="Keep only last N turns (0 = all)")
    lab.add_argument("--threshold", type=float, default=0.05, help="Max holdout NRMSE to pass")
    lab.add_argument("--chi2-min", type=float, default=0.2, help="Min reduced chi-square to pass")
    lab.add_argument("--chi2-max", type=float, default=2.5, help="Max reduced chi-square to pass")
    lab.add_argument("--holdout-points", type=int, default=40, help="Fresh holdout readings")
    lab.add_argument("--system-prompt-file", default=str(HERE / "prompts" / "system.txt"))
    lab.add_argument("--task-prompt-file", default=str(HERE / "prompts" / "task.txt"))
    lab.add_argument("--lab-period-file", default=str(HERE / "prompts" / "lab_period.txt"))
    lab.add_argument("--data-check-file", default=str(HERE / "prompts" / "data_check.txt"))
    lab.add_argument("--no-data-check", action="store_true", help="Never refuse done over plot audit")
    lab.add_argument("--out-dir", default=str(HERE / "Runs"))
    lab.add_argument("--quiet", action="store_true")

    bench = p.add_argument_group("apparatus (simulation)")
    bench.add_argument("--apparatus", choices=("sim", "hardware"), default="sim")
    bench.add_argument("--seed", type=int, default=1, help="Base RNG seed")
    bench.add_argument(
        "--full-scale",
        type=float,
        default=10.0,
        help="Volts at full bulb brightness with NO optical elements between bulb and detector",
    )
    bench.add_argument("--dark", type=float, default=0.0, help="Detector dark offset, volts")
    bench.add_argument("--noise", type=float, default=0.005, help="Detector noise std dev, volts")
    bench.add_argument("--extinction", type=float, default=0.0, help="Crossed-polarizer leak")
    bench.add_argument(
        "--nd-element",
        choices=("A", "B", "C"),
        default=None,
        help="Which optical element is the 50%% ND filter (default: random A/B/C per run)",
    )
    bench.add_argument(
        "--nd-transmission",
        type=float,
        default=0.5,
        help="Transmission fraction of the ND filter (default: 0.5)",
    )
    bench.add_argument(
        "--angle-offset",
        type=float,
        default=None,
        help="Hidden angle offset between the two polarizers' zero marks (default: random 0..180)",
    )
    bench.add_argument("--bulb", choices=("logistic", "power"), default="logistic")
    bench.add_argument("--bulb-midpoint", type=float, default=40.0)
    bench.add_argument("--bulb-steepness", type=float, default=0.17)
    bench.add_argument("--bulb-exponent", type=float, default=1.0)
    bench.add_argument("--saturation", type=float, default=None, help="Detector saturation volts")
    bench.add_argument(
        "--randomize-calibration",
        action="store_true",
        help="Randomize full_scale (4-14 V), dark offset (0-0.05 V), and noise per run",
    )
    return p


def make_apparatus(args: argparse.Namespace, seed: int):
    if args.apparatus == "hardware":
        return HardwareApparatus(), {"apparatus": "hardware"}
    fixed = {
        "extinction": args.extinction,
        "nd_element": args.nd_element,
        "nd_transmission": args.nd_transmission,
        "angle_offset_deg": args.angle_offset,
        "bulb": args.bulb,
        "bulb_midpoint": args.bulb_midpoint,
        "bulb_steepness": args.bulb_steepness,
        "bulb_exponent": args.bulb_exponent,
        "saturation_volts": args.saturation,
    }
    if args.randomize_calibration:
        config = SimulationConfig.randomized(random.Random(seed), **fixed)
    else:
        config = SimulationConfig(
            full_scale_volts=args.full_scale,
            dark_volts=args.dark,
            noise_volts=args.noise,
            **fixed,
        )
    app = SimulatedPolarizerApparatus(config, seed=seed)
    return app, {
        "apparatus": "simulated",
        "simulation": {
            **asdict(config),
            "actual_nd_element": app.nd_element,
            "actual_polarizers": list(app.polarizer_elements()),
            "actual_angle_offset_deg": app.angle_offset_deg,
            "actual_initial_angles": app.initial_angles,
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.runs < 1:
        print("--runs must be 1 or more", file=sys.stderr)
        return 2

    system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8").strip()
    task_prompt = Path(args.task_prompt_file).read_text(encoding="utf-8").strip()
    data_check_path = Path(args.data_check_file)
    data_check_message = (
        data_check_path.read_text(encoding="utf-8").strip()
        if data_check_path.exists()
        else DEFAULT_DATA_CHECK_MESSAGE
    )
    lab_period_path = Path(args.lab_period_file)
    lab_period_warning = (
        lab_period_path.read_text(encoding="utf-8").strip()
        if lab_period_path.exists()
        else DEFAULT_LAB_PERIOD_WARNING
    )

    think = None if args.think is None else args.think == "on"
    client = make_client(
        args.provider,
        args.model,
        url=args.llm_url,
        api_key=args.llm_api_key or None,
        temperature=args.temperature,
        num_ctx=args.num_ctx,
        think=think,
        timeout=args.timeout,
        attempts=args.retries,
    )
    config = LabConfig(
        max_calls=args.max_calls,
        keep_last=args.keep_last,
        warn_calls_left=args.warn_calls_left,
        lab_period_warning=lab_period_warning,
        max_invalid=args.max_invalid,
        holdout_points=args.holdout_points,
        threshold=args.threshold,
        chi2_min=args.chi2_min,
        chi2_max=args.chi2_max,
        verbose=not args.quiet,
        data_check=not args.no_data_check,
        data_check_message=data_check_message,
    )
    model_dir = Path(args.out_dir).resolve() / safe_model_name(args.model)
    consecutive_errors = 0

    for index in range(args.runs):
        number, run_dir = next_run_dir(model_dir)
        seed = args.seed + number - 1
        print(f"\n[run {index + 1}/{args.runs}] {run_dir} seed={seed}")
        try:
            apparatus, bench_info = make_apparatus(args, seed)
        except NotImplementedError as exc:
            print(f"[error] {exc}")
            run_dir.rmdir()
            return 2

        extra = {
            "model": args.model,
            "provider": args.provider,
            "run": f"{number:03d}",
            "code_version": os.environ.get("MALUS_VERSION"),
            "seed": seed,
            **bench_info,
            "settings": {
                "max_calls": args.max_calls,
                "keep_last": args.keep_last,
                "warn_calls_left": args.warn_calls_left,
                "max_invalid": args.max_invalid,
                "threshold": args.threshold,
                "chi2_range": [args.chi2_min, args.chi2_max],
                "temperature": args.temperature,
                "data_check": not args.no_data_check,
            },
            "prompts": {
                "system": system_prompt,
                "task": task_prompt,
                "data_check": None if args.no_data_check else data_check_message,
                "lab_period": lab_period_warning if args.warn_calls_left > 0 else None,
            },
        }
        try:
            summary = run_session(
                client,
                apparatus,
                system_prompt=system_prompt,
                task_prompt=task_prompt,
                folder=run_dir,
                config=config,
                holdout_seed=seed + 1_000_000,
                extra=extra,
            )
        except KeyboardInterrupt:
            (run_dir / "summary.json").write_text(
                json.dumps({"status": "interrupted", **extra}, indent=2) + "\n",
                encoding="utf-8",
            )
            write_runs_summary(model_dir, args.model)
            print(f"\n[interrupted] summary so far: {model_dir / 'runs_summary.json'}")
            return 130
        finally:
            apparatus.close()

        totals = write_runs_summary(model_dir, args.model)
        print(
            f"[run {number:03d}] {summary['status']}, "
            f"{'found the law' if summary['discovered'] else 'law not found'} | "
            f"{args.model}: {totals['discovered']} of {totals['judged']} runs found it"
        )
        if summary["status"] == "error":
            consecutive_errors += 1
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print("[stopped] three runs in a row ended in an error; check the model endpoint")
                return 1
        else:
            consecutive_errors = 0

    print(f"[runs summary] {model_dir / 'runs_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
