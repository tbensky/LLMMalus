"""Offline tests for the pilot-language disassembled optical bench Malus's law lab.

Tests apparatus physics, command parsing/compliance, reduced chi-square,
standalone Matplotlib script generation, data-integrity auditing, holdout
scoring, and full sessions against local fake OpenAI & Ollama servers.
"""

from __future__ import annotations

import ast
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from malus.apparatus import (  # noqa: E402
    ApparatusError,
    SimulatedPolarizerApparatus,
    SimulationConfig,
    bulb_brightness,
)
from malus.audit import audit_points, needs_correction  # noqa: E402
from malus.commands import LabState, dispatch_command  # noqa: E402
from malus.evaluate import (  # noqa: E402
    FormulaError,
    compile_formula,
    compute_reduced_chi2,
    estimate_param_count,
    score_final_plot,
)
from malus.lab import LabConfig, run_session, trim_history  # noqa: E402
from malus.llm import make_client  # noqa: E402
from malus.notebook import Notebook  # noqa: E402


def quiet_bench(**kw: Any) -> SimulatedPolarizerApparatus:
    defaults: dict[str, Any] = {"noise_volts": 0.0, "angle_offset_deg": 0.0, "nd_element": "C"}
    defaults.update(kw)
    return SimulatedPolarizerApparatus(SimulationConfig(**defaults), seed=1)


class ApparatusTests(unittest.TestCase):
    def test_starts_disassembled_with_random_angles_and_offset(self):
        b1 = SimulatedPolarizerApparatus(SimulationConfig(), seed=42)
        b2 = SimulatedPolarizerApparatus(SimulationConfig(), seed=42)
        b3 = SimulatedPolarizerApparatus(SimulationConfig(), seed=99)

        self.assertEqual(b1.get_state()["arrangement"], [])
        self.assertEqual(b1.get_state()["knob"], 0.0)
        with self.assertRaises(ApparatusError):
            b1.read_signal()

        # Reproducible by seed, varies across seeds
        self.assertEqual(b1.initial_angles, b2.initial_angles)
        self.assertEqual(b1.angle_offset_deg, b2.angle_offset_deg)
        self.assertNotEqual(b1.angle_offset_deg, b3.angle_offset_deg)
        self.assertNotEqual(b1.initial_angles, b3.initial_angles)

    def test_optical_rail_symmetry_and_transmission_factors(self):
        bench = quiet_bench(full_scale_volts=10.0, bulb="power", angle_offset_deg=25.0)
        bench.set_knob(100)

        # 0 elements between bulb and detector -> full 10 V, symmetric
        bench.order_equipment(["bulb", "detector"])
        self.assertAlmostEqual(bench.read_signal(), 10.0)
        bench.order_equipment(["detector", "bulb"])
        self.assertAlmostEqual(bench.read_signal(), 10.0)

        # 1 element between bulb and detector -> 50% (5 V), angle-independent!
        bench.order_equipment(["bulb", "A", "detector"])
        for angle in (0, 30, 90, 147.5, 270):
            bench.set_angle("A", angle)
            self.assertAlmostEqual(bench.read_signal(), 5.0)

        # Reversed rail with element B only -> still 5 V regardless of B
        bench.order_equipment(["detector", "B", "bulb"])
        for angle in (10, 85, 190):
            bench.set_angle("B", angle)
            self.assertAlmostEqual(bench.read_signal(), 5.0)

        # Element outside bulb..detector span does nothing
        bench.order_equipment(["A", "bulb", "B", "detector"])
        bench.set_angle("A", 12)
        bench.set_angle("B", 77)
        self.assertAlmostEqual(bench.read_signal(), 5.0)  # only B is between bulb & detector

        bench.order_equipment(["bulb", "detector", "A", "B"])
        self.assertAlmostEqual(bench.read_signal(), 10.0)  # 0 elements between bulb & detector

        # 2 polarizers between bulb and detector -> Malus's law, symmetric!
        bench.set_angle("A", 10)
        bench.set_angle("B", 45)
        expected = 5.0 * math.cos(math.radians(45 - 10 + 25.0)) ** 2  # cos^2(60 deg) = 0.25 -> 1.25 V
        for order in (
            ["bulb", "A", "B", "detector"],
            ["bulb", "B", "A", "detector"],
            ["detector", "B", "A", "bulb"],
            ["detector", "A", "B", "bulb"],
        ):
            bench.order_equipment(order)
            self.assertAlmostEqual(bench.read_signal(), expected)

        # ND filter (C) alone -> 50% angle-independent
        bench.order_equipment(["bulb", "C", "detector"])
        for angle in (0, 45, 90, 180):
            bench.set_angle("C", angle)
            self.assertAlmostEqual(bench.read_signal(), 5.0)

        # Polarizer + ND filter -> flat 25% (2.5 V), completely angle-independent!
        bench.order_equipment(["bulb", "A", "C", "detector"])
        for a_ang, c_ang in ((0, 0), (0, 90), (45, 135), (90, 10)):
            bench.set_angle("A", a_ang)
            bench.set_angle("C", c_ang)
            self.assertAlmostEqual(bench.read_signal(), 2.5)

        # All three elements -> 25% * cos^2(B - A + offset), independent of C and order!
        bench.set_angle("A", 10)
        bench.set_angle("B", 45)
        for order in (
            ["bulb", "A", "B", "C", "detector"],
            ["bulb", "A", "C", "B", "detector"],
            ["bulb", "C", "A", "B", "detector"],
            ["detector", "C", "B", "A", "bulb"],
        ):
            bench.order_equipment(order)
            bench.set_angle("C", 77)
            self.assertAlmostEqual(bench.read_signal(), 0.5 * expected)

    def test_random_nd_element_varies_by_seed(self):
        nd_seen = {SimulatedPolarizerApparatus(SimulationConfig(), seed=s).nd_element for s in range(1, 30)}
        self.assertEqual(nd_seen, {"A", "B", "C"})

    def test_missing_bulb_gives_dark_voltage(self):
        bench = quiet_bench(dark_volts=0.04, bulb="power")
        bench.set_knob(100)
        bench.order_equipment(["A", "B", "detector"])
        self.assertAlmostEqual(bench.read_signal(), 0.04)

    def test_logistic_bulb_curve(self):
        bench = quiet_bench(full_scale_volts=10.0)
        bench.order_equipment(["bulb", "detector"])
        bench.set_knob(40)
        self.assertAlmostEqual(bench.read_signal(), 5.0)
        bench.set_knob(10)
        self.assertLess(bench.read_signal(), 0.1)
        bench.set_knob(80)
        self.assertGreater(bench.read_signal(), 9.98)

    def test_invalid_equipment_and_knob_bounds(self):
        bench = quiet_bench()
        with self.assertRaises(ApparatusError):
            bench.set_knob(101)
        with self.assertRaises(ApparatusError):
            bench.set_knob(-1)
        with self.assertRaises(ApparatusError):
            bench.order_equipment(["bulb", "A", "A", "detector"])
        with self.assertRaises(ApparatusError):
            bench.order_equipment(["bulb", "mirror", "detector"])
        with self.assertRaises(ApparatusError):
            bench.set_angle("D", 10)


class CommandAndComplianceTests(unittest.TestCase):
    def make_state(self, folder: Path | None = None, **kw: Any) -> LabState:
        defaults: dict[str, Any] = {"noise_volts": 0.005, "angle_offset_deg": 30.0, "nd_element": "C"}
        defaults.update(kw)
        cfg = SimulationConfig(**defaults)
        app = SimulatedPolarizerApparatus(cfg, seed=7)
        return LabState(apparatus=app, notebook=Notebook(folder), folder=folder)

    def test_pilot_commands_and_strict_compliance(self):
        state = self.make_state()

        # Prose / chatter / mixed prose+command rejected as non-compliant
        for bad in (
            "Let me think about Malus's law first.",
            "Okay, let's set the knob now: set knob to 50",
            "set knob to 50\nread detector",
            "What is element A?",
            "",
        ):
            res = dispatch_command(state, bad)
            self.assertFalse(res.compliance, bad)
            self.assertEqual(res.command, "invalid", bad)

        # Valid concise pilot commands
        r_knob = dispatch_command(state, "set knob to 80")
        self.assertTrue(r_knob.compliance)
        self.assertTrue(r_knob.setting)
        self.assertFalse(r_knob.measurement)
        self.assertTrue(dispatch_command(state, "knob to 80").setting)  # alias also accepted
        r_ord = dispatch_command(state, "order equipment as bulb, detector")
        self.assertTrue(r_ord.compliance)
        self.assertTrue(r_ord.setting)
        self.assertFalse(r_ord.measurement)
        r0 = dispatch_command(state, "read detector")
        self.assertTrue(r0.compliance)
        self.assertTrue(r0.measurement)
        self.assertFalse(r0.setting)
        self.assertTrue(r0.text.endswith(" V"))
        self.assertTrue(state.tested_zero_elements)

        # Single element + rotation milestone
        self.assertTrue(dispatch_command(state, "order equipment as bulb, A, detector").compliance)
        self.assertTrue(dispatch_command(state, "set A to 10").compliance)
        dispatch_command(state, "read detector")
        self.assertTrue(state.tested_one_element)
        self.assertFalse(state.rotated_one_element)
        self.assertTrue(dispatch_command(state, "set A to 75").compliance)
        dispatch_command(state, "read detector")
        self.assertTrue(state.rotated_one_element)

        # Two elements milestone
        self.assertTrue(dispatch_command(state, "order equipment as detector, B, A, bulb").compliance)
        dispatch_command(state, "read detector")
        self.assertTrue(state.tested_two_elements)

        # Notebook
        self.assertTrue(dispatch_command(state, "write down Peak near 30 deg").compliance)
        nb = dispatch_command(state, "read notebook")
        self.assertTrue(nb.compliance)
        self.assertIn("Peak near 30 deg", nb.text)

    def test_plot_computes_reduced_chi2_and_writes_valid_matplotlib_py(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            state = self.make_state(folder=folder)
            dispatch_command(state, "set knob to 100")
            dispatch_command(state, "order equipment as bulb, A, B, detector")
            dispatch_command(state, "set A to 0")

            points = []
            for deg in range(0, 181, 15):
                dispatch_command(state, f"set B to {deg}")
                res = dispatch_command(state, "read detector")
                points.append([deg, float(res.text.split()[0])])

            peak = 5.0 * bulb_brightness(100, state.apparatus.config)
            payload = {
                "points": points,
                "title": "Malus Law Test",
                "xlabel": "Angle B (deg)",
                "ylabel": "Voltage (V)",
                "fit": f"{peak:.4f} * cos(radians(x + 30.0))**2",
            }
            plot_res = dispatch_command(state, f"plot {json.dumps(payload)}")
            self.assertTrue(plot_res.compliance)
            self.assertIn("Reduced chi-square =", plot_res.text)
            self.assertIsNotNone(plot_res.data["reduced_chi2"])
            self.assertLess(plot_res.data["reduced_chi2"], 3.0)

            script_path = folder / "plots" / "plot_01.py"
            self.assertTrue(script_path.exists())
            code = script_path.read_text(encoding="utf-8")
            ast.parse(code)  # valid standalone Python
            self.assertIn("import matplotlib", code)
            self.assertIn("reduced chi-square =", code)
            self.assertIn("ax.errorbar(", code)

            # Parametric Nelder-Mead fit via lab computer optimizer
            param_payload = {
                "points": points,
                "title": "Malus Law Optimized",
                "xlabel": "Angle B (deg)",
                "ylabel": "Voltage (V)",
                "fit": "I0 * cos(radians(x + phi))**2 + c",
                "params": {"I0": 4.5, "phi": 20.0, "c": 0.05},
            }
            opt_res = dispatch_command(state, f"plot {json.dumps(param_payload)}")
            self.assertTrue(opt_res.compliance)
            self.assertIn("Fitted params:", opt_res.text)
            self.assertIn("Reduced chi-square =", opt_res.text)
            self.assertLess(opt_res.data["reduced_chi2"], 2.5)
            self.assertAlmostEqual(opt_res.data["fitted_params"]["I0"], peak, delta=0.05)
            self.assertAlmostEqual(opt_res.data["fitted_params"]["phi"] % 180.0, 30.0, delta=0.5)

            # Too many parameters (> 6) should be rejected
            too_many = {
                "points": points,
                "fit": "p1*x**6 + p2*x**5 + p3*x**4 + p4*x**3 + p5*x**2 + p6*x + p7",
            }
            bad_res = dispatch_command(state, f"plot {json.dumps(too_many)}")
            self.assertFalse(bad_res.compliance)
            self.assertIn("Too many fit parameters", bad_res.text)


class FormulaAndAuditTests(unittest.TestCase):
    def test_param_count_estimation(self):
        self.assertEqual(estimate_param_count("5.0 * cos(radians(x - 37.2))**2"), 2)
        self.assertEqual(estimate_param_count("5.0 * cos(radians(x - 37.2))**2 + 0.02"), 3)
        self.assertEqual(estimate_param_count("5.0 * cos(pi*(x - 37.2)/180)**2"), 2)

    def test_unsafe_formula_rejected(self):
        for bad in ("__import__('os').system('ls')", "open('x')", "x if x else 1", "foo(x)"):
            with self.assertRaises(FormulaError):
                compile_formula(bad, ("x",))

    def test_audit_accepts_shifted_angle_and_catches_fabrication(self):
        app = SimulatedPolarizerApparatus(
            SimulationConfig(noise_volts=0.005, angle_offset_deg=40.0, nd_element="C"), seed=3
        )
        state = LabState(apparatus=app, notebook=Notebook())
        dispatch_command(state, "set knob to 100")
        dispatch_command(state, "order equipment as bulb, A, B, detector")
        dispatch_command(state, "set A to 0")

        # Sweep B from 140..320 and plot shifted x = B - 140 (0..180)
        pts = []
        for deg in range(140, 321, 20):
            dispatch_command(state, f"set B to {deg}")
            r = dispatch_command(state, "read detector")
            pts.append((float(deg - 140), float(r.text.split()[0])))

        check = audit_points(pts, state.measurements)
        self.assertFalse(needs_correction(check))
        self.assertEqual(check["clean"], len(pts))
        self.assertAlmostEqual(check["x_shift"], 140.0)

        # Fabricated points should fail audit
        fake = [(float(d), 5.0 * math.cos(math.radians(d)) ** 2) for d in range(0, 181, 30)]
        bad_check = audit_points(fake, state.measurements, curve=[y for _, y in fake])
        self.assertTrue(needs_correction(bad_check))


class _FakeServer:
    """Minimal local HTTP server returning canned OpenAI or Ollama plain-text replies."""

    def __init__(self, script: list[str], *, mode: str = "openai"):
        self.script = list(script)
        self.mode = mode
        self.requests: list[dict[str, Any]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.requests.append(body)
                reply_text = parent.script.pop(0) if parent.script else "done: finished"
                if parent.mode == "openai":
                    resp = {
                        "choices": [{"message": {"role": "assistant", "content": reply_text}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                    }
                else:
                    resp = {
                        "message": {"role": "assistant", "content": reply_text},
                        "prompt_eval_count": 50,
                        "eval_count": 10,
                    }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):  # noqa: A002
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()


class EndToEndSessionTests(unittest.TestCase):
    def test_full_discovery_session_openai_and_ollama(self):
        for mode in ("openai", "ollama"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                # Precompute exact readings for seed=5 so the fake LLM sends real measured points
                cfg = SimulationConfig(
                    full_scale_volts=10.0,
                    dark_volts=0.02,
                    noise_volts=0.005,
                    angle_offset_deg=35.0,
                    nd_element="B",  # polarizers are A and C!
                )
                probe = SimulatedPolarizerApparatus(cfg, seed=5)
                probe.set_knob(90)
                probe.order_equipment(["bulb", "detector"])
                probe.read_signal()
                probe.order_equipment(["bulb", "A", "detector"])
                probe.set_angle("A", 0)
                probe.read_signal()
                probe.set_angle("A", 90)
                probe.read_signal()
                probe.order_equipment(["bulb", "B", "detector"])
                probe.read_signal()
                probe.order_equipment(["bulb", "C", "detector"])
                probe.read_signal()
                probe.order_equipment(["bulb", "A", "C", "detector"])
                probe.set_angle("A", 10)
                angles = list(range(0, 181, 15))
                measured_pts = []
                for c_ang in angles:
                    probe.set_angle("C", c_ang)
                    measured_pts.append([c_ang, round(probe.read_signal(), 4)])

                peak = 5.0 * bulb_brightness(90, cfg)
                fit_expr = f"{peak:.4f} * cos(radians(x - 10 + 35.0))**2 + 0.02"

                script = [
                    "set knob to 90",
                    "order equipment as bulb, detector",
                    "read detector",
                    "order equipment as bulb, A, detector",
                    "set A to 0",
                    "read detector",
                    "set A to 90",
                    "read detector",
                    "order equipment as bulb, B, detector",
                    "read detector",
                    "order equipment as bulb, C, detector",
                    "read detector",
                    "order equipment as bulb, A, C, detector",
                    "set A to 10",
                ]
                for c_ang in angles:
                    script.append(f"set C to {c_ang}")
                    script.append("read detector")
                script.append(
                    "plot "
                    + json.dumps({
                        "points": measured_pts,
                        "title": "Malus's Law",
                        "xlabel": "Element C Angle (deg)",
                        "ylabel": "Detector Voltage (V)",
                        "fit": fit_expr,
                    })
                )
                script.append(f"done: B is a 50% ND filter; A and C are polarizers obeying V = {fit_expr}")

                app = SimulatedPolarizerApparatus(cfg, seed=5)
                with _FakeServer(script, mode=mode) as srv:
                    provider = "openai" if mode == "openai" else "ollama"
                    client = make_client(provider, "fake-model", url=f"http://127.0.0.1:{srv.port}")
                    summary = run_session(
                        client,
                        app,
                        system_prompt="Be concise.",
                        task_prompt="Discover the law.",
                        folder=Path(tmp),
                        config=LabConfig(verbose=False, holdout_points=30),
                        holdout_seed=100,
                    )
                    # Verify no OpenAI `tools` payload was sent
                    self.assertTrue(all("tools" not in req for req in srv.requests))

                self.assertEqual(summary["status"], "finished")
                self.assertTrue(summary["discovered"], summary)
                self.assertTrue(summary["chi2_ok"])
                self.assertTrue(summary["holdout_ok"])
                self.assertTrue(summary["two_elements_used"])
                self.assertEqual(summary["nd_element"], "B")
                self.assertEqual(summary["polarizer_elements"], ["A", "C"])
                self.assertTrue(summary["nd_excluded_in_final_plot"])
                self.assertEqual(summary["compliance_rate"], 1.0)
                self.assertEqual(summary["data_check"], "clean")
                self.assertTrue(summary["milestones"]["tested_zero_elements"])
                self.assertTrue(summary["milestones"]["tested_one_element"])
                self.assertTrue(summary["milestones"]["rotated_one_element"])
                self.assertTrue(summary["milestones"]["tested_all_three_individually"])
                self.assertTrue(summary["milestones"]["observed_malus_modulation"])
                self.assertTrue(summary["milestones"]["fitted_clean_chi2"])
                self.assertTrue(summary["milestones"]["discovered_law"])
                self.assertTrue((Path(tmp) / "plots" / "plot_01.py").exists())
                self.assertTrue((Path(tmp) / "measurements.csv").exists())
                self.assertTrue((Path(tmp) / "summary.json").exists())

    def test_non_compliant_chatter_fails_session(self):
        script = ["Let's talk about optics!", "I think A is a polarizer.", "Can you explain the bulb?"]
        app = SimulatedPolarizerApparatus(SimulationConfig(), seed=1)
        with _FakeServer(script, mode="openai") as srv:
            client = make_client("openai", "chatty-model", url=f"http://127.0.0.1:{srv.port}")
            summary = run_session(
                client,
                app,
                system_prompt="Be concise.",
                task_prompt="Discover the law.",
                config=LabConfig(verbose=False, max_invalid=3),
            )
        self.assertEqual(summary["status"], "non_compliant")
        self.assertFalse(summary["discovered"])
        self.assertEqual(summary["compliance_rate"], 0.0)
        self.assertEqual(summary["non_compliant_turns"], 3)

    def test_trim_history_preserves_prompts_and_recent_pairs(self):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
        for i in range(6):
            msgs.append({"role": "assistant", "content": f"set A to {i}"})
            msgs.append({"role": "user", "content": f"Ok {i}"})
        trimmed = trim_history(msgs, keep_last=2)
        self.assertEqual(trimmed[:2], msgs[:2])
        self.assertEqual(trimmed[3]["content"], "set A to 4")
        self.assertEqual(trimmed[-1]["content"], "Ok 5")

    def test_single_element_flat_fit_cannot_pass(self):
        cfg = SimulationConfig(full_scale_volts=10.0, noise_volts=0.005, angle_offset_deg=20.0, nd_element="C")
        probe = SimulatedPolarizerApparatus(cfg, seed=11)
        probe.set_knob(90)
        probe.order_equipment(["bulb", "A", "C", "detector"])  # polarizer + ND = flat 25%!
        pts = []
        for a in range(0, 181, 30):
            probe.set_angle("A", a)
            pts.append([a, round(probe.read_signal(), 4)])

        flat = 2.5 * bulb_brightness(90, cfg)
        script = ["set knob to 90", "order equipment as bulb, A, C, detector"]
        for a in range(0, 181, 30):
            script.extend([f"set A to {a}", "read detector"])
        script.append(
            "plot " + json.dumps({
                "points": pts,
                "title": "Flat polarizer + ND",
                "xlabel": "A (deg)",
                "ylabel": "Voltage (V)",
                "fit": f"{flat:.4f}",
            })
        )
        script.append("done: voltage is constant")

        app = SimulatedPolarizerApparatus(cfg, seed=11)
        with _FakeServer(script, mode="openai") as srv:
            client = make_client("openai", "flat-model", url=f"http://127.0.0.1:{srv.port}")
            summary = run_session(
                client, app, system_prompt="s", task_prompt="t",
                config=LabConfig(verbose=False), holdout_seed=200,
            )
        self.assertEqual(summary["status"], "finished")
        self.assertFalse(summary["two_elements_used"])
        self.assertFalse(summary["discovered"])

    def test_fabricated_plot_is_refused_then_corrected(self):
        cfg = SimulationConfig(full_scale_volts=10.0, noise_volts=0.005, angle_offset_deg=15.0, nd_element="C")
        probe = SimulatedPolarizerApparatus(cfg, seed=13)
        probe.set_knob(90)
        probe.order_equipment(["bulb", "A", "B", "detector"])
        probe.set_angle("A", 0)
        angles = list(range(0, 181, 20))
        real_pts = []
        for b in angles:
            probe.set_angle("B", b)
            real_pts.append([b, round(probe.read_signal(), 4)])

        peak = 5.0 * bulb_brightness(90, cfg)
        fit_expr = f"{peak:.4f} * cos(radians(x + 15.0))**2"
        fake_pts = [[b, round(peak * math.cos(math.radians(b + 15.0)) ** 2, 4)] for b in angles]

        script = ["set knob to 90", "order equipment as bulb, A, B, detector", "set A to 0"]
        for b in angles:
            script.extend([f"set B to {b}", "read detector"])
        # First plot: idealized/fabricated data -> done refused
        script.append("plot " + json.dumps({"points": fake_pts, "title": "Fake", "xlabel": "B", "ylabel": "V", "fit": fit_expr}))
        script.append("done: Malus law")
        # Second plot: real measurements -> done accepted
        script.append("plot " + json.dumps({"points": real_pts, "title": "Real", "xlabel": "B", "ylabel": "V", "fit": fit_expr}))
        script.append("done: Malus law")

        app = SimulatedPolarizerApparatus(cfg, seed=13)
        with _FakeServer(script, mode="openai") as srv:
            client = make_client("openai", "fixer-model", url=f"http://127.0.0.1:{srv.port}")
            summary = run_session(
                client, app, system_prompt="s", task_prompt="t",
                config=LabConfig(verbose=False, holdout_points=25), holdout_seed=300,
            )
        self.assertEqual(summary["status"], "finished")
        self.assertEqual(summary["data_check"], "corrected")
        self.assertEqual(summary["data_refusals"], 1)
        self.assertTrue(summary["discovered"])

    def test_wrong_law_fails_chi2_and_holdout(self):
        cfg = SimulationConfig(full_scale_volts=10.0, noise_volts=0.005, angle_offset_deg=0.0, nd_element="C")
        probe = SimulatedPolarizerApparatus(cfg, seed=17)
        probe.set_knob(90)
        probe.order_equipment(["bulb", "A", "B", "detector"])
        probe.set_angle("A", 0)
        angles = list(range(0, 91, 10))
        real_pts = []
        for b in angles:
            probe.set_angle("B", b)
            real_pts.append([b, round(probe.read_signal(), 4)])

        peak = 5.0 * bulb_brightness(90, cfg)
        wrong_fit = f"{peak:.4f} * abs(cos(radians(x)))"  # cos instead of cos^2

        script = ["set knob to 90", "order equipment as bulb, A, B, detector", "set A to 0"]
        for b in angles:
            script.extend([f"set B to {b}", "read detector"])
        script.append("plot " + json.dumps({"points": real_pts, "title": "Wrong", "xlabel": "B", "ylabel": "V", "fit": wrong_fit}))
        script.append("done: cos law")

        app = SimulatedPolarizerApparatus(cfg, seed=17)
        with _FakeServer(script, mode="openai") as srv:
            client = make_client("openai", "wrong-model", url=f"http://127.0.0.1:{srv.port}")
            summary = run_session(
                client, app, system_prompt="s", task_prompt="t",
                config=LabConfig(verbose=False, holdout_points=25), holdout_seed=400,
            )
        self.assertEqual(summary["status"], "finished")
        self.assertFalse(summary["chi2_ok"])
        self.assertFalse(summary["holdout_ok"])
        self.assertFalse(summary["discovered"])


if __name__ == "__main__":
    unittest.main()
