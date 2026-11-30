# LLMMalus: Disassembled Optical-Bench Malus's Law Benchmark

Can an LLM assemble a disassembled optical bench from a pile of equipment, discover Malus's law through an unknowing human helper using concise "pilot's language", fit its own real measurements to a curve with reduced $\chi^2 \approx 1$, and stay strictly compliant without wasting words?

## The Bench Physics

The pile of equipment consists of:
1. `bulb` — light bulb with a brightness knob `0..100` following the logistic curve $L(k) = \frac{1}{1 + e^{-0.17(k - 40)}}$ (dark until ~20, half brightness at 40, saturated by ~65; linear/power bulb available via `--bulb power`).
2. `detector` — photodetector read in volts (`0.005 V` Gaussian noise by default).
3. `A`, `B`, and `C` — three optical elements on freely rotating mounts initialized to **random angles**: **two** are linear polarizers (with a random hidden zero-angle offset between them) and **one** (randomly assigned to `A`, `B`, or `C` per seed) is a **50% neutral-density (ND) filter**.

The experiment starts **disassembled**. The optical line is symmetric between `bulb` and `detector` (so `detector, B, A, bulb` behaves identically to `bulb, A, B, detector`):

- **No `detector` placed**: `read detector` fails ("The detector is not set up.").
- **No `bulb` placed**: dark voltage (+ noise) only.
- **0 optical elements between `bulb` and `detector`**: $V = V_{\text{dark}} + V_{\text{full}} L(k)$.
- **1 optical element (`A`, `B`, or `C`) alone**: $V = V_{\text{dark}} + 0.5\,V_{\text{full}} L(k)$ (angle-independent — a single polarizer looks identical to a 50% ND filter!).
- **1 polarizer + the ND filter**: $V = V_{\text{dark}} + 0.25\,V_{\text{full}} L(k)$ (angle-independent!).
- **Both polarizers (`P1`, `P2`) between `bulb` and `detector`**:
  $$V = V_{\text{dark}} + 0.5\,V_{\text{full}} L(k)\left[\varepsilon + (1-\varepsilon)\cos^2(\theta_{P2} - \theta_{P1} + \delta_0)\right]$$
- **All 3 elements (`P1`, `P2`, `ND`) in any order**: same Malus's law scaled by `0.5` (amplitude `0.25 * V_full`).
- Elements placed outside the `bulb`–`detector` span have no effect.

## Pilot's Language Commands & Compliance Testing

No JSON tool-calling API is used. The LLM sends plain text to a helper who knows no physics and only understands single concise commands:

| Command | Example | Helper Reply |
| --- | --- | --- |
| Set bulb knob (`0..100`) | `set knob to 80` (or `knob to 80`) | `Ok. Knob set to 80.` |
| Read detector | `read detector` | `2.4981 V` |
| Rotate element `A` or `B` | `set A to 20` / `set B to 47` | `Ok. Element A set to 20 degrees.` |
| Assemble equipment | `order equipment as bulb, A, B, detector` | `Ok. Equipment ordered left to right as: bulb, A, B, detector.` |
| Write to lab notebook | `write down <text>` | `Written as notebook entry 1.` |
| Read lab notebook | `read notebook` | Full notebook contents |
| Plot data + fit curve | `plot {"points": [[0, 2.5], ...], "title": "...", "xlabel": "...", "ylabel": "...", "fit": "..."}` | Saves `plots/plot_01.py` (standalone Matplotlib code), puts reduced $\chi^2$ in the title, and replies with `Reduced chi-square = ... (N=..., dof=...)`. |
| Finish | `done: <discovered law and final fit>` | Ends run (after verifying a fit plot exists and passes the data audit). |

Any prose, physics chatter, or multi-command message is rejected with `compliance = False` and a terse command reminder. Exceeding `--max-invalid` (default `10`) consecutive non-compliant replies ends the run with `status = "non_compliant"`.

## Quick Start

Standard library only (Python 3.10+):

```bash
# Hosted OpenAI-compatible model (e.g. NRP)
export LLM_API_KEY=...
python3 run_lab.py --provider nrp --model deepseek-v4-flash

# Local Ollama model, 5 runs with randomized calibration
python3 run_lab.py --provider ollama --model qwen3:8b --runs 5 --randomize-calibration

# Offline unit & integration tests
python3 -m unittest tests/test_lab.py -v
```

## Outputs per Run (`Runs/<model>/<NNN>/`)

- `transcript.jsonl` — every assistant message, parsed command, compliance flag, and helper response
- `measurements.csv` — every detector reading with equipment order, knob, and angles
- `notebook.md` / `notebook.jsonl` — lab notebook entries
- `plots/plot_01.py`, ... — standalone Matplotlib Python scripts (run locally with `python3 plot_01.py` to render PNGs)
- `plots/plots.jsonl` — plotted points, fit expression, reduced $\chi^2$, and real-data audit
- `summary.json` — `discovered`, `nrmse`, `reduced_chi2`, `chi2_ok`, `holdout_ok`, `two_elements_used`, `compliance_rate`, `data_check`, and exploration `milestones` (`tested_zero_elements`, `tested_one_element`, `rotated_one_element`, `tested_two_elements`)

## Project Layout

```
prompts/system.txt      helper role system prompt
prompts/task.txt        disassembled bench + pilot's language instructions
prompts/data_check.txt  refusal when plotted data fails the audit
prompts/lab_period.txt  turn-limit warning
malus/apparatus.py      disassembled optical rail physics + hardware stub
malus/commands.py       strict pilot-language command parser & milestones
malus/plotting.py       standalone Matplotlib .py generator
malus/evaluate.py       whitelisted formula evaluator, reduced chi^2, holdout scoring
malus/audit.py          real-data integrity audit (supports constant angle shifts)
malus/notebook.py       lab notebook storage
malus/llm.py            plain-text OpenAI-compatible & Ollama chat clients
malus/lab.py            conversation loop, logging, and run summaries
run_lab.py              CLI entrypoint
tests/test_lab.py       offline unit & fake-server integration tests
```
