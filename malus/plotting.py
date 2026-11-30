"""Generate standalone Matplotlib Python code for each plot.

Instead of rendering PNGs on the server or auto-executing returned code, each
plot produces a self-contained `.py` script (e.g. `plot_01.py`) that a user or
developer can inspect and run locally with `python3 plot_01.py` to generate the
PNG graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence


def format_title_with_chi2(title: str, reduced_chi2: float | None) -> str:
    """Ensure the reduced chi-square value appears in the plot title."""
    base = str(title or "").strip() or "Fit Plot"
    if reduced_chi2 is None:
        return base
    lower = base.lower()
    if "chi" in lower or "χ" in base:
        # Replace/append only if the computed numeric value isn't already present
        formatted = f"{reduced_chi2:.2f}"
        if formatted in base:
            return base
    return f"{base} (reduced chi-square = {reduced_chi2:.3f})"


def build_plot_python_code(
    *,
    png_filename: str,
    x_label: str,
    y_label: str,
    title: str,
    points: Sequence[tuple[float, float]],
    curve: Sequence[tuple[float, float]] | None = None,
    curve_label: str = "",
    sigma: float | None = None,
    reduced_chi2: float | None = None,
    dof: int | None = None,
) -> str:
    """Return standalone Python/Matplotlib source code that saves `png_filename`."""
    pts_list = [[float(x), float(y)] for x, y in points]
    curve_list = [[float(x), float(y)] for x, y in curve] if curve else []
    full_title = format_title_with_chi2(title, reduced_chi2)
    yerr = float(sigma) if (sigma is not None and sigma > 0) else None

    lines = [
        "#!/usr/bin/env python3",
        "\"\"\"Standalone Matplotlib script for a Malus's law lab plot.\"\"\"",
        "import matplotlib",
        "matplotlib.use('Agg')",
        "import matplotlib.pyplot as plt",
        "",
        f"points = {pts_list!r}",
        f"curve = {curve_list!r}",
        f"formula = {curve_label!r}",
        f"x_label = {x_label!r}",
        f"y_label = {y_label!r}",
        f"title = {full_title!r}",
        f"yerr = {yerr!r}",
        f"reduced_chi2 = {reduced_chi2!r}",
        f"dof = {dof!r}",
        f"filename = {png_filename!r}",
        "",
        "fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=130)",
        "if curve:",
        "    ax.plot(",
        "        [c[0] for c in curve],",
        "        [c[1] for c in curve],",
        "        color='#2a78d6',",
        "        linewidth=2,",
        "        label=formula or 'fit',",
        "        zorder=2,",
        "    )",
        "xs = [p[0] for p in points]",
        "ys = [p[1] for p in points]",
        "if yerr is not None:",
        "    ax.errorbar(",
        "        xs, ys, yerr=yerr, fmt='o', markersize=5, color='#111111',",
        "        ecolor='#555555', elinewidth=1.0, capsize=2.5, label='data', zorder=3,",
        "    )",
        "else:",
        "    ax.scatter(",
        "        xs, ys, s=28, color='#111111', edgecolor='white',",
        "        linewidth=0.8, label='data', zorder=3,",
        "    )",
        "ax.set_xlabel(x_label)",
        "ax.set_ylabel(y_label)",
        "ax.set_title(title, fontsize=11)",
        "ax.grid(True, color='#e4e3df', linewidth=0.8)",
        "ax.set_axisbelow(True)",
        "for side in ('top', 'right'):",
        "    ax.spines[side].set_visible(False)",
        "ax.legend(frameon=False, fontsize=9)",
        "fig.tight_layout()",
        "fig.savefig(filename)",
        "plt.close(fig)",
        "print(f'Saved {filename}')",
        "",
    ]
    return "\n".join(lines)


def write_plot_script(
    path_stem: Path,
    *,
    x_label: str,
    y_label: str,
    title: str,
    points: Sequence[tuple[float, float]],
    curve: Sequence[tuple[float, float]] | None = None,
    curve_label: str = "",
    sigma: float | None = None,
    reduced_chi2: float | None = None,
    dof: int | None = None,
) -> tuple[Path, str]:
    """Write `path_stem.py` containing standalone Matplotlib code and return (path, code)."""
    png_filename = path_stem.with_suffix(".png").name
    code = build_plot_python_code(
        png_filename=png_filename,
        x_label=x_label,
        y_label=y_label,
        title=title,
        points=points,
        curve=curve,
        curve_label=curve_label,
        sigma=sigma,
        reduced_chi2=reduced_chi2,
        dof=dof,
    )
    script_path = path_stem.with_suffix(".py")
    script_path.write_text(code, encoding="utf-8")
    return script_path, code
