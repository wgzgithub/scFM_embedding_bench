"""Method-count-agnostic academic tables and figures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


PNG_DPI = 600
FONT_FAMILY = "Arial"
BLUE = "#356F9E"
RED = "#B85C4A"
TEXT = "#26333D"
GRID = "#E5E9EC"


class FigureRenderError(RuntimeError):
    """Raised when a dynamic academic figure cannot be rendered."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_arial() -> None:
    try:
        regular = font_manager.findfont(
            font_manager.FontProperties(family=FONT_FAMILY, weight="normal"),
            fallback_to_default=False,
        )
        bold = font_manager.findfont(
            font_manager.FontProperties(family=FONT_FAMILY, weight="bold"),
            fallback_to_default=False,
        )
    except ValueError as error:
        raise FigureRenderError("ARIAL_FONT_UNAVAILABLE") from error
    if not Path(regular).is_file() or not Path(bold).is_file():
        raise FigureRenderError("ARIAL_FONT_UNAVAILABLE")
    font_manager.fontManager.addfont(regular)
    font_manager.fontManager.addfont(bold)
    mpl.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.weight": "bold",
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def _bold_text(fig: mpl.figure.Figure) -> None:
    for text in fig.findobj(match=Text):
        text.set_fontfamily(FONT_FAMILY)
        text.set_fontweight("bold")


def _panel_wrapper(
    fig: mpl.figure.Figure,
    parent: Any,
    label: str,
    title: str,
    *,
    header_fraction: float = 0.13,
) -> Any:
    wrapper = parent.subgridspec(
        2, 1, height_ratios=[header_fraction, 1 - header_fraction], hspace=0.0
    )
    header = fig.add_subplot(wrapper[0])
    header.axis("off")
    header.text(0.0, 0.50, label, ha="left", va="center", fontsize=11)
    header.text(0.065, 0.50, title, ha="left", va="center", fontsize=9.2)
    return wrapper[1]


def _export(fig: mpl.figure.Figure, stem: Path) -> None:
    fig.canvas.draw()
    _bold_text(fig)
    fig.canvas.draw()
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png, dpi=PNG_DPI, facecolor="white")
    with Image.open(png) as image:
        image.convert("RGB").save(png, dpi=(PNG_DPI, PNG_DPI))
    fig.savefig(pdf, dpi=PNG_DPI, facecolor="white")


def _matrix(
    frame: pd.DataFrame,
    value: str,
    method_order: tuple[str, ...],
    scenario_order: tuple[str, ...],
) -> np.ndarray:
    matrix = (
        frame.pivot(index="method_id", columns="scenario_id", values=value)
        .reindex(index=method_order, columns=scenario_order)
        .to_numpy(float)
    )
    return matrix


def _heatmap(
    ax: mpl.axes.Axes,
    matrix: np.ndarray,
    method_labels: list[str],
    scenarios: tuple[str, ...],
    *,
    title: str,
    center: float | None,
    scale: float,
    show_y: bool,
    positive: np.ndarray | None = None,
) -> None:
    display = matrix * scale
    finite = display[np.isfinite(display)]
    limit = max(float(np.max(np.abs(finite))) if len(finite) else 1.0, 1e-12)
    if center is None:
        vmin = float(np.min(finite)) if len(finite) else 0.0
        vmax = float(np.max(finite)) if len(finite) else 1.0
        if np.isclose(vmin, vmax):
            vmax = vmin + 1.0
        image = ax.imshow(display, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
    else:
        image = ax.imshow(
            display,
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-limit, vcenter=center, vmax=limit),
            aspect="auto",
        )
    ax.set_title(title, fontsize=7.4, pad=5)
    ax.set_xticks(np.arange(len(scenarios)), scenarios, fontsize=6.6)
    if show_y:
        ax.set_yticks(np.arange(len(method_labels)), method_labels, fontsize=6.4)
    else:
        ax.set_yticks([])
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(len(scenarios) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(method_labels) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    threshold = limit * 0.55
    for row in range(display.shape[0]):
        for column in range(display.shape[1]):
            value = display[row, column]
            if np.isfinite(value):
                ax.text(
                    column,
                    row,
                    f"{value:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=5.8,
                    color="white" if abs(value) > threshold else TEXT,
                )
            if positive is not None and bool(positive[row, column]):
                ax.add_patch(
                    Rectangle(
                        (column - 0.47, row - 0.47),
                        0.94,
                        0.94,
                        fill=False,
                        edgecolor=TEXT,
                        linewidth=1.05,
                    )
                )
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.ax.tick_params(labelsize=5.5, length=2)


def _draw_panel_a(
    fig: mpl.figure.Figure,
    parent: Any,
    pair_summary: pd.DataFrame,
    method_order: tuple[str, ...],
    scenario_order: tuple[str, ...],
    labels: list[str],
) -> None:
    plot = _panel_wrapper(
        fig, parent, "A", "Material remapping headroom across deployment pairs"
    )
    ax = fig.add_subplot(plot)
    positive = _matrix(
        pair_summary.assign(
            _positive=pair_summary["gate_status"].eq("MATERIAL_HEADROOM_POSITIVE")
        ),
        "_positive",
        method_order,
        scenario_order,
    ).astype(bool)
    _heatmap(
        ax,
        _matrix(pair_summary, "material_gap", method_order, scenario_order),
        labels,
        scenario_order,
        title="Material gap, L0 - Q (x 10^-3); outlined if above the frozen gate",
        center=0.0,
        scale=1000.0,
        show_y=True,
        positive=positive,
    )


def _draw_panel_b(
    fig: mpl.figure.Figure,
    parent: Any,
    pair_summary: pd.DataFrame,
    method_order: tuple[str, ...],
    scenario_order: tuple[str, ...],
    labels: list[str],
) -> None:
    plot = _panel_wrapper(
        fig, parent, "B", "Reliability decomposition on untouched target evaluation"
    )
    grid = plot.subgridspec(1, 2, wspace=0.24)
    for index, (endpoint, title) in enumerate(
        [("Q", "Q · target mapping loss (x 10^-3)"), ("M", "M · mapping drift (x 10^-3)")]
    ):
        _heatmap(
            fig.add_subplot(grid[0, index]),
            _matrix(pair_summary, endpoint, method_order, scenario_order),
            labels,
            scenario_order,
            title=title,
            center=None,
            scale=1000.0,
            show_y=index == 0,
        )


def _draw_panel_c(
    fig: mpl.figure.Figure,
    parent: Any,
    recovery: pd.DataFrame,
    pair_summary: pd.DataFrame,
    method_labels: dict[str, str],
) -> None:
    title = "Finite-donor recovery boundaries for eligible pairs"
    if "target_fraction" in recovery:
        targets = recovery["target_fraction"].unique()
        target = min(targets, key=lambda x: (abs(x - 0.5), x))
        title = f"Donors needed to recover {target:.0%} of each mapping's gain over raw confidence"
        recovery = recovery.loc[
            recovery.target_fraction.eq(target) & recovery.status.isin(["REACHED", "NOT_REACHED"])
        ].rename(columns={
            "mapping": "estimator_id",
            "minimum_donors": "minimum_sustained_boundary_budget",
            "largest_tested_count": "budget",
        })
    plot = _panel_wrapper(fig, parent, "C", title)
    ax = fig.add_subplot(plot)
    if recovery.empty:
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No mapping qualified for finite-donor recovery.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.5,
            color=TEXT,
        )
        return
    required = {
        "scenario_id",
        "method_id",
        "estimator_id",
        "minimum_sustained_boundary_budget",
        "status",
        "budget",
    }
    if required.difference(recovery.columns):
        raise FigureRenderError(
            f"recovery summary missing columns: {sorted(required.difference(recovery.columns))}"
        )
    boundary = recovery[
        [
            "scenario_id",
            "method_id",
            "estimator_id",
            "minimum_sustained_boundary_budget",
            "status",
        ]
    ].drop_duplicates()
    pair_order = (
        pair_summary.loc[
            pd.MultiIndex.from_frame(pair_summary[["scenario_id", "method_id"]]).isin(
                pd.MultiIndex.from_frame(boundary[["scenario_id", "method_id"]])
            ),
            ["scenario_id", "method_id"],
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    pair_order["label"] = [
        f"{row.scenario_id} · {method_labels.get(row.method_id, row.method_id)}"
        for row in pair_order.itertuples(index=False)
    ]
    pair_order["position"] = np.arange(len(pair_order))
    boundary = boundary.merge(
        pair_order, on=["scenario_id", "method_id"], how="inner", validate="many_to_one"
    )
    budgets = sorted(int(value) for value in recovery["budget"].dropna().unique())
    budgets = sorted(set(budgets).union(
        int(x) for x in boundary["minimum_sustained_boundary_budget"].dropna()
    ))
    maximum = max(budgets) if budgets else 1
    estimators = list(dict.fromkeys(boundary["estimator_id"].astype(str)))
    colors = [BLUE, RED, "#66727A", "#7A5C8E"]
    offsets = np.linspace(-0.16, 0.16, max(len(estimators), 1))
    for estimator, color, offset in zip(estimators, colors, offsets, strict=False):
        frame = boundary.loc[boundary["estimator_id"].eq(estimator)]
        for row in frame.itertuples(index=False):
            value = row.minimum_sustained_boundary_budget
            status = str(row.status).upper()
            reached = pd.notna(value) and (
                "REACHED" in status
                or status.startswith(("PASS", "STABLE"))
            )
            if reached:
                ax.scatter(
                    float(value),
                    row.position + offset,
                    s=22,
                    color=color,
                    edgecolor="white",
                    linewidth=0.35,
                    zorder=3,
                )
            else:
                ax.text(
                    maximum * 1.04,
                    row.position + offset,
                    "NR",
                    ha="left",
                    va="center",
                    fontsize=5.8,
                    color=color,
                )
    ax.set_yticks(pair_order["position"], pair_order["label"], fontsize=6.2)
    ax.set_xticks(budgets)
    ax.set_xlabel("First sustained donor budget", fontsize=7.0)
    ax.set_xlim(min(budgets) * 0.8 if budgets else 0, maximum * 1.18)
    ax.set_ylim(len(pair_order) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.tick_params(axis="x", labelsize=6.2)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=color,
            label=estimator,
            markersize=4.5,
        )
        for estimator, color in zip(estimators, colors, strict=False)
    ]
    if handles:
        ax.legend(
            handles=handles,
            frameon=False,
            fontsize=6.0,
            loc="upper right",
            ncol=min(len(handles), 2),
        )


def _render_one(
    output: Path,
    stem: str,
    size: tuple[float, float],
    draw: Callable[[mpl.figure.Figure, Any], None],
) -> None:
    fig = plt.figure(figsize=size, dpi=PNG_DPI, facecolor="white")
    grid = fig.add_gridspec(1, 1, left=0.16, right=0.975, bottom=0.10, top=0.98)
    draw(fig, grid[0])
    _export(fig, output / stem)
    plt.close(fig)


def _validate_exports(output: Path) -> dict[str, Any]:
    stems = ["main", "panel_A", "panel_B", "panel_C"]
    details: dict[str, Any] = {}
    for stem in stems:
        png = output / f"{stem}.png"
        pdf = output / f"{stem}.pdf"
        if not png.is_file() or not pdf.is_file():
            raise FigureRenderError(f"FIGURE_EXPORT_BLOCKED: missing {stem}")
        with Image.open(png) as image:
            dpi = image.info.get("dpi", (0.0, 0.0))
            passed = image.mode == "RGB" and min(dpi) >= 599.0
            details[stem] = {
                "mode": image.mode,
                "dpi": [float(value) for value in dpi],
                "size_pixels": list(image.size),
                "pdf_present": True,
                "pass": passed,
            }
        if not passed:
            raise FigureRenderError(
                f"FIGURE_EXPORT_BLOCKED: {stem} is not RGB at 600 dpi"
            )
    svg_absent = not any(output.glob("*.svg"))
    if not svg_absent:
        raise FigureRenderError("FIGURE_EXPORT_BLOCKED: SVG output is prohibited")
    return {
        "status": "PASS",
        "exports": details,
        "svg_absent": svg_absent,
    }


def render_academic_report(
    pair_summary: pd.DataFrame,
    recovery_summary: pd.DataFrame,
    output_dir: str | Path,
    *,
    method_order: tuple[str, ...],
    scenario_order: tuple[str, ...],
) -> dict[str, Any]:
    """Render one dynamic multi-panel figure and standalone panel exports."""

    _resolve_arial()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    method_meta = (
        pair_summary[
            ["method_id", "method_display_name"]
        ].drop_duplicates("method_id").set_index("method_id")
    )
    labels = [
        str(method_meta.loc[method, "method_display_name"]) for method in method_order
    ]
    label_map = dict(zip(method_order, labels, strict=True))
    method_height = max(2.6, 0.27 * len(method_order) + 1.25)
    positive_count = len(recovery_summary[["scenario_id", "method_id"]].drop_duplicates())
    recovery_height = max(2.4, 0.23 * max(positive_count, 1) + 1.35)
    main_size = (7.1, method_height * 2 + recovery_height)
    fig = plt.figure(figsize=main_size, dpi=PNG_DPI, facecolor="white")
    outer = fig.add_gridspec(
        3,
        1,
        left=0.16,
        right=0.975,
        bottom=0.035,
        top=0.99,
        height_ratios=[method_height, method_height, recovery_height],
        hspace=0.24,
    )
    _draw_panel_a(
        fig, outer[0], pair_summary, method_order, scenario_order, labels
    )
    _draw_panel_b(
        fig, outer[1], pair_summary, method_order, scenario_order, labels
    )
    _draw_panel_c(fig, outer[2], recovery_summary, pair_summary, label_map)
    _export(fig, output / "main")
    plt.close(fig)

    panel_sizes = {
        "A": (7.1, method_height),
        "B": (7.1, method_height),
        "C": (7.1, recovery_height),
    }
    drawers: dict[str, Callable[[mpl.figure.Figure, Any], None]] = {
        "A": lambda figure, parent: _draw_panel_a(
            figure, parent, pair_summary, method_order, scenario_order, labels
        ),
        "B": lambda figure, parent: _draw_panel_b(
            figure, parent, pair_summary, method_order, scenario_order, labels
        ),
        "C": lambda figure, parent: _draw_panel_c(
            figure, parent, recovery_summary, pair_summary, label_map
        ),
    }
    for panel in ["A", "B", "C"]:
        _render_one(output, f"panel_{panel}", panel_sizes[panel], drawers[panel])

    source = output / "source_data"
    source.mkdir()
    panel_a = pair_summary[
        [
            "scenario_id",
            "method_id",
            "method_display_name",
            "material_gap",
            "delta",
            "gate_status",
        ]
    ]
    panel_b = pair_summary[
        [
            "scenario_id",
            "method_id",
            "method_display_name",
            "Q",
            "M",
            "R_decomp",
        ]
    ]
    panel_a.to_csv(source / "panel_A_material_headroom.csv", index=False)
    panel_b.to_csv(source / "panel_B_decomposition.csv", index=False)
    recovery_summary.to_csv(source / "panel_C_recovery_boundaries.csv", index=False)
    export_validation = _validate_exports(output)
    manifest = {
        "status": "PASS",
        "dynamic_method_set": True,
        "method_count": len(method_order),
        "scenario_count": len(scenario_order),
        "method_order": list(method_order),
        "scenario_order": list(scenario_order),
        "main": {"width_in": main_size[0], "height_in": main_size[1]},
        "panels": [
            {
                "id": panel,
                "label": panel,
                "title": title,
                "title_outside": True,
                "title_parallel": True,
                "width_in": panel_sizes[panel][0],
                "height_in": panel_sizes[panel][1],
            }
            for panel, title in [
                ("A", "Material remapping headroom across deployment pairs"),
                ("B", "Reliability decomposition on untouched target evaluation"),
                ("C", "Finite-donor recovery boundaries for eligible pairs"),
            ]
        ],
        "font_family": FONT_FAMILY,
        "all_text_bold": True,
        "export": {"dpi": PNG_DPI, "formats": ["PNG", "PDF"], "svg": False},
        "source_data": {
            path.name: _sha256(path) for path in sorted(source.glob("*.csv"))
        },
        "validation": export_validation,
    }
    (output / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
