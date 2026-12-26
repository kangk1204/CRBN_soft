"""Rebuild Figures 2 and 3 from the source tables distributed with this package."""

from pathlib import Path
import csv
import json
import math
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "source_data"
BLUE = "#17628A"
ORANGE = "#D59230"
INK = "#173044"
GRAY = "#667784"
LIGHT = "#DCE3E7"
APO = ["8CVP", "8D7X", "8D7Y"]
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "svg.fonttype": "none",
        "svg.hashsalt": "CRBN-Biomedicines-v8",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    for suffix, meta in (
        (".png", {"Software": "Matplotlib"}),
        (".svg", {"Date": None}),
        (".pdf", {"CreationDate": None, "ModDate": None}),
    ):
        fig.savefig(ROOT / f"{stem}{suffix}", dpi=600, metadata=meta)
    plt.close(fig)


def source_data(name, headers, records):
    with (DATA / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(records)


def tidy(ax):
    for k in ("top", "right", "left"):
        ax.spines[k].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", color=LIGHT)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LIGHT, linewidth=0.6)


def main_figure():
    rows = read("Figure2_model_inputs.csv")
    assert [r["pdb"] for r in rows] == APO
    values = [[float(r[k]) for k in ("fixed", "rigid", "flexible")] for r in rows]
    if not np.isfinite(values).all() or not np.all(np.asarray(values) > 0):
        raise ValueError("Log-ratio contributions require positive finite inputs.")
    body, internal, shares = [], [], []
    for r, (f, b, u) in zip(rows, values, strict=True):
        first, extra = math.log(b / f), math.log(u / b)
        total = math.log(u / f)
        share = 100 * first / total
        assert first > 0 and extra > 0
        for v, k in (
            (first, "body"),
            (extra, "internal"),
            (total, "total"),
            (share, "body_share_percent"),
        ):
            assert math.isclose(v, float(r[k]), rel_tol=1e-12, abs_tol=1e-14)
        body.append(first)
        internal.append(extra)
        shares.append(share)
    assert [round(x, 1) for x in shares] == [91.4, 86.8, 89.5]
    # Panel a is the prespecified worked example already used in manuscript Table 1.
    # Figure 2 has its own plotting style so the other figures do not change.
    with plt.rc_context(
        {
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "text.color": "#171717",
            "axes.labelcolor": "#171717",
            "axes.edgecolor": "#373737",
            "xtick.color": "#171717",
            "ytick.color": "#171717",
            "axes.linewidth": 0.65,
            "hatch.linewidth": 0.48,
        }
    ):
        fig = plt.figure(figsize=(7.2, 2.06))
        fig.text(0.021, 0.862, "a", fontsize=10, weight="bold", va="center")
        fig.text(0.096, 0.862, "8CVP", va="center")
        fig.text(0.460, 0.862, "b", fontsize=10, weight="bold", va="center")
        ax = fig.add_axes([0.096, 0.253, 0.314, 0.485])
        bx = fig.add_axes([0.530, 0.253, 0.273, 0.485])
        yy = [2, 1, 0]
        for plot in (ax, bx):
            for spine in ("top", "right", "left"):
                plot.spines[spine].set_visible(False)
            plot.set_ylim(-0.53, 2.53)
            plot.tick_params(axis="x", length=2.6, width=0.65, pad=3, labelsize=8)
            plot.tick_params(axis="y", length=0, pad=5, labelsize=8)
        ax.set_xlim(0, 56)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_yticks(yy, ["Fixed", "Rigid", "Flexible"])
        ax.set_xlabel("Calculated relative compliance $S$", labelpad=4)
        ax.plot(values[0], yy, "o", color="#242424", markersize=4, linestyle="none")
        for y, val in zip(yy, values[0], strict=True):
            ax.annotate(
                f"{val:.2f}",
                (val, y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )

        filled = {"facecolor": "#344B5C", "edgecolor": "#344B5C", "linewidth": 0.65}
        hatched = {"facecolor": "white", "edgecolor": "#344B5C", "linewidth": 0.65, "hatch": "///"}
        bx.set_xlim(0, 0.4)
        bx.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0", "0.1", "0.2", "0.3", "0.4"])
        bx.set_yticks(yy, APO)
        bx.set_xlabel("Increase in log $S$", labelpad=4)
        bx.barh(yy, body, height=0.49, **filled)
        bx.barh(yy, internal, left=body, height=0.49, **hatched)
        legend = [
            Patch(**filled, label="Fixed to rigid"),
            Patch(**hatched, label="Rigid to flexible"),
        ]
        fig.legend(
            handles=legend,
            loc="center left",
            bbox_to_anchor=(0.530, 0.862),
            ncols=2,
            frameon=False,
            borderaxespad=0,
            columnspacing=1.05,
            handlelength=1.35,
            handletextpad=0.5,
            fontsize=7.7,
        )

        # The percentage column is in neither the compliance nor the log-increase axis.
        share_x = 0.834
        for y, pct in zip(yy, shares, strict=True):
            fy = fig.transFigure.inverted().transform(bx.transData.transform((0, y)))[1]
            fig.text(share_x, fy, f"{pct:.1f}%", fontsize=8, va="center")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for label in (*fig.texts, *fig.legends):
            box = label.get_window_extent(renderer)
            assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
        save(fig, "Figure2")
    source_data(
        "Figure2_a.csv",
        ["pdb", "model", "relative_compliance_S"],
        (("8CVP", m, v) for m, v in zip(("fixed", "rigid", "flexible"), values[0], strict=True)),
    )
    source_data(
        "Figure2_b.csv",
        [
            "pdb",
            "log_gain_fixed_to_rigid",
            "log_gain_rigid_to_flexible",
            "total_log_gain",
            "rigid_share_percent",
        ],
        ((p, a, b, a + b, s) for p, a, b, s in zip(APO, body, internal, shares, strict=True)),
    )


def sensitivity_figure():
    fig = plt.figure(figsize=(7.5, 5.15))
    pdbs = APO + ["6H0F", "7U8F"]
    settings = ["13 U", "13 I", "15 U", "15 I", "18 U", "18 I"]
    for i, (panel, key, title) in enumerate(
        [
            ("a", "C_close_ratio", "Directional compliance C"),
            ("b", "S_close_ratio", "Relative compliance S"),
        ]
    ):
        records = read(f"Figure3_{panel}.csv")
        lookup = {(r["pdb"], r["setting"]): float(r[key]) for r in records}
        assert len(lookup) == len(records) == 30 and {r["model"] for r in records} == {"flexible"}
        matrix = np.array([[lookup[p, s] for s in settings] for p in pdbs])
        assert (matrix > 1).sum() == (0 if panel == "a" else 6)
        x = 0.12 + 0.50 * i
        ax = fig.add_axes([x, 0.59, 0.29, 0.31])
        im = ax.imshow(matrix, cmap="cividis", aspect="auto", interpolation="nearest")
        ax.set_title(f"{panel}    {title}", loc="left", fontsize=11, weight="bold", pad=10)
        ax.set_yticks(range(5), pdbs)
        ax.set_xticks(range(6), settings, rotation=45, ha="right", fontsize=8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, cax=fig.add_axes([x + 0.305, 0.59, 0.014, 0.31]))
        cb.ax.tick_params(labelsize=8)
    candidates = read("Figure3_c.csv")
    labs = ["P186", "Y221", "K222", "S339", "R262", "W264", "P289", "L422"]
    criteria = ["Original", "Apo O", "Apo E", "Eng. O", "Eng. E", "All wt. O", "All wt. E"]
    binary = {(r["label"], r["criterion_display"]): r["retained"] for r in candidates}
    assert len(binary) == len(candidates) == 56 and set(binary.values()) == {"True", "False"}
    matrix = np.array([[binary[lab, crit] == "True" for crit in criteria] for lab in labs])
    assert [lab for lab, both in zip(labs, matrix[:, -2:].all(1)) if both] == ["P289"]
    ax = fig.add_axes([0.12, 0.165, 0.755, 0.242])
    ax.imshow(
        matrix,
        vmin=0,
        vmax=1,
        cmap=ListedColormap([LIGHT, BLUE]),
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_title("c    Contact group sensitivity", loc="left", fontsize=11, weight="bold", pad=9)
    ax.set_yticks(range(8), labs, fontsize=8.3)
    ax.set_xticks(range(7), criteria, fontsize=8.3)
    ax.tick_params(length=0, pad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.legend(
        handles=[
            Patch(color=BLUE, label="Criterion met"),
            Patch(color=LIGHT, label="Criterion not met"),
        ],
        loc="center left",
        bbox_to_anchor=(0.104, 0.054),
        ncols=2,
        frameon=False,
        fontsize=8.7,
    )
    save(fig, "Figure3")


if __name__ == "__main__":
    main_figure()
    sensitivity_figure()
    (ROOT / "environment.json").write_text(
        json.dumps(
            {
                "regeneration": "python -B make_core_figures.py",
                "python": platform.python_version(),
                "matplotlib": matplotlib.__version__,
                "numpy": np.__version__,
                "source": "R1.1.1 archived Figure2_c (new Figure 2), Figure2_a, Figure2_b, Figure2_d (new Figure 3)",
                "filters": "Panel 2a is the 8CVP worked example in Table 1. Panel 2b retains all three apo references.",
                "basis": "15 Å uniform springs, expanded observed residue coverage for Figure 2",
                "limits": "Model outputs from one study in Figure 2. No experimental motion, model trajectory, or inferential test.",
                "rendering": "PNG at 600 dpi; PDF and SVG use vector text and bars with rasterized heatmap cells. No random sampling.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
