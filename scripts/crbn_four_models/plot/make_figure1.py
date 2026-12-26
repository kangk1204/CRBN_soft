"""Render Figure 1 from its frozen reference traces and defined DDB1 constraints.

Run: python -B make_figure1.py
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "source_data"
DPI = 600
WIDTH_IN, HEIGHT_IN = 7.2, 3.35
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "lines.linewidth": 1,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "svg.hashsalt": "crbn-figure1",
    }
)


def reader(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def draw_reference(fig):
    data = reader(SOURCE / "Figure1_a.csv")
    assert len(data) == 538 and {row["state"] for row in data} == {"open", "closed"}
    spacing = reader(SOURCE / "Figure1_a_spacing.csv")
    assert len(spacing) == 2
    ink = {"HB": "#94999E", "Lon": "#006B9E", "TBD": "#BC5500"}
    fig.text(0.049, 0.922, "a   CRBN reference states", fontsize=9, fontweight="bold", va="bottom")
    for state, n, x0, record in zip(
        ("open", "closed"), (5, 65), (0.049, 0.335), spacing, strict=True
    ):
        rows = [r for r in data if r["state"] == state]
        ids = np.array([int(r["author_residue"]) for r in rows])
        assert len(ids) == len(set(ids)) == 269 and np.all(np.diff(ids) > 0)
        domains = np.array([r["domain"] for r in rows])
        xyz = np.array([[float(r[k]) for k in ("mean_x_A", "mean_y_A", "mean_z_A")] for r in rows])
        xy = np.array([[float(r[k]) for k in ("display_x_A", "display_y_A")] for r in rows])
        assert np.isfinite(xy).all() and np.isfinite(xyz).all()
        assert record["state"] == state and int(record["reference_structure_count"]) == n
        distance = float(record["centroid_distance_A"])
        np.testing.assert_allclose(
            distance,
            np.linalg.norm(xyz[domains == "Lon"].mean(0) - xyz[domains == "TBD"].mean(0)),
            atol=1e-9,
            rtol=0,
        )
        ax = fig.add_axes([x0, 0.186, 0.264, 0.603])
        for i in range(len(ids) - 1):
            if ids[i + 1] != ids[i] + 1:
                continue
            group = domains[i] if domains[i] == domains[i + 1] else "HB"
            ax.plot(
                *xy[i : i + 2].T,
                color=ink[group],
                lw=1.12 if group != "HB" else 0.84,
                solid_capstyle="round",
                zorder=3 if group != "HB" else 2,
            )
        for i, r in enumerate(ids):
            if (i == 0 or ids[i - 1] != r - 1) and (i == len(ids) - 1 or ids[i + 1] != r + 1):
                ax.scatter(*xy[i], s=3, color=ink[domains[i]], zorder=3, linewidths=0)
        for group in ("Lon", "TBD"):
            x = xy[domains == group, 0].mean()
            ax.text(x, -34, group, color=ink[group], weight="bold", ha="center", fontsize=8.4)
        ax.set(xlim=(-34, 44), ylim=(-38, 40), aspect="equal")
        ax.set_axis_off()
        xmid = ax.get_position(original=True).x0 + ax.get_position(original=True).width / 2
        fig.text(xmid, 0.833, f"{state.capitalize()} ({n})", fontsize=9, weight="bold", ha="center")
        fig.text(xmid, 0.135, f"Centroid distance: {distance:.1f} Å", fontsize=7.8, ha="center")


def draw_conditions(fig):
    rows = reader(BASE / "inputs" / "ddb1_conditions.csv")
    modes = ("Fixed", "Rigid", "Internal only", "Flexible")
    keys = ("shift_rotate_allowed", "shape_change_allowed")
    assert tuple(r["model"] for r in rows) == modes
    assert all(r["ddb1_included"] == "True" for r in rows)
    assert [tuple(r[k] for k in keys) for r in rows] == [
        ("False", "False"),
        ("True", "False"),
        ("False", "True"),
        ("True", "True"),
    ]
    words = {"True": "Yes", "False": "No"}
    ax = fig.add_axes([0.665, 0.25, 0.303, 0.62])
    ax.set_axis_off()
    fig.text(0.665, 0.922, "b   DDB1 model conditions", fontsize=9, fontweight="bold", va="bottom")
    table = [
        ("Model", "Shift and\nrotate", "Change\nshape"),
        *((r["model"], *(words[r[k]] for k in keys)) for r in rows),
    ]
    top, bottom = 0.90, 0.10
    step = (top - bottom) / len(table)
    for i, cells in enumerate(table):
        upper = top - i * step
        ax.plot(
            [0, 1],
            [upper, upper],
            color="#24313A" if i < 2 else "#CCD2D6",
            lw=0.58 if i < 2 else 0.42,
            transform=ax.transAxes,
            clip_on=False,
        )
        for x, text, align in zip(
            (0.022, 0.555, 0.845), cells, ("left", "center", "center"), strict=True
        ):
            ax.text(
                x,
                upper - step * 0.5,
                text,
                ha=align,
                va="center",
                transform=ax.transAxes,
                fontsize=8.2,
                weight="bold" if i == 0 else "normal",
            )
    ax.plot(
        [0, 1], [bottom, bottom], color="#24313A", lw=0.58, transform=ax.transAxes, clip_on=False
    )
    with (SOURCE / "Figure1_b.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "shift_and_rotate", "change_shape"])
        writer.writerows(table[1:])


def main():
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    draw_reference(fig)
    draw_conditions(fig)
    fig.savefig(BASE / "Figure1.png", facecolor="white", dpi=DPI)
    fig.savefig(
        BASE / "Figure1.pdf", facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(BASE / "Figure1.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
