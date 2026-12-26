"""Prepare Figure 1a coordinates and rebuild Figures 4 and S1 to S3 from immutable saved-output inputs.

Run: python -B make_other_figures.py. This script does not rerun model calculations.
"""

from pathlib import Path
import json, re, sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

BASE = Path(__file__).resolve().parent
I = BASE / "inputs"
S = BASE / "source_data"
S.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "crbn-biomedicines-v8",
    }
)
APO = ["8CVP", "8D7X", "8D7Y"]
ENG = ["6H0F", "7U8F"]
CLOSED = ["9UUM", "9V0A", "9V0B", "9V0F"]
ORDER = APO + ENG + CLOSED
COL = ["#0072B2", "#D55E00", "#009E73"]
GRAY = "#616A73"
BLUE = "#0072B2"
ORANGE = "#D55E00"
MET = ["C_close", "mean_compliance", "S_close"]
SYM = ["C", r"$\overline{C}$", "S"]
LOAD = [0, 0.01, 0.1, 1, 10, 100, np.inf]
LABEL = ["0", ".01", ".1", "1", "10", "100", r"$\infty$"]
M = pd.read_csv(I / "models.csv", keep_default_na=False)
E = pd.read_csv(I / "lambda_endpoints.csv", keep_default_na=False)
R = pd.read_csv(I / "load_log_recovery.csv", keep_default_na=False)
REG = pd.read_csv(I / "condition_registry.csv", keep_default_na=False)
REG["pdb_order"] = REG.pdb.map(dict(zip(ORDER, range(9))))
REG = REG.sort_values(
    ["pdb_order", "cutoff_A", "weighting", "regime", "other_partner_mode"]
).reset_index(drop=True)
REG["condition_index"] = np.arange(1, 55)
FX = pd.read_csv(I / "selected_contact_effects.csv", keep_default_na=False)
for c in FX.columns:
    if c.endswith(("_percent_f1p2", "_analytic_derivative")) or c == "D_g":
        FX[c] = pd.to_numeric(FX[c], errors="coerce")
PANELS = {}
TRANS = {}


def src(fig, panel, df, transform):
    if fig == 3:
        fig = 4
    name = f"Figure{fig}_{panel}.csv"
    df.to_csv(S / name, index=False)
    PANELS.setdefault(fig, []).append(name)
    TRANS.setdefault(fig, []).append(f"{panel}: {transform}")


def title(ax, letter, label):
    ax.set_title(label, loc="left", pad=8)
    ax.text(
        -0.17, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom"
    )


def tidy(ax):
    ax.tick_params(length=3, width=0.6)
    ax.grid(axis="y", alpha=0.15, zorder=0)


def save(fig, n):
    if n == 3:
        n = 4
    fig.savefig(BASE / f"Figure{n}.png", facecolor="white", dpi=600)
    fig.savefig(
        BASE / f"Figure{n}.pdf", facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    path = BASE / f"Figure{n}.svg"
    fig.savefig(path, facecolor="white", metadata={"Date": None})
    path.write_text(
        re.sub(r"<!DOCTYPE[^>]*>", "", path.read_text(encoding="utf-8")), encoding="utf-8"
    )
    plt.close(fig)


def log_identity(ax, x, y, xlabel, ylabel):
    if not (
        np.isfinite(x).all()
        and np.isfinite(y).all()
        and np.all(np.asarray(x) > 0)
        and np.all(np.asarray(y) > 0)
    ):
        raise ValueError("Log-compliance plot requires finite positive supplied values")
    low = min(np.min(x), np.min(y))
    high = max(np.max(x), np.max(y))
    ax.plot([low, high], [low, high], color=GRAY, lw=0.8, zorder=1)
    ax.scatter(x, y, s=9, color=BLUE, alpha=0.45, edgecolors="none", zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    tidy(ax)


def simple_table(ax, headers, rows, xs, top=0.92, bottom=0.12, align=None):
    ax.set_axis_off()
    align = align or ["left"] * len(xs)
    h = (top - bottom) / (len(rows) + 1)
    for i, row in enumerate([headers, *rows]):
        upper = top - i * h
        color = "#24313A" if i < 2 else "#CCD2D6"
        ax.plot([0, 1], [upper, upper], color=color, lw=0.58, transform=ax.transAxes, clip_on=False)
        for x, label, ha in zip(xs, row, align, strict=True):
            ax.text(
                x,
                upper - h * 0.49,
                label,
                transform=ax.transAxes,
                ha=ha,
                va="center",
                fontsize=8.4,
                weight="bold" if i == 0 else "normal",
            )
    ax.plot(
        [0, 1], [bottom, bottom], color="#24313A", lw=0.58, transform=ax.transAxes, clip_on=False
    )


def plot_group_gain(ax, counts):
    y = [1, 0]
    ax.barh(y, counts, color=["#788994", BLUE], height=0.46)
    ax.set_yticks(y, ["No change", "One more group"])
    ax.set_xlim(0, 48)
    ax.set_ylim(-0.49, 1.49)
    ax.set_xticks([0, 15, 30, 45])
    ax.set_xlabel("Model conditions (of 54)")
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E2E6E9", lw=0.6)
    ax.spines["left"].set_visible(False)
    for row, value in zip(y, counts, strict=True):
        ax.text(value + 1, row, str(value), va="center", weight="bold", fontsize=9)


# Figure 1 sets up the comparison in Figure 2. Coverage and record counts are
# descriptive quality-control panels and are shown in Supplementary Figure S3.
f = plt.figure(figsize=(7.2, 3.35))
supp = plt.figure(figsize=(7.2, 6.55))
axs = np.array(
    [
        [supp.add_axes([0.10, 0.766, 0.86, 0.175]), f.add_axes([0.049, 0.186, 0.264, 0.603])],
        [supp.add_axes([0.157, 0.433, 0.276, 0.232]), f.add_axes([0.665, 0.25, 0.303, 0.62])],
        [supp.add_axes([0.619, 0.433, 0.343, 0.232]), supp.add_axes([0.225, 0.105, 0.69, 0.139])],
    ]
)


def figure_one_title(ax, letter, label):
    ax.set_title(f"{letter}   {label}", loc="left", pad=8, fontweight="bold")


ax = axs[0, 0]
figure_one_title(ax, "a", "Data used in the study")
layers = [
    ("primary124", "Scientific reference", "30 conditions; 240 models", "12,780 contact records"),
    (
        "saved_boundary",
        "Saved boundary subset",
        "54 conditions; 1,512 baselines",
        "828 selected contact effects",
    ),
    (
        "curation",
        "Experimental context",
        "3 assay constructs; 270 source rows",
        "Source, variant and endpoint links",
    ),
]
simple_table(
    ax,
    ("Data set", "Scope", "Records"),
    [
        ("Primary calculations", "30 conditions", "240 models"),
        ("Restraint calculations", "54 conditions", "1,512 baseline records"),
        ("Published assays", "3 constructs", "270 source records"),
    ],
    (0.012, 0.47, 0.69),
    top=0.96,
    bottom=0.05,
)
src(
    "S3",
    "a",
    pd.DataFrame(layers, columns=["layer", "label", "record_counts_1", "record_counts_2"]),
    "Three versioned layers; 120 zero-load model links; 142 unique boundary group IDs are repeated across condition and policy records, not 15,336 unique groups.",
)
z = np.load(I / "reference_ensemble_portable.npz", allow_pickle=False)
xyz = z["aligned_coordinates_A"]
op = z["open_mask"]
res = z["author_residue_numbers"]
means = np.stack([xyz[op].mean(0), xyz[~op].mean(0)])
center = xyz.mean((0, 1))
_, _, vt = np.linalg.svd(means.mean(0) - center, full_matrices=False)
basis = vt[:2].T
for j in range(2):
    if basis[np.argmax(abs(basis[:, j])), j] < 0:
        basis[:, j] *= -1
proj = (means - center) @ basis
assert xyz.shape == (70, 269, 3) and len(res) == len(set(res)) == 269 and np.isfinite(xyz).all()
assert op.dtype == np.bool_ and int(op.sum()) == 5
f.text(0.049, 0.922, "a   CRBN reference states", fontsize=9, fontweight="bold", va="bottom")
coverage_input = pd.read_csv(I / "observed_coverage.csv", keep_default_na=False)
assigned = coverage_input.loc[
    coverage_input.residue.isin(res) & coverage_input.domain.ne(""), ["residue", "domain"]
].drop_duplicates()
assert len(assigned) == 269 and assigned.residue.nunique() == 269
domains = assigned.set_index("residue").loc[res, "domain"].to_numpy()
assert pd.Series(domains).value_counts().to_dict() == {"HB": 100, "NTD": 90, "TBD": 79}
name_map = {"HB": "HB", "NTD": "Lon", "TBD": "TBD"}
ink = {"HB": "#94999E", "NTD": "#006B9E", "TBD": "#BC5500"}
scale = (-34, 44, -38, 40)
ref_axes = [axs[0, 1], f.add_axes([0.335, 0.186, 0.264, 0.603])]
spacing = []
for j, (state, n, ax) in enumerate(zip(("open", "closed"), (5, 65), ref_axes, strict=True)):
    coords = proj[j]
    for i in range(len(res) - 1):
        if res[i + 1] != res[i] + 1:
            continue
        group = domains[i] if domains[i] == domains[i + 1] else "HB"
        ax.plot(
            *coords[i : i + 2].T,
            color=ink[group],
            lw=1.12 if group != "HB" else 0.84,
            solid_capstyle="round",
            zorder=3 if group != "HB" else 2,
        )
    for i, r in enumerate(res):
        if (i == 0 or res[i - 1] != r - 1) and (i == len(res) - 1 or res[i + 1] != r + 1):
            ax.scatter(*coords[i], s=3, color=ink[domains[i]], zorder=3, linewidths=0)
    for group in ("NTD", "TBD"):
        x = coords[domains == group, 0].mean()
        ax.text(x, -34, name_map[group], color=ink[group], weight="bold", ha="center", fontsize=8.4)
    lon = means[j, domains == "NTD"].mean(axis=0)
    tbd = means[j, domains == "TBD"].mean(axis=0)
    dist = float(np.linalg.norm(lon - tbd))
    spacing.append([state, n, *lon, *tbd, dist])
    ax.set(xlim=scale[:2], ylim=scale[2:], aspect="equal")
    assert (
        scale[0] <= coords[:, 0].min() <= coords[:, 0].max() <= scale[1]
        and scale[2] <= coords[:, 1].min() <= coords[:, 1].max() <= scale[3]
    )
    ax.set_axis_off()
    xmid = ax.get_position(original=True).x0 + ax.get_position(original=True).width / 2
    f.text(xmid, 0.833, f"{state.capitalize()} ({n})", fontsize=9, weight="bold", ha="center")
    f.text(xmid, 0.135, f"Centroid distance: {dist:.1f} Å", fontsize=7.8, ha="center")
assert np.allclose(
    [row[-1] for row in spacing], [43.8780323860003, 28.63085686274322], atol=1e-9, rtol=0
)
rows = []
for j, state in enumerate(["open", "closed"]):
    for k, r in enumerate(res):
        rows.append([state, int(r), *means[j, k], *proj[j, k], name_map[domains[k]]])
src(
    1,
    "a",
    pd.DataFrame(
        rows,
        columns=[
            "state",
            "author_residue",
            "mean_x_A",
            "mean_y_A",
            "mean_z_A",
            "display_x_A",
            "display_y_A",
            "domain",
        ],
    ),
    "Mean Cα coordinates of five open and 65 closed conformers. Both panels use the same frozen geometric projection, origin, and axis limits. No interpolation or connections across gaps.",
)
src(
    1,
    "a_spacing",
    pd.DataFrame(
        spacing,
        columns=[
            "state",
            "reference_structure_count",
            "lon_x_A",
            "lon_y_A",
            "lon_z_A",
            "tbd_x_A",
            "tbd_y_A",
            "tbd_z_A",
            "centroid_distance_A",
        ],
    ),
    "Three-dimensional Euclidean distance between domain Cα centroids of each mean structure. Descriptive only; not the definition of the multiresidue closure axis.",
)
ax = axs[1, 0]
figure_one_title(ax, "b", "Reference conformers")
idx = pd.read_csv(I / "reference_ensemble_index.csv")
idx["display_y"] = np.nan
for j, (st, col) in enumerate([("closed", BLUE), ("open", ORANGE)]):
    q = idx[idx.conformation == st].sort_values(["pc1_score", "ensemble_index"])
    yy = j + (np.arange(len(q)) % 7 - 3) * 0.035
    idx.loc[q.index, "display_y"] = yy
    ax.scatter(q.pc1_score, yy, s=13, c=col, alpha=0.75, edgecolors="none")
ax.set_yticks([0, 1], ["Closed", "Open"])
ax.set_xticks([0, 2.5, 5, 7.5])
ax.set_ylim(-0.45, 1.45)
ax.set_xlabel("PC1 score")
ax.grid(axis="x", alpha=0.15)
src(
    "S3",
    "b",
    idx,
    "Saved PC1 scores, without refitting PCA; deterministic vertical offsets only prevent overlap. Counts describe dependent structural records.",
)
ax = axs[2, 0]
figure_one_title(ax, "c", "CRBN residue coverage")
coverage = coverage_input
assert coverage.groupby(["pdb", "residue"]).status.nunique().eq(1).all()
coverage = coverage.drop_duplicates(["pdb", "residue"]).copy()
categories = ["outside_construct", "unobserved", "observed_added", "core"]
coverage["display_code"] = coverage.status.map(dict(zip(categories, range(4))))
mat = coverage.pivot(index="pdb", columns="residue", values="display_code").loc[ORDER]
cmap = ListedColormap(["#FFFFFF", "#DFE3E6", "#E69F00", BLUE])
ax.imshow(
    mat,
    aspect="auto",
    interpolation="nearest",
    cmap=cmap,
    vmin=-0.5,
    vmax=3.5,
    extent=[0.5, 442.5, 8.5, -0.5],
)
ax.set_yticks(range(9), ORDER)
ax.set_xticks([1, 100, 200, 300, 442])
ax.set_xlabel("CRBN author residue number")
for lab, col in zip(
    ["Outside construct", "Unobserved", "Observed added", "Shared core"], cmap.colors, strict=True
):
    ax.scatter([], [], c=col, edgecolor="#BBBBBB", s=20, marker="s", label=lab)
ax.legend(
    loc="upper left",
    bbox_to_anchor=(-0.08, -0.27),
    ncol=2,
    frameon=False,
    columnspacing=1,
    handletextpad=0.3,
    fontsize=6.5,
)
src(
    "S3",
    "c",
    coverage,
    "One row per PDB and residue after verifying identical coverage across condition variants; no gap imputation.",
)
ax = axs[2, 1]
figure_one_title(ax, "d", "Expanded vs original contact rules")
mis = pd.read_csv(I / "candidate_missingness.csv").merge(
    REG[["unit_id", "condition_index", "pdb"]], on="unit_id", validate="many_to_one"
)
assert len(mis) == 108 and mis.unit_id.nunique() == 54
assert mis.total_groups.eq(142).all() and mis.present_groups.between(0, 142).all()
assert (mis.present_groups + mis.absent_groups).eq(mis.total_groups).all()
assert set(mis.policy) == {"original_edges", "expanded_incident_edges"}
pairs = mis.pivot(
    index=["condition_index", "pdb", "unit_id"], columns="policy", values="present_groups"
).sort_index()
assert len(pairs) == 54 and not pairs.isna().any().any()
pairs = pairs.rename(
    columns={"original_edges": "original_count", "expanded_incident_edges": "expanded_count"}
).reset_index()
pairs.columns.name = None
pairs = pairs.merge(
    REG[["unit_id", "scope", "cutoff_A", "weighting"]], on="unit_id", validate="one_to_one"
)
pairs["expanded_minus_original"] = pairs.expanded_count - pairs.original_count
assert set(pairs.expanded_minus_original) == {0, 1}
counts = [int((pairs.expanded_minus_original == n).sum()) for n in (0, 1)]
assert (
    counts == [42, 12]
    and int(pairs.original_count.min()) == 104
    and int(pairs.expanded_count.max()) == 142
)
plot_group_gain(ax, counts)
src(
    "S3",
    "d",
    mis.sort_values(["condition_index", "policy"]),
    "All 54 conditions and both contact inclusion rules, in registry order. Absolute and missing counts are retained.",
)
src(
    "S3",
    "d_paired",
    pairs,
    "Within-condition paired counts and their expanded minus original difference.",
)
src(
    "S3",
    "d_display",
    pd.DataFrame({"expanded_minus_original": [0, 1], "model_condition_count": counts}),
    "Counts of model conditions in each observed difference category. The 54 conditions are not independent structures.",
)
plt.close(f)  # render the four-condition version separately
PANELS[1].append("Figure1_b.csv")
TRANS[1].append("b: F, R, I and U; DDB1 stays present in all four models.")
save(supp, "S3")
if sys.argv[1:] == ["--intro-only"]:
    raise SystemExit(0)

# SUPPLEMENTARY FIGURE 1: descriptive response landscape, without inference over dependent views.
f, axs = plt.subplots(3, 3, figsize=(7.5, 7.85))
f.subplots_adjust(left=0.104, right=0.974, top=0.942, bottom=0.104, hspace=0.96, wspace=0.63)
primary = (
    (M.scope == "primary")
    & (M.cutoff_A == 15)
    & (M.weighting == "uniform")
    & (M.model == "flexible")
)
for j in range(3):
    ax = axs[0, j]
    title(ax, "abc"[j], ["Closure compliance", "Mean compliance", "Relative compliance"][j])
    out = []
    for p, c in zip(APO, COL):
        q = M[primary & (M.pdb == p)].sort_values("load_strength").copy()
        q["normalized_value"] = q[MET[j]] / q[MET[j]].iloc[0]
        q["load_index"] = range(7)
        out.append(q)
        ax.plot(range(7), q.normalized_value, "o-", ms=3, c=c, label=p)
    ax.axhline(1, color=GRAY, lw=0.5, ls=":")
    ax.set_xticks(range(7), LABEL)
    ax.set_xlabel("DDB1 body restraint λ")
    ax.set_ylabel(SYM[j] + r" / value at λ = 0")
    tidy(ax)
    if j == 0:
        ax.legend(frameon=False, loc="lower left", handlelength=1, fontsize=6.5)
    src(
        "S1",
        "abc"[j],
        pd.concat(out),
        "Flexible model; three apo references, 15 Å uniform springs; each metric divided by its own zero-load value; infinity is the exact endpoint. Lines connect recorded load levels only.",
    )
ax = axs[1, 0]
title(ax, "d", "Change in log S")
q = (
    R[
        (R.scope == "primary")
        & (R.cutoff_A == 15)
        & (R.weighting == "uniform")
        & (R.load_strength == 0)
        & (R.metric == "S_close")
    ]
    .set_index("pdb")
    .loc[APO + ENG]
    .reset_index()
)
for delta, key, label, col in [
    (-0.17, "R_body", "Body", BLUE),
    (0.17, "R_internal", "Internal", ORANGE),
]:
    ax.bar(np.arange(5) + delta, q[key], width=0.32, color=col, label=label)
ax.axhline(0, c=GRAY, lw=0.6)
ax.set_xticks(range(5), APO + ENG, rotation=45, ha="right")
ax.set_ylabel("Log-ratio contribution to S")
ax.legend(frameon=False, fontsize=6.5)
tidy(ax)
src(
    "S1",
    "d",
    q,
    "All five primary references at 15 Å uniform, zero load; body = ln(S_rigid/S_fixed), internal = ln(S_flexible/S_rigid). Signed contributions, not energy or motion fractions.",
)
ax = axs[1, 1]
title(ax, "e", "Network settings")
q = E[(E.scope == "primary") & (E.model == "flexible")].copy()
q["setting"] = (
    q.cutoff_A.astype(int).astype(str)
    + " "
    + q.weighting.map({"uniform": "U", "inverse_square": "I"})
)
settings = [f"{c} {w}" for c in [13, 15, 18] for w in ["U", "I"]]
mat = q.pivot(index="pdb", columns="setting", values="C_close_percent_reduction").loc[
    APO + ENG, settings
]
im = ax.imshow(
    mat, aspect="auto", cmap="cividis", vmin=0, vmax=np.ceil(mat.to_numpy().max() / 10) * 10
)
ax.set_yticks(range(5), APO + ENG)
ax.set_xticks(range(6), settings, rotation=50, ha="right")
ax.set_xlabel("Cutoff (Å) and weighting", fontsize=7.5)
cb = f.colorbar(im, ax=ax, pad=0.04, fraction=0.06)
cb.set_label("C reduction at ∞ (%)", fontsize=6.5)
cb.ax.tick_params(labelsize=6)
src(
    "S1",
    "e",
    q,
    "All 30 primary settings; 100 × (1 − flexible C_infinity/C_zero). Shared colour scale, including engineered contexts.",
)
ax = axs[1, 2]
title(ax, "f", "Closed assemblies")
q = E[(E.scope == "assemblies") & (E.model == "flexible")].copy()
q["displayed"] = ~((q.regime == "DDB1_only") & (q.other_partner_mode == "relaxed"))
contexts = [
    ("DDB1_only", "fixed"),
    ("scaffold", "fixed"),
    ("scaffold", "relaxed"),
    ("full", "fixed"),
    ("full", "relaxed"),
]
for j, p in enumerate(CLOSED):
    vals = [
        q[
            (q.pdb == p) & (q.regime == r) & (q.other_partner_mode == m)
        ].C_close_percent_reduction.iloc[0]
        for r, m in contexts
    ]
    ax.plot(
        range(5), vals, "o-", ms=3, lw=0.7, label=p, color=[BLUE, ORANGE, "#009E73", "#CC79A7"][j]
    )
ax.set_xticks(range(5), ["DDB1", "Scaf. F", "Scaf. R", "Full F", "Full R"], rotation=50, ha="right")
ax.set_ylabel("C reduction at ∞ (%)")
ax.legend(frameon=False, fontsize=6, ncol=2, columnspacing=0.6, handlelength=0.8, loc="lower left")
tidy(ax)
src(
    "S1",
    "f",
    q,
    "Four closed structures, 15 Å uniform; F/R = fixed/relaxed other partners. Duplicate DDB1-only controls are retained in source data, displayed once; links guide reading across categorical contexts.",
)
ax = axs[2, 0]
title(ax, "g", "Contact groups")
groups = [
    "186:CRBN_DDB1",
    "221:CRBN_DDB1",
    "222:CRBN_DDB1",
    "339:CRBN_DDB1",
    "262:HB_TBD",
    "264:HB_TBD",
    "289:HB_TBD",
    "422:HB_TBD",
]
q = FX[
    (FX.reference_type == "apo")
    & (FX.policy == "expanded_incident_edges")
    & FX.group_id.isin(groups)
].copy()
summary = []
for j, g in enumerate(groups):
    for k, (metric, col) in enumerate(zip(MET, [BLUE, ORANGE, "#009E73"])):
        vals = q.loc[q.group_id == g, metric + "_percent_f1p2"].dropna()
        mn, med, mx = vals.min(), vals.median(), vals.max()
        summary.append([g, metric, len(vals), mn, med, mx])
        yy = j + (k - 1) * 0.19
        ax.plot([mn, mx], [yy, yy], c=col, lw=1.1)
        ax.plot(med, yy, "o", c=col, ms=2.5)
ax.axvline(0, c=GRAY, lw=0.6, ls=":")
ax.set_yticks(range(8), ["P186", "Y221", "K222", "S339", "R262", "W264", "P289", "L422"])
ax.invert_yaxis()
ax.set_xlabel("Change after factor 1.2 (%)")
for s, c in zip(SYM, [BLUE, ORANGE, "#009E73"]):
    ax.plot([], [], c=c, label=s)
ax.legend(
    frameon=False,
    fontsize=6.5,
    ncol=3,
    loc="upper left",
    bbox_to_anchor=(-0.2, -0.29),
    handlelength=0.9,
    columnspacing=0.7,
)
src(
    "S1",
    "g",
    q,
    "All eight historical groups, expanded incident policy, flexible apo references at 15 Å uniform; factor 1.2. Min–max ranges and medians across 21 dependent structure/load views; not uncertainty intervals.",
)
pd.DataFrame(
    summary, columns=["group_id", "metric", "n_views", "minimum", "median", "maximum"]
).to_csv(S / "FigureS1_g_summary.csv", index=False)
PANELS["S1"].append("FigureS1_g_summary.csv")
ax = axs[2, 1]
title(ax, "h", "Contact strengthening")
q = q[q.group_id.isin(["289:HB_TBD", "339:CRBN_DDB1"])].copy()
for p, c in zip(APO, COL):
    for g, style in [("289:HB_TBD", "-"), ("339:CRBN_DDB1", "--")]:
        zq = q[(q.pdb == p) & (q.group_id == g)].sort_values("load_strength")
        ax.plot(range(7), zq.S_close_percent_f1p2, style, c=c, lw=1, marker="o", ms=2)
ax.set_xticks(range(7), LABEL)
ax.set_xlabel("DDB1 body restraint λ")
ax.set_ylabel("S change, factor 1.2 (%)")
tidy(ax)
for lab, ls in [("P289", "-"), ("S339", "--")]:
    ax.plot([], [], ls, c=GRAY, label=lab)
ax.legend(frameon=False, fontsize=6.5, loc="lower right", handlelength=1.5)
src(
    "S1",
    "h",
    q,
    "Frozen-plan P289 and S339, factor 1.2; same apo colours as panels a–c. Different line styles identify groups; no post hoc selection.",
)
ax = axs[2, 2]
title(ax, "i", "Contact inclusion rules")
q = (
    FX[(FX.pdb == "8CVP") & (FX.load_strength == 0) & (FX.status == "present")]
    .pivot(index="group_id", columns="policy", values="D_g")
    .dropna()
    .reset_index()
)
x = q.original_edges.to_numpy()
y = q.expanded_incident_edges.to_numpy()
lim = max(abs(x).max(), abs(y).max()) * 1.1
ax.plot([-lim, lim], [-lim, lim], c=GRAY, lw=0.7)
ax.scatter(x, y, s=12, c=BLUE, alpha=0.6, edgecolors="none")
ax.axhline(0, lw=0.4, c=GRAY)
ax.axvline(0, lw=0.4, c=GRAY)
ax.set_xscale("symlog", linthresh=0.001)
ax.set_yscale("symlog", linthresh=0.001)
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel("Original policy, Dg")
ax.set_ylabel("Expanded policy, Dg")
tidy(ax)
ax.set_xticks([-0.01, 0, 0.01], ["−0.01", "0", "0.01"])
ax.set_xticks([-0.001, 0.001], minor=True)
src(
    "S1",
    "i",
    q,
    "All present groups with both policy values in 8CVP, flexible zero load, 15 Å uniform; Dg = [ΔlnS(1.1) − ΔlnS(0.9)]/0.2. Symmetric-log axes, linear within ±0.001. Shared-edge groups are dependent.",
)
save(f, "S1")

# FIGURE 3: distinguish numerical agreement from independent evidence.
f, axs = plt.subplots(3, 2, figsize=(7.5, 7.65))
f.subplots_adjust(left=0.12, right=0.98, top=0.955, bottom=0.084, hspace=0.62, wspace=0.48)
checks = (
    pd.read_csv(I / "numerical_validation_by_condition.csv")
    .merge(REG[["unit_id", "condition_index", "scope"]], on="unit_id")
    .sort_values("condition_index")
)
for j, (key, lab) in enumerate(
    [
        ("max_joint_relative_error", "Joint stiffness"),
        ("max_derivative_absolute_error", "Contact derivatives"),
    ]
):
    ax = axs[0, j]
    title(ax, "ab"[j], lab)
    ax.scatter(checks.condition_index, checks[key], s=12, c=BLUE, edgecolors="none")
    ax.axhline(1e-7, c=ORANGE, ls="--", lw=0.8)
    ax.axvline(30.5, c=GRAY, ls=":", lw=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("Condition index")
    ax.set_ylabel("Maximum " + ("relative" if j == 0 else "absolute") + " error")
    tidy(ax)
    src(
        3,
        "ab"[j],
        checks[["unit_id", "condition_index", "scope", key]],
        "All 54 archived verification records; 1–30 primary, 31–54 observed assemblies; separate 10^-7 limits for distinct error definitions.",
    )
ax = axs[1, 0]
title(ax, "c", "Relative compliance")
q = M[["unit_id", "load_strength", "model", "C_close", "mean_compliance", "S_close"]].copy()
q["recomputed_S"] = q.C_close / q.mean_compliance
log_identity(ax, q.recomputed_S, q.S_close, "Recomputed C / mean compliance", "Recorded S")
src(
    3,
    "c",
    q,
    "Every baseline record; arithmetic recomputation from the saved table, not an independent physical observable; log scales.",
)
ax = axs[1, 1]
title(ax, "d", "Infinite restraint")
q = (
    M[M.load_strength == np.inf]
    .pivot(index="unit_id", columns="model", values="C_close")
    .reset_index()
)
log_identity(ax, q.fixed, q.rigid, "Fixed DDB1: C", "Rigid DDB1: C at ∞")
for axis in [ax.xaxis, ax.yaxis]:
    axis.set_major_locator(FixedLocator([0.3, 1, 3]))
    axis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())
src(
    3,
    "d",
    q,
    "All 54 exact rigid-infinity endpoints against their fixed-DDB1 controls. Flexible and isolated values retained in source data for context.",
)
ax = axs[2, 0]
title(ax, "e", "Relative compliance derivative")
q = pd.read_csv(I / "derivative_identity.csv")
q["recomputed_dlogS"] = q.C_close_analytic_derivative - q.mean_compliance_analytic_derivative
x = q.recomputed_dlogS.to_numpy()
y = q.S_close_analytic_derivative.to_numpy()
lo = min(x.min(), y.min())
hi = max(x.max(), y.max())
ax.plot([lo, hi], [lo, hi], c=GRAY, lw=0.7)
ax.scatter(x, y, c=BLUE, s=6, alpha=0.25, edgecolors="none", rasterized=True)
ax.set_xlabel("d ln C − d ln mean compliance")
ax.set_ylabel("Recorded d ln S")
tidy(ax)
src(
    3,
    "e",
    q,
    "All present flexible zero-load groups from every condition and both policies; Shared groups are not independent samples.",
)
ax = axs[2, 1]
title(ax, "f", "Stability of map fits")
q = pd.read_csv(I / "map_stability.csv", keep_default_na=False)
q["value_numeric"] = pd.to_numeric(q.value, errors="coerce")
q["threshold_ratio"] = q.value_numeric / q.original_threshold
maps = ["EMD-55057", "EMD-55058", "EMD-55059"]
for j, (metric, lab, col, marker) in enumerate(
    [("rotation_range_deg", "Rotation", BLUE, "o"), ("coordinate_range", "Coordinate", ORANGE, "s")]
):
    zq = q[(q.metric == metric) & q.emdb_id.isin(maps)].set_index("emdb_id").loc[maps]
    ax.scatter(
        np.arange(3) + (j - 0.5) * 0.13, zq.threshold_ratio, c=col, s=24, marker=marker, label=lab
    )
ax.axhline(1, c=GRAY, ls="--", lw=0.8)
ax.set_yscale("log")
ax.set_ylim(0.7, 40)
ax.set_xticks(range(3), ["55057", "55058", "55059"])
ax.set_xlabel("EMDB accession (EMD-)")
ax.set_ylabel("Observed range / stability limit")
ax.legend(frameon=False, fontsize=7, loc="upper left")
tidy(ax)
src(
    3,
    "f",
    q,
    "Observed variation divided by the original stability threshold: 10 degrees or 0.1 normalized coordinate units. No threshold changed. EMD-55060 is TBD-only and remains not evaluable.",
)
save(f, 3)
REG.to_csv(S / "condition_display_order.csv", index=False)
from make_assay_figure import build

build(BASE, src, title, tidy, save)
(BASE / "plot_specification.json").write_text(
    json.dumps(
        {
            "version": "CRBN-DDB1-v1",
            "panels": PANELS,
            "transformations": TRANS,
            "rendering": "Vector PDF/SVG and 600-dpi PNG. No inferred replicates or confidence intervals.",
            "article_figure_source_data": {
                "Figure1": "Figure1_*",
                "Figure4": "Figure4_*",
                "FigureS1": "FigureS1_*",
                "FigureS2": "FigureS2_*",
                "FigureS3": "FigureS3_*",
            },
        },
        indent=2,
    )
    + "\n"
)
print("Saved reference traces, Figure 4 and S1 to S3 and their source tables.")
