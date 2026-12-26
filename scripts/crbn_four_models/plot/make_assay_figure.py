"""Primary package-124 views and source-qualified assay reuse; no new model fitting."""

import pandas as pd
import matplotlib.pyplot as plt


def build(base, src, title, tidy, save):
    blue = "#0072B2"
    orange = "#D55E00"

    a = pd.read_csv(base / "curation_inputs/assay_measurements.csv", keep_default_na=False)
    constructs = pd.read_csv(base / "curation_inputs/constructs.csv", keep_default_na=False)
    issues = pd.read_csv(base / "curation_inputs/source_quality_issues.csv", keep_default_na=False)
    f, axs = plt.subplots(2, 2, figsize=(7.5, 7.1))
    f.subplots_adjust(left=0.16, right=0.91, top=0.94, bottom=0.14, hspace=0.78, wspace=0.72)
    ax = axs[0, 0]
    title(ax, "a", "Assay records by construct")
    ids = ["OCONNOR2025:CRBNMIDI", "OCONNOR2025:CRBN_DDB1_DELTA_BPB", "OCONNOR2025:CRBN_TBD"]
    counts = a.groupby("construct_id").size().reindex(ids)
    ax.barh(range(3), counts, color=[blue, orange, "#009E73"])
    ax.invert_yaxis()
    ax.set_yticks(range(3), ["CRBNmidi", "CRBN–DDB1\nΔBPB", "CRBN TBD"])
    ax.set_xlim(0, 280)
    ax.set_xlabel("Source-extracted records")
    for j, v in enumerate(counts):
        ax.text(v + 4, j, str(v), va="center", fontsize=8)
    src(
        "S2",
        "a",
        counts.rename("source_records").reset_index().merge(constructs, on="construct_id"),
        "All 270 source-extracted rows. Construct families are assigned from source tables; counts include summaries, ranges, descriptors and protocol parameters.",
    )
    ax = axs[0, 1]
    title(ax, "b", "Thermal shifts in CRBNmidi")
    q = a[(a.table_id == "S4") & (a.measurement == "delta_Tm")].copy()
    assert len(q) == 24 and q.construct_id.nunique() == 1
    q["display_delta_Tm_C"] = pd.to_numeric(q.value)
    variants = ["WT", "H378N", "H378A", "Q100A", "L60A", "L60A_H378A"]
    compounds = ["Lenalidomide", "Pomalidomide", "Iberdomide", "Mezigdomide"]
    # Compound and mutation labels are read exactly from the source-derived table.
    if set(variants) != set(q.mutation):
        variants = list(dict.fromkeys(q.mutation))
    if set(compounds) != set(q.compound):
        compounds = list(dict.fromkeys(q.compound))
    mat = q.pivot(index="mutation", columns="compound", values="display_delta_Tm_C").loc[
        variants, compounds
    ]
    from matplotlib.colors import TwoSlopeNorm

    im = ax.imshow(
        mat,
        aspect="auto",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(
            vmin=min(mat.to_numpy().min(), -0.01), vcenter=0, vmax=mat.to_numpy().max()
        ),
        interpolation="nearest",
    )
    ax.set_yticks(range(6), [v.replace("_", "/") for v in variants])
    ax.set_xticks(
        range(4),
        [
            c.replace("Lenalidomide", "Len.")
            .replace("Pomalidomide", "Pom.")
            .replace("Iberdomide", "Iber.")
            .replace("Mezigdomide", "Mezi.")
            for c in compounds
        ],
        rotation=45,
        ha="right",
    )
    for i in range(6):
        for j in range(4):
            val = mat.iloc[i, j]
            rgba = im.cmap(im.norm(val))
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if lum < 0.52 else "black",
            )
    cb = f.colorbar(im, ax=ax, pad=0.04, fraction=0.05)
    cb.set_label("ΔTm (°C)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    src(
        "S2",
        "b",
        q,
        "Exact 24 source Table S4 thermal-shift summaries within CRBNmidi. WT values repeat Table S3 summaries and are marked duplicate_summary_of. No cross-construct pooling, replicate inference, error-bar reconstruction or model calibration.",
    )
    ax = axs[1, 0]
    title(ax, "c", "Types of assay records")
    kinds = [
        "measurement",
        "summary",
        "protocol_parameter",
        "sample_descriptor",
        "range",
        "unavailable",
    ]
    counts = a.groupby("record_kind").size().reindex(kinds)
    ax.barh(range(6), counts, color=blue)
    ax.invert_yaxis()
    ax.set_yticks(
        range(6),
        [
            "Measurement",
            "Summary",
            "Protocol parameter",
            "Sample descriptor",
            "Range",
            "Unavailable",
        ],
        fontsize=7.7,
    )
    ax.set_xlim(0, 190)
    ax.set_xlabel("Source-extracted records")
    for j, v in enumerate(counts):
        ax.text(v + 3, j, str(v), va="center", fontsize=8)
    src(
        "S2",
        "c",
        counts.rename("source_records").reset_index(),
        "Mutually exclusive row types assigned using source-table semantics. Measurement and summary counts are not independent biological sample counts; nine repeated summaries have explicit duplicate links.",
    )
    ax = axs[1, 1]
    title(ax, "d", "Source inconsistencies")
    labels = ["Heat annotation", "Compound 4 fit", "Porod volume unit"]
    n = issues.affected_rows.to_numpy()
    assert n.tolist() == [8, 4, 11]
    ax.barh(range(3), n, color=blue)
    ax.set_yticks(range(3), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 13)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_xlabel("Affected records")
    for j, v in enumerate(n):
        ax.text(v + 0.3, j, str(v), va="center", fontsize=8)
    src(
        "S2",
        "d",
        issues,
        "Three distinct source-level issues, covering 23 unique rows. Matching the source is a transcription check, separate from source consistency. Raw values, units and annotations are unchanged; no guessed correction is made.",
    )
    save(f, "S2")
