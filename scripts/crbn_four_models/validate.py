"""Compare only after calculation. Validate all model keys, both paths and the joint solve."""

from pathlib import Path
from hashlib import sha256
import csv, json, math, sys
import numpy as np


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def key(r):
    return (r["pdb"], r["window"], int(float(r["cutoff_A"])), r["weighting"], r["model"])


def near(a, b):
    a, b = float(a), float(b)
    if not (np.isfinite([a, b]).all() and math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-7)):
        raise ValueError((a, b))
    return abs(a - b)


def main(here, expected):
    if not __debug__:
        raise RuntimeError("Run without -O")
    fresh = here / "fresh"
    receipt = json.loads((fresh / "complete.json").read_text())
    assert receipt["prepared_inputs"] == sha(here / "coordinates/inputs.json")
    assert receipt["code"] == sha(Path(__file__).with_name("solver.py"))
    names = {p + ".csv" for p in ("8CVP", "8D7X", "8D7Y", "6H0F", "7U8F", "9SVI")}
    assert names == set(receipt["outputs"])
    for name, h in receipt["outputs"].items():
        assert sha(fresh / name) == h

    def keyed(folder):
        rows = [r for name in sorted(names) for r in read(folder / name)]
        tab = {key(r): r for r in rows}
        assert len(rows) == len(tab) == 168
        return tab

    new = keyed(fresh)
    base = keyed(expected)
    assert set(new) == set(base)
    metrics = ("C_close", "mean_compliance", "S_close")
    errors = []
    for k, r in new.items():
        for name in ("n_core", "n_crbn", "n_ddb1", "edges"):
            assert r[name] == base[k][name], (k, name)
        errors.extend(near(r[m], base[k][m]) for m in metrics)
    joint = read(here / "joint.csv")
    prim = {k for k in new if k[1:4] == ("expanded", 15, "uniform")}
    assert len(prim) == len(joint) == 24
    other = []
    for r in joint:
        k = (r["pdb"], "expanded", 15, "uniform", r["model"])
        prim.remove(k)
        assert r["edges"] == new[k]["edges"] and float(r["residual"]) < 1e-7
        other.extend(near(r[m], new[k][m]) for m in metrics)
    summary = []
    for group in dict.fromkeys(k[:4] for k in new):
        values = {
            s: float(new[group + (s,)]["S_close"])
            for s in ("fixed", "rigid", "internal_only", "flexible")
        }
        f, r, i, u = values.values()
        t = math.log(u / f)
        b = math.log(r / f)
        last = math.log(u / i)
        rawratio = float(new[group + ("rigid",)]["C_close"]) / float(
            new[group + ("internal_only",)]["C_close"]
        )
        assert np.isclose(b + math.log(u / r), t) and np.isclose(math.log(i / f) + last, t)
        summary.append(
            dict(zip(("pdb", "window", "cutoff_A", "weighting"), group))
            | values
            | dict(
                S_rigid_over_internal=r / i,
                C_rigid_over_internal=rawratio,
                log_S_rigid_over_internal=math.log(r / i),
                body_first_pct=100 * b / t if t > 1e-7 and b >= 0 and math.log(u / r) >= 0 else "",
                body_last_pct=100 * last / t
                if t > 1e-7 and last >= 0 and math.log(i / f) >= 0
                else "",
            )
        )
    assert len(summary) == 42
    with (here / "comparisons.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0])
        w.writeheader()
        w.writerows(summary)

    def summary_key(r):
        return (r["pdb"], r["window"], int(r["cutoff_A"]), r["weighting"])

    ref = {summary_key(r): r for r in read(expected / "comparisons.csv")}
    assert len(ref) == 42
    for r in summary:
        gold = ref.pop(summary_key(r))
        for col in list(r)[4:]:
            if r[col] == "":
                assert gold[col] == ""
            else:
                near(r[col], gold[col])
    assert not ref
    report = dict(
        model_rows=len(new),
        settings=len(summary),
        compared_values=len(errors),
        max_absolute_error=max(errors),
        joint_rows=len(joint),
        joint_values=len(other),
        joint_max_absolute_error=max(other),
        joint_sha=sha(here / "joint.csv"),
        receipt_sha=sha(fresh / "complete.json"),
        comparisons_sha=sha(here / "comparisons.csv"),
    )
    with (here / "verification.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
