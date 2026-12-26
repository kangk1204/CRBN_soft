"""Offline DDB1 comparison from a verified local release directory."""

import argparse
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def verify_tree(bundle):
    checks = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    actual = {
        f.relative_to(bundle).as_posix()
        for f in bundle.rglob("*")
        if f.is_file() and "__pycache__" not in f.parts and f != bundle / "manifest.json"
    }
    if actual != set(checks):
        raise ValueError("Bundle members changed")
    for k, v in checks.items():
        p = bundle / k
        if not p.resolve().is_relative_to(bundle) or p.is_symlink() or digest(p) != v:
            raise ValueError("Changed file: " + k)
    for p in HERE.rglob("*.py"):
        packaged = bundle / "code" / p.relative_to(HERE)
        # A Git checkout can have CRLF endings, the release ships LF.
        if p.read_text(encoding="utf-8") != packaged.read_text(encoding="utf-8"):
            raise ValueError("Use matching code and release versions")
    return len(checks)


def run(script, *args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(script), *map(str, args)], check=True)


def plots(bundle, out):
    import pandas as pd

    art = out / "panels"
    shutil.copytree(bundle / "panels", art)
    shutil.copyfile(
        bundle / "inputs/reference_ensemble_portable.npz",
        art / "inputs/reference_ensemble_portable.npz",
    )
    for f in (HERE / "plot").glob("*.py"):
        shutil.copyfile(f, art / f.name)
    for name in ("make_other_figures", "make_figure1", "make_core_figures"):
        run(art / (name + ".py"))
    files = list((bundle / "expected/panels").glob("*.csv"))
    assert len(files) == 35
    for f in files:
        left = pd.read_csv(f, keep_default_na=False)
        right = pd.read_csv(art / "source_data" / f.name, keep_default_na=False)
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-8, atol=1e-8)
    pngs = {p.name: digest(p) for p in art.glob("*.png")}
    assert set(pngs) == {"Figure" + i + ".png" for i in ("1", "2", "3", "4", "S1", "S2", "S3")}
    return dict(tables=len(files), png_sha256=pngs)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    src = args.bundle.resolve()
    out = args.output.resolve()
    if out.is_relative_to(src):
        raise ValueError("Choose a new directory outside the release")
    count = verify_tree(src)
    out.mkdir(exist_ok=False, parents=True)
    run(HERE / "prepare.py", src / "inputs", out)
    run(HERE / "solver.py", out)
    run(HERE / "crosscheck.py", out)
    run(HERE / "validate.py", out, src / "expected")
    report = plots(src, out)
    report.update(
        files=count,
        manifest=digest(src / "manifest.json"),
        results=digest(out / "verification.json"),
    )
    (out / "complete.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Verified 168 results, 24 direct solves, 35 panel files and 7 plots.")


if __name__ == "__main__":
    main()
