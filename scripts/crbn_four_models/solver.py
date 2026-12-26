"""Offline coordinate -> four boundary conditions. No outcome/benchmark tables."""

import os

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "2"
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy import linalg as la, sparse
from scipy.spatial import cKDTree
import scipy

if not __debug__:
    raise RuntimeError("Run without -O; numerical checks are required.")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sym(a):
    return (a + a.T) * 0.5


def solve(a, b):
    return la.cho_solve(
        la.cho_factor(sym(a), lower=True, check_finite=False), b, check_finite=False
    )


def basis(x, full=False):
    v = np.column_stack(
        [np.tile(e, len(x)) for e in np.eye(3)]
        + [np.cross(e, x - x.mean(0)).ravel() for e in np.eye(3)]
    )
    q, r = la.qr(v, mode="full" if full else "economic", check_finite=False)
    assert min(abs(np.diag(r[:6]))) > 1e-8
    return q[:, 6:] if full else q


def blocks(x, n, cut, w):
    p = cKDTree(x).query_pairs(cut, output_type="ndarray")
    v = x[p[:, 1]] - x[p[:, 0]]
    dist = la.norm(v, axis=1)
    assert dist.min() > 1e-6
    v = v / dist[:, None]
    if w == "inverse_square":
        v *= 15 / dist[:, None]
    elif w != "uniform":
        raise ValueError(w)
    cols = (p[:, :, None] * 3 + np.arange(3)).reshape(-1)
    incidence = sparse.csr_matrix(
        (np.column_stack((v, -v)).ravel(), (np.repeat(np.arange(len(p)), 6), cols)),
        shape=(len(p), 3 * len(x)),
    )
    h = (incidence.T @ incidence).tocsc()
    m = 3 * n
    return h[:m, :m].toarray(), h[:m, m:].tocsr(), h[m:, m:].toarray(), len(p)


def metrics(e, u, q):
    nc = len(u)
    h = u.T @ e[:nc, :nc] @ u
    if nc < len(e):
        k = u.T @ e[:nc, nc:]
        h -= k @ solve(e[nc:, nc:], k.T)
    h = sym(h)
    g = solve(h, np.eye(len(q)))
    res = la.norm(h @ g - np.eye(len(q)), ord=np.inf)
    c = q @ g @ q
    m = g.trace() / len(q)
    assert res < 1e-7 and min(c, m) > 0 and np.isfinite([c, m, res]).all()
    return dict(C_close=c, mean_compliance=m, S_close=c / m, inverse_residual=res)


def four(x, n, nc, v, cut, w):
    a, b, d, edges = blocks(x, n, cut, w)
    u = basis(x[:nc], True)
    q = u.T @ v.ravel()
    q /= la.norm(q)
    z = basis(x[n:])
    assert np.max(abs(z.T @ z - np.eye(6))) < 1e-9
    assert np.max(abs(basis(x[:nc]).T @ u)) < 1e-9
    selected = np.unique(b.nonzero()[0])
    b = b[selected, :].toarray()
    ix = np.ix_(selected, selected)
    factor = la.cho_factor(d, lower=True, check_finite=False)
    y = la.cho_solve(factor, np.column_stack([b.T, z]), check_finite=False)
    db, dz = y[:, :-6], y[:, -6:]
    bz = b @ z
    bc = b @ dz
    # Project the relaxed displacement to Z' u_D=0 in the D-energy metric.
    lag = solve(z.T @ dz, bc.T)
    constraint = float(np.max(abs(z.T @ db - (z.T @ dz) @ lag)))
    assert constraint < 1e-8
    full = sym(b @ db)
    internal = full - sym(bc @ lag)
    rigid = sym(bz @ solve(z.T @ d @ z, bz.T))
    result = {}
    for name, release in (
        ("fixed", None),
        ("rigid", rigid),
        ("internal_only", internal),
        ("flexible", full),
    ):
        e = a.copy()
        if release is not None:
            e[ix] -= release
        result[name] = metrics(e, u, q)
    for key in ("C_close", "mean_compliance"):
        for mid in ("rigid", "internal_only"):
            assert (
                result["fixed"][key] <= result[mid][key] + 1e-8
                and result[mid][key] <= result["flexible"][key] + 1e-8
            )
    return result, edges, constraint


def toy():
    rng = np.random.default_rng(901)
    x = rng.normal(size=(15, 3))
    n = 8
    nc = 6
    v = rng.normal(size=3 * nc)
    r = four(x, n, nc, v, 12, "uniform")[0]
    a, b, d, _ = blocks(x, n, 12, "uniform")
    h = np.block([[a, b.toarray()], [b.toarray().T, d]])
    u = basis(x[:nc], True)
    q = u.T @ v
    q /= la.norm(q)
    for mod, z in (
        ("fixed", np.empty((len(d), 0))),
        ("rigid", basis(x[n:])),
        ("internal_only", basis(x[n:], True)),
        ("flexible", np.eye(len(d))),
    ):
        t = la.block_diag(u, np.eye(3 * (n - nc)), z)
        g = solve(t.T @ h @ t, np.eye(t.shape[1]))[: len(q), : len(q)]
        assert np.isclose(r[mod]["C_close"], q @ g @ q, rtol=1e-10) and np.isclose(
            r[mod]["mean_compliance"], g.trace() / len(q), rtol=1e-10
        )
    rot = la.expm(np.array([[0, -0.7, 0.4], [0.7, 0, -0.2], [-0.4, 0.2, 0]]))
    s = four(x @ rot + 3, n, nc, (v.reshape(-1, 3) @ rot).ravel(), 12, "uniform")[0]
    for k in r:
        np.testing.assert_allclose(r[k]["S_close"], s[k]["S_close"], rtol=1e-10)


def main(here):
    toy()
    co = here / "coordinates"
    meta = json.loads((co / "inputs.json").read_text())
    out = here / "fresh"
    out.mkdir(exist_ok=False)
    for pdb, rec in meta["structures"].items():
        path = co / (pdb + ".npz")
        assert sha(path) == rec["sha256"]
        with np.load(path, allow_pickle=False) as a:
            xyz, c, e, v = [a[k] for k in ("xyz", "core", "added", "axis")]
        rows = []
        for window in ("expanded", "original") if pdb == "9SVI" else ("expanded",):
            x = xyz if window == "expanded" else np.vstack([xyz[: len(c)], xyz[len(c) + len(e) :]])
            n = len(c) + (len(e) if window == "expanded" else 0)
            for cut in (15, 13, 18):
                for w in ("uniform", "inverse_square"):
                    state, edges, err = four(x, n, len(c), v, cut, w)
                    for name, m in state.items():
                        rows.append(
                            dict(
                                pdb=pdb,
                                window=window,
                                cutoff_A=cut,
                                weighting=w,
                                model=name,
                                n_core=len(c),
                                n_crbn=n,
                                n_ddb1=len(x) - n,
                                edges=edges,
                                constraint_residual=err,
                                **m,
                            )
                        )
        with (out / (pdb + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(pdb, len(rows), flush=True)
    receipt = dict(
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        models=4,
        settings=42,
        toy="joint nullspace and rotation/translation passed",
        code=sha(Path(__file__)),
        prepared_inputs=sha(co / "inputs.json"),
        outputs={p.name: sha(p) for p in out.glob("*.csv")},
    )
    (out / "complete.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
