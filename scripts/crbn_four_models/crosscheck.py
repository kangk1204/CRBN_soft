"""Independent primary-condition check: assemble individual Cartesian springs,
then solve the full system with explicit equality constraints (Lagrange multipliers).
No use of the reduced Hessian or rigid-basis routines in solver.py.
"""

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"
from pathlib import Path
import csv
import sys
import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist


def frame(x):
    a, b, c = (x - np.mean(x, axis=0)).T
    z = np.zeros_like(a)
    spins = np.stack(
        [np.stack(v, axis=1).reshape(-1) for v in ((z, -c, b), (c, z, -a), (-b, a, z))], axis=1
    )
    rigid = np.column_stack([np.tile(np.eye(3), (len(x), 1)), spins])
    return rigid / np.linalg.norm(rigid, axis=0)


def direct(x, n, core, axis):
    # Select contacts independently, compute blocks directly, not via incidence.
    distances = cdist(x, x)
    i, j = np.nonzero(np.triu(distances <= 15, k=1))
    unit = (x[i] - x[j]) / distances[i, j, None]
    block = unit[:, :, None] * unit[:, None, :]
    mat = np.zeros((len(x), 3, len(x), 3))
    mat[i, :, j, :] = -block
    mat[j, :, i, :] = -block
    ix = np.arange(len(x))
    mat[ix, :, ix, :] = -mat.sum(axis=2)
    h = mat.reshape(3 * len(x), -1)
    k = 3 * core
    m = 3 * n
    partner = frame(x[n:])
    cr = frame(x[:core])
    q = axis.ravel() - cr @ np.linalg.lstsq(cr, axis.ravel(), rcond=None)[0]
    q /= np.linalg.norm(q)
    for model in ("fixed", "rigid", "internal_only", "flexible"):
        if model == "fixed":
            system = h[:m, :m]
        elif model == "rigid":
            rhs = h[:m, m:] @ partner
            system = np.block([[h[:m, :m], rhs], [rhs.T, partner.T @ h[m:, m:] @ partner]])
        else:
            system = h
        nvar = len(system)
        constraints = np.zeros((nvar, 12 if model == "internal_only" else 6))
        constraints[:k, :6] = cr
        if model == "internal_only":
            constraints[m:, 6:] = partner
        dims = constraints.shape[1]
        lhs = np.block([[system, constraints], [constraints.T, np.zeros((dims, dims))]])
        forces = np.zeros((nvar + dims, k))
        forces[:k] = np.eye(k)
        response = linalg.solve(lhs, forces, assume_a="sym")
        residual = float(np.max(np.abs(lhs @ response - forces)))
        if residual > 1e-7:
            raise ArithmeticError("joint residual")
        g = response[:k]
        c = q @ g @ q
        mean = np.trace(g) / (k - 6)
        yield model, len(i), c, mean, c / mean, residual


def main(work):
    with (work / "joint.csv").open("x", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["pdb", "model", "edges", "C_close", "mean_compliance", "S_close", "residual"])
        for p in sorted((work / "coordinates").glob("*.npz")):
            with np.load(p, allow_pickle=False) as data:
                k = len(data["core"])
                n = k + len(data["added"])
                for row in direct(data["xyz"], n, k, data["axis"]):
                    w.writerow([p.stem, *row])
                    stream.flush()
                print("Direct solve:", p.stem, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
