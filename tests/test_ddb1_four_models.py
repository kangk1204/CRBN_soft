"""Small tests that do not need the release data."""

import importlib.util
from pathlib import Path
import json
import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[1] / "scripts/crbn_four_models"


def module(name):
    spec = importlib.util.spec_from_file_location("four_" + name, BASE / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_compliance_constraints_against_joint_cartesian_system():
    solve = module("solver")
    direct = module("crosscheck")
    solve.toy()
    rng = np.random.default_rng(723)
    x = rng.normal(size=(22, 3))
    axis = rng.normal(size=24)
    models, nedges, _ = solve.four(x, 13, 8, axis, 15, "uniform")
    for m, count, c, mean, s, res in direct.direct(x, 13, 8, axis):
        expected = [models[m][k] for k in ("C_close", "mean_compliance", "S_close")]
        assert count == nedges and res < 1e-8
        np.testing.assert_allclose([c, mean, s], expected, rtol=1e-9)
    assert not np.isclose(models["rigid"]["S_close"], models["internal_only"]["S_close"])


def test_damaged_input_or_extra_file_aborts(tmp_path):
    runner = module("reproduce")
    (tmp_path / "manifest.json").write_text(json.dumps({"input": "bad"}))
    (tmp_path / "input").write_text("changed")
    with pytest.raises(ValueError, match="Changed file"):
        runner.verify_tree(tmp_path)
    (tmp_path / "extra").write_text("unexpected")
    with pytest.raises(ValueError, match="members"):
        runner.verify_tree(tmp_path)
    check = module("validate")
    with pytest.raises(ValueError):
        check.near(float("nan"), 0)
    with pytest.raises(ValueError):
        check.near(1.001, 1.0)
