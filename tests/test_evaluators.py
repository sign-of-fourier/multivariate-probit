"""The orthant backends: selection, plumbing, and refusing rather than falling back.

These are wiring tests, not accuracy studies. The compiled ``orthant`` package
decides its tier once, at import, from ``$ORTHANT_KEY`` or ``~/.orthant/key``,
so its tests run in a subprocess with a controlled environment.
"""

import importlib.machinery
import os
import platform
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from multivariate_probit import MultivariateProbit, pattern_prob

SRC = Path(__file__).resolve().parents[1] / "src"
ORTHANT_DIR = SRC / "multivariate_probit" / "orthant"

orthant_built = pytest.mark.skipif(
    not (
        sys.platform.startswith("linux")
        and platform.machine() == "x86_64"
        and any(
            (ORTHANT_DIR / ("_ofree" + suffix)).exists()
            for suffix in importlib.machinery.EXTENSION_SUFFIXES
        )
    ),
    reason="no compiled orthant binary for this interpreter",
)

CORR3 = np.array([[1.0, 0.4, 0.2], [0.4, 1.0, -0.3], [0.2, -0.3, 1.0]])


def _problem(d, n=6, seed=0):
    rng = np.random.default_rng(seed)
    corr = 0.3 * np.ones((d, d)) + 0.7 * np.eye(d)
    return rng.standard_normal((n, d)), rng.integers(0, 2, (n, d)), corr


def test_unknown_evaluator_is_rejected():
    eta, Y, corr = _problem(3)
    with pytest.raises(ValueError, match="evaluator must be one of"):
        pattern_prob(eta, Y, corr, evaluator="mvn")


def test_unknown_evaluator_is_rejected_before_any_fitting():
    X = np.random.default_rng(0).standard_normal((20, 2))
    Y = (X > 0).astype(int)
    with pytest.raises(ValueError, match="evaluator must be one of"):
        MultivariateProbit(evaluator="gh").fit(X, Y)


def test_scipy_agrees_with_quadrature():
    rng = np.random.default_rng(1)
    eta, Y = rng.standard_normal((5, 3)), rng.integers(0, 2, (5, 3))
    quad = pattern_prob(eta, Y, CORR3)
    sp = pattern_prob(eta, Y, CORR3, evaluator="scipy")
    np.testing.assert_allclose(sp, quad, atol=1e-4)


def test_evaluator_reaches_the_joint_queries():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((200, 2))
    Y = (X + rng.standard_normal((200, 2)) > 0).astype(int)
    model = MultivariateProbit(cv=None, evaluator="scipy").fit(X, Y)
    assert model.get_params()["evaluator"] == "scipy"
    proba = model.predict_proba(X[:4])
    assert proba.evaluator == "scipy"
    model.set_params(evaluator="quadrature")
    reference = model.predict_proba(X[:4])
    np.testing.assert_allclose(proba.all(), reference.all(), atol=1e-4)
    np.testing.assert_allclose(proba.joint([1, 0]), reference.joint([1, 0]), atol=1e-4)


def _run_orthant(script, key=None, tmp_path=None):
    env = {k: v for k, v in os.environ.items() if k != "ORTHANT_KEY"}
    env["HOME"] = str(tmp_path)  # hides any ~/.orthant/key
    env["PYTHONPATH"] = str(SRC)
    if key is not None:
        env["ORTHANT_KEY"] = key
    prelude = textwrap.dedent(
        """
        import numpy as np
        from multivariate_probit import pattern_prob
        rng = np.random.default_rng(0)
        def problem(d):
            corr = 0.3 * np.ones((d, d)) + 0.7 * np.eye(d)
            return rng.standard_normal((6, d)), rng.integers(0, 2, (6, d)), corr
        """
    )
    return subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@orthant_built
def test_orthant_without_key_runs_at_low_resolution_up_to_three(tmp_path):
    out = _run_orthant(
        """
        eta, Y, corr = problem(3)
        got = pattern_prob(eta, Y, corr, evaluator="orthant", resolution="low")
        ref = pattern_prob(eta, Y, corr)
        assert np.all((got >= 0) & (got <= 1))
        assert np.abs(got - ref).max() < 1e-2, np.abs(got - ref).max()
        """,
        tmp_path=tmp_path,
    )
    assert out.returncode == 0, out.stderr


@orthant_built
@pytest.mark.parametrize(
    "d, resolution, message",
    [(4, "low", "n=4 requires a license"), (3, "high", "resolution='high' requires a license"),
     (3, "surgical", "resolution='surgical' requires a license")],
)
def test_orthant_without_key_refuses_rather_than_falling_back(tmp_path, d, resolution, message):
    out = _run_orthant(
        f"""
        eta, Y, corr = problem({d})
        try:
            pattern_prob(eta, Y, corr, evaluator="orthant", resolution={resolution!r})
        except ValueError as exc:
            print(exc)
        else:
            raise SystemExit("no error")
        """,
        tmp_path=tmp_path,
    )
    assert out.returncode == 0, out.stderr
    assert "evaluator='orthant'" in out.stdout
    assert message in out.stdout


@orthant_built
@pytest.mark.skipif(not os.environ.get("ORTHANT_KEY"), reason="needs $ORTHANT_KEY")
def test_orthant_with_key_runs_above_three(tmp_path):
    out = _run_orthant(
        """
        from multivariate_probit import orthant
        assert orthant.tier == "paid", orthant.tier
        eta, Y, corr = problem(5)
        got = pattern_prob(eta, Y, corr, evaluator="orthant")
        ref = pattern_prob(eta, Y, corr)
        assert np.abs(got - ref).max() < 1e-2, np.abs(got - ref).max()
        """,
        key=os.environ["ORTHANT_KEY"],
        tmp_path=tmp_path,
    )
    assert out.returncode == 0, out.stderr


@orthant_built
def test_orthant_activate_rejects_a_wrong_key_and_stays_free(tmp_path):
    out = _run_orthant(
        """
        from multivariate_probit import orthant
        assert orthant.tier == "free"
        try:
            orthant.activate("not-a-key")
        except ValueError as exc:
            print(exc)
        else:
            raise SystemExit("no error")
        assert orthant.tier == "free"
        eta, Y, corr = problem(3)
        pattern_prob(eta, Y, corr, evaluator="orthant", resolution="low")
        """,
        tmp_path=tmp_path,
    )
    assert out.returncode == 0, out.stderr
    assert "key not accepted" in out.stdout
    assert out.stderr.count("FREE mode") == 1  # the notice comes once, at first use


@orthant_built
@pytest.mark.skipif(not os.environ.get("ORTHANT_KEY"), reason="needs $ORTHANT_KEY")
def test_orthant_activate_after_import_without_environment(tmp_path):
    out = _run_orthant(
        f"""
        from multivariate_probit import orthant
        assert orthant.tier == "free"
        assert orthant.activate({os.environ["ORTHANT_KEY"]!r}) == "paid"
        eta, Y, corr = problem(5)
        got = pattern_prob(eta, Y, corr, evaluator="orthant", resolution="highest")
        ref = pattern_prob(eta, Y, corr)
        assert np.abs(got - ref).max() < 1e-2, np.abs(got - ref).max()
        """,
        tmp_path=tmp_path,
    )
    assert out.returncode == 0, out.stderr
    assert "FREE mode" not in out.stderr


@orthant_built
def test_orthant_loads_an_extension_from_memory():
    # The paid binary is loaded from bytes. Where os.memfd_create exists the
    # path has no .so suffix, which once left the spec without a loader.
    from multivariate_probit.orthant import _import_extension, _tag

    with open(ORTHANT_DIR / f"_ofree.{_tag()}.so", "rb") as f:
        mod = _import_extension(f.read(), "_ofree")
    assert callable(mod.cdf)


@orthant_built
@pytest.mark.skipif(not os.environ.get("ORTHANT_KEY"), reason="needs $ORTHANT_KEY")
def test_orthant_surgical_with_key(tmp_path):
    out = _run_orthant(
        """
        eta, Y, corr = problem(5)
        corr[:2, :2] = 0.8
        np.fill_diagonal(corr, 1.0)
        got = pattern_prob(eta, Y, corr, evaluator="orthant", resolution="surgical")
        ref = pattern_prob(eta, Y, corr)
        assert np.abs(got - ref).max() < 2e-3, np.abs(got - ref).max()
        """,
        key=os.environ["ORTHANT_KEY"],
        tmp_path=tmp_path,
    )
    assert out.returncode == 0, out.stderr


@orthant_built
@pytest.mark.skipif(not os.environ.get("ORTHANT_KEY"), reason="needs $ORTHANT_KEY")
def test_orthant_tiny_probabilities_stay_positive(tmp_path):
    # Grouped choice orthants with the chosen alternative fixed: some true P ~1e-6, where the engine
    # returned exactly 0 before 0.3.6. Those rows now come back from resolution="ovus".
    out = _run_orthant(
        """
        from multivariate_probit import orthant
        g = np.random.default_rng(68); d = 16; J = d + 1
        D = np.hstack([np.ones((d, 1)), -np.eye(d)])
        up, cov = np.empty((300, d)), np.empty((300, d, d))
        for i in range(300):
            lv = [g.integers(0, m, J) for m in (4, 4, 2)]
            Om = 0.25 * np.eye(J) + sum(w * (l[:, None] == l[None, :]) for w, l in zip((0.40, 0.20, 0.15), lv))
            v = g.standard_normal(J)
            up[i], cov[i] = v[0] - v[1:], D @ Om @ D.T
        ov = orthant.cdf(up, cov, resolution="ovus")
        for r in ("high", "highest"):
            p = orthant.cdf(up, cov, resolution=r)
            assert (p > 0).all(), (r, (p <= 0).sum())
            assert (p == ov).sum() >= 1, r
        """,
        key=os.environ["ORTHANT_KEY"],
        tmp_path=tmp_path,
    )
    assert out.returncode == 0, out.stderr


@orthant_built
@pytest.mark.skipif(not os.environ.get("ORTHANT_KEY"), reason="needs $ORTHANT_KEY")
def test_orthant_cdf_grad_matches_cdf_and_finite_differences(tmp_path):
    out = _run_orthant(
        """
        from multivariate_probit import orthant
        g = np.random.default_rng(7); d = 8
        L = g.standard_normal((4, d, 3)) * 0.6
        cov = L @ L.transpose(0, 2, 1) + np.eye(d)
        up = g.normal(0.5, 1.0, (4, d))
        for r in ("low", "high", "highest"):
            P, gu, gc, ana = orthant.cdf_grad(up, cov, resolution=r)
            np.testing.assert_allclose(P, orthant.cdf(up, cov, resolution=r), rtol=1e-12, atol=1e-15)
            assert ana.all() and gu.shape == (4, d) and gc.shape == (4, d, d)
            h = 1e-6
            for i, j in ((0, 0), (1, 3)):
                E = np.zeros((d, d)); E[i, j] = E[j, i] = h
                fd = (orthant.cdf(up, cov + E, resolution=r) - orthant.cdf(up, cov - E, resolution=r)) / (2 * h)
                np.testing.assert_allclose(gc[:, i, j] * (1 if i == j else 2), fd, rtol=1e-5, atol=1e-9)
            e = np.zeros(d); e[2] = h
            fd = (orthant.cdf(up + e, cov, resolution=r) - orthant.cdf(up - e, cov, resolution=r)) / (2 * h)
            np.testing.assert_allclose(gu[:, 2], fd, rtol=1e-5, atol=1e-9)
        """,
        key=os.environ["ORTHANT_KEY"],
        tmp_path=tmp_path,
    )
    assert out.returncode == 0, out.stderr


@orthant_built
def test_orthant_cdf_grad_needs_a_key(tmp_path):
    out = _run_orthant(
        """
        from multivariate_probit import orthant
        try:
            orthant.cdf_grad(np.zeros(2), np.eye(2))
        except ValueError as e:
            assert "license" in str(e)
        else:
            raise AssertionError("cdf_grad ran without a key")
        """,
        tmp_path=tmp_path,
    )
    assert out.returncode == 0, out.stderr
