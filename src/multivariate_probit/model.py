"""The estimator: a multivariate probit fitted by IFM, or by full ML on a GPU service."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
from scipy.stats import norm

from . import _remote
from ._corr import is_positive_definite
from ._mvn import EVALUATORS, pattern_prob
from .ifm import joint_correlation, pair_log_likelihood, pairwise_correlation
from .inner import ProbitCalibrated, as_inner
from .linear import ProbitRegressor
from .results import MultivariateProbitProba

__all__ = ["MultivariateProbit"]

_LL_EPS = 1e-12

FITTERS = ("ifm", "modal")

# Slopes outside this band warn. Deliberately loose: the clinical literature
# often flags below 0.8, which is noisier than is useful for a warning that
# cannot be turned off per-outcome.
_CALIBRATION_BAND = (0.5, 2.0)


def _kfold_indices(n, n_splits, rng):
    idx = np.arange(n)
    rng.shuffle(idx)
    for fold in np.array_split(idx, n_splits):
        mask = np.zeros(n, dtype=bool)
        mask[fold] = True
        yield ~mask, mask


def _calibration_slope(eta, y):
    """Intercept and slope of a probit of ``y`` on a single index ``eta``.

    This is the *calibration slope* of prognostic-model validation (Cox): 1.0
    means the index carries exactly the information its own scale claims.
    Returns ``(nan, nan)`` for a degenerate input -- a constant or non-finite
    index, or a single-class outcome -- where the slope is not identified.
    """
    eta = np.asarray(eta, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if not np.all(np.isfinite(eta)) or np.ptp(eta) == 0.0:
        return np.nan, np.nan
    if np.unique(y).size < 2:
        return np.nan, np.nan
    fit = ProbitRegressor(fit_intercept=True).fit(eta[:, None], y)
    return float(fit.intercept_), float(fit.coef_[0])


def _require_positive_definite(corr):
    """Reject a correlation matrix that would silently corrupt joint queries.

    Only reachable with ``project_correlation=False``: pairwise estimates are
    fitted one pair at a time and need not be jointly coherent. An indefinite
    matrix makes ``sample`` fail at the Cholesky and -- worse -- makes
    ``joint_proba`` / ``.all()`` / ``.any()`` return numbers that are not
    probabilities of anything, with no error at all.
    """
    if not is_positive_definite(corr):
        raise ValueError(
            "the fitted correlation matrix is not positive definite (smallest "
            f"eigenvalue {np.linalg.eigvalsh(corr).min():.4g}). Pairwise estimates "
            "are fitted independently and need not be jointly coherent, so this is "
            "expected with project_correlation=False. Set project_correlation=True "
            "to project onto the nearest valid correlation matrix, or call "
            "pairwise_correlation(..., project=False) directly if you want the raw "
            "estimates for inspection."
        )
    return corr


def _supports_sample_weight(estimator):
    # The wrapper always accepts weights; whether they mean anything depends on
    # what it wraps.
    if isinstance(estimator, ProbitCalibrated):
        estimator = estimator.estimator
    try:
        return "sample_weight" in inspect.signature(estimator.fit).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        return False


class MultivariateProbit:
    """Multivariate probit for correlated binary outcomes, fitted by IFM.

    The model is a Gaussian squashing function wrapped around an arbitrary
    inner model. For outcome ``j``::

        Y_j = 1[eta_j(x) + e_j > 0],    e ~ N(0, R)

    where ``eta_j`` is any real-valued function of the features -- linear by
    default, a gradient-boosted ensemble if you ask for one -- and ``R`` is a
    correlation matrix carrying the dependence between outcomes. Marginally,
    ``P(Y_j = 1 | x) = Phi(eta_j(x))``.

    Fitting is two-stage IFM (Inference Functions for Margins):

    1. Fit each margin independently, ignoring the other outcomes. The fitted
       margins are cross-fitted (out-of-fold) so that stage two never sees an
       in-sample, over-confident prediction.
    2. Hold the margins fixed and estimate ``R`` by maximum likelihood --
       either the full d-variate orthant likelihood (``dependence="joint"``)
       or the sum of bivariate ones (``dependence="pairwise"``).

    IFM was chosen over full joint MLE (FIML) and over a direct joint
    classifier: it leaves the inner model a black box, and its cost advantage
    over FIML widens with the number of outcomes, since the orthant probability
    IFM pays for once is paid by FIML on every boosting round of every margin.

    See ``docs/ifm.md`` for the derivation and the trade-offs.

    ``fitter="modal"`` is the alternative: full-information maximum likelihood,
    every margin and ``R`` estimated jointly, on a hosted GPU service. It is
    limited to linear margins, sends X, Y and the weights to the service, and
    returns standard errors. See ``docs/fiml.md``.

    Parameters
    ----------
    inner : str, estimator, callable or list, default="linear"
        The inner model. A preset name (``"linear"``, ``"xgboost"``, ``"rf"``),
        an unfitted estimator instance, a factory, or a list of length ``d``
        giving a different inner model per outcome. Instances are deep-copied,
        so one instance can safely seed every margin.
    inner_params : dict, optional
        Keyword arguments forwarded to the preset factory. Ignored when
        ``inner`` is already an instance.
    dependence : {"joint", "pairwise"}, default="joint"
        How stage two estimates ``R``. ``"joint"`` maximises the full
        d-variate likelihood -- exact, and the default. ``"pairwise"``
        maximises each pair's bivariate likelihood separately (a composite
        likelihood): consistent, far cheaper, and the practical choice once
        ``d`` is large enough that orthant integration bites.
    cv : int or None, default=5
        Number of folds used to cross-fit the latent indices that stage two
        consumes. In-sample indices from a flexible learner have already
        absorbed part of the noise, which attenuates the estimated
        correlations toward zero. ``None`` skips cross-fitting -- reasonable
        for the linear default, risky for anything that can overfit.
    evaluator : {"quadrature", "scipy", "orthant", "ghk"}, default="quadrature"
        Backend for the orthant probabilities behind ``dependence="joint"``
        and every joint query. The speed/accuracy trade-off is the caller's:

        - ``"quadrature"``: Genz's recursive conditioning with a fixed
          Gauss-Legendre rule. Deterministic and accurate; cost grows as
          ``n_quad ** (d - 2)``.
        - ``"scipy"``: ``scipy.stats.multivariate_normal.cdf``, randomised
          quasi-Monte Carlo, one row at a time. Slow per row and not
          deterministic, but reaches any ``d``.
        - ``"orthant"``: the optional compiled package (CPython 3.11/3.12, x86-64
          Linux; ``pip install multivariate-probit[orthant]``). Without a key
          it accepts ``d <= 3`` and ``resolution="low"`` only; outside that,
          and on any platform it was not built for, it raises.
        - ``"ghk"``: the GHK simulator with ``n_draws`` fixed scrambled Sobol
          draws per row. Deterministic, vectorised and free (no key), any
          ``d``; error falls with ``n_draws``. Not available in 0.3.2 and
          earlier.

        Results are clipped to [0, 1]. No backend ever falls back to another.
        Within ``"orthant"``, rows its engine puts at or below 0 (deep tail,
        true probability around 1e-6) are recomputed at ``resolution="ovus"``,
        so a positive probability stays positive and its log finite (from
        0.3.6; before, such rows returned exactly 0).
        ``dependence="pairwise"`` needs only bivariate probabilities, which
        are always computed in closed form, so it ignores this setting.
    n_quad : int, default=24
        Gauss-Legendre order for ``evaluator="quadrature"``. Lower it if
        fitting with many outcomes gets slow.
    resolution : {"high", "highest", "surgical", "smooth", "low", "ovus"}, default="high"
        Passed to ``evaluator="orthant"``; ignored otherwise. ``"highest"``
        is the most accurate setting, at about 2-3 times the time of
        ``"high"``: in docs/benchmarks.md its median error is under 0.00005 on
        an equicorrelated covariance (``"high"``: up to 0.0001) and
        0.0001-0.0031 on a near-singular one (``"high"``: 0.0006-0.0061).
        ``"smooth"`` costs the same as ``"highest"`` and is continuous in the
        parameters (no threshold where the method changes, near-duplicates
        included), for gradient-based fitting; it is not uniformly more
        accurate than ``"high"``. ``"surgical"`` is the accurate setting for
        small problems (up to about 10 outcomes), for likelihoods where small
        errors add up over many rows: on grouped covariances at d = 6 its median
        error is about 0.00002 against about 0.0003 for ``"highest"``, with no
        systematic lean, at about 5-10 times the cost of ``"highest"``; its
        cost grows with d squared, so above about 10 ``"highest"`` is the
        better trade. ``"low"`` is the cheapest. ``"ovus"`` is
        Bhat's (2018) OVUS approximation (the one inside MACML), same values
        as pybhatlib's ``mvncd(method="ovus")``, for side-by-side
        comparison. ``"highest"`` and ``"smooth"`` are not available in 0.3.0
        and earlier, ``"ovus"`` not before 0.3.4, ``"surgical"`` not before
        0.3.5.
    optimizer : str, default="Nelder-Mead"
        Passed to ``scipy.optimize.minimize`` for ``dependence="joint"``.
        Derivative-free by design: the orthant likelihood has no convenient
        closed-form gradient here.
    project_correlation : bool, default=True
        Project a pairwise estimate onto the nearest positive-definite
        correlation matrix (pairwise fits need not be jointly coherent).
    random_state : int or Generator, optional
        Controls the cross-fitting split and :meth:`sample`. With
        ``fitter="modal"``, an int also seeds the Sobol draws (otherwise 0, so
        remote fits are reproducible by default).
    fitter : {"ifm", "modal"}, default="ifm"
        ``"ifm"`` is the two-stage fit described above, run locally.
        ``"modal"`` is full maximum likelihood on the hosted GPU service:
        linear margins only (``inner="linear"``; ``inner_params`` may set
        ``alpha``), ``R`` and every margin fitted jointly by a GHK simulated
        likelihood with fixed scrambled Sobol draws. ``dependence``, ``cv``,
        ``optimizer`` and ``project_correlation`` do not apply to it. X, Y and
        ``sample_weight`` are uploaded; only parameters come back, and every
        prediction afterwards runs locally on ``evaluator``.
    n_draws : int, default=512
        Sobol draws per row for ``fitter="modal"`` and ``evaluator="ghk"``;
        ignored otherwise. Powers of 2 keep the Sobol set balanced.

    Attributes
    ----------
    inner_models_ : list
        The fitted margins, one per outcome.
    correlation_ : ndarray of shape (d, d)
    eta_ : ndarray of shape (n, d)
        The (cross-fitted) latent indices stage two was fitted on.
    calibration_ : ndarray of shape (d, 2)
        Intercept and slope of a probit of each outcome on its own fitted
        index: the Cox calibration slope, a scale check on the margins stage
        two consumed. A slope near 1 is expected. It is deliberately simple
        and is not a calibration assessment -- a slope of 1 rules out a
        first-order scale error and nothing more, and a departure from 1 has
        several possible causes (miscalibrated probabilities, a noisy index,
        or an index scored on its own training rows). For an actual
        assessment of a classifier's probabilities use a reliability curve;
        for repair, calibrate the classifier before handing it over. A slope
        near 1 does *not* license trusting Sigma, which is blind to omitted
        signal by construction -- see ``docs/limitations.md``. ``nan`` where
        the slope is not identified. Computed unweighted, ignoring
        ``sample_weight``.
    nll_ : float
        Negative log-likelihood at the end of the dependence fit (for
        ``fitter="modal"``, the simulated joint negative log-likelihood).
    stderr_, stderr_robust_ : dict, ``fitter="modal"`` only
        Standard errors keyed ``"coef"`` (d, n_features), ``"intercept"`` (d,)
        and ``"correlation"`` (d, d), from the inverse Hessian and from the
        sandwich (robust; the one to use with ``sample_weight``).
    cov_params_, cov_params_robust_ : ndarray, ``fitter="modal"`` only
        The matching covariance matrices, in the order of ``param_names_``.
    param_names_ : list of str, ``fitter="modal"`` only
    fit_result_ : dict, ``fitter="modal"`` only
        ``n_iter``, ``converged``, ``grad_max``, ``n_draws``, ``seed``.
    n_outcomes_ : int
    n_features_in_ : int
    """

    def __init__(
        self,
        inner="linear",
        inner_params=None,
        dependence="joint",
        cv=5,
        n_quad=24,
        optimizer="Nelder-Mead",
        project_correlation=True,
        random_state=None,
        evaluator="quadrature",
        resolution="high",
        fitter="ifm",
        n_draws=512,
    ):
        self.inner = inner
        self.inner_params = inner_params
        self.dependence = dependence
        self.cv = cv
        self.evaluator = evaluator
        self.n_quad = n_quad
        self.resolution = resolution
        self.optimizer = optimizer
        self.project_correlation = project_correlation
        self.random_state = random_state
        self.fitter = fitter
        self.n_draws = n_draws

    # ------------------------------------------------------------------ fit

    def fit(self, X, Y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        Y = np.asarray(Y)
        if Y.ndim == 1:
            Y = Y[:, None]
        if Y.shape[0] != X.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but Y has {Y.shape[0]}")
        if not np.isin(np.unique(Y), (0, 1)).all():
            raise ValueError("Y must contain only 0/1 values")
        if self.evaluator not in EVALUATORS:
            raise ValueError(f"evaluator must be one of {EVALUATORS}; got {self.evaluator!r}")
        if self.fitter not in FITTERS:
            raise ValueError(f"fitter must be one of {FITTERS}; got {self.fitter!r}")
        Y = Y.astype(float)

        n, d = Y.shape
        self.n_features_in_ = X.shape[1]
        self.n_outcomes_ = d
        if self.fitter == "modal":
            return self._fit_modal(X, Y, sample_weight)
        rng = np.random.default_rng(self.random_state)
        params = dict(self.inner_params or {})

        specs = self.inner if isinstance(self.inner, (list, tuple)) else [self.inner] * d
        if len(specs) != d:
            raise ValueError(f"inner has length {len(specs)} but Y has {d} columns")

        # ---- stage 1: independent margins
        self.inner_models_ = []
        for j, spec in enumerate(specs):
            model = as_inner(spec, **params)
            self._fit_margin(model, X, Y[:, j], sample_weight)
            self.inner_models_.append(model)

        # ---- latent indices for stage 2
        if self.cv is None:
            eta = self.decision_function(X)
        else:
            eta = self._oof_decision_function(X, Y, specs, params, sample_weight, rng)
        self.eta_ = eta
        self.calibration_ = self._calibrate(eta, Y)

        # ---- stage 2: dependence
        if self.dependence == "joint":
            self.correlation_, self.optimize_result_ = joint_correlation(
                eta,
                Y,
                weights=sample_weight,
                n_quad=self.n_quad,
                optimizer=self.optimizer,
                evaluator=self.evaluator,
                resolution=self.resolution,
                n_draws=self.n_draws,
            )
            self.nll_ = None if self.optimize_result_ is None else float(self.optimize_result_.fun)
        elif self.dependence == "pairwise":
            self.correlation_ = pairwise_correlation(
                eta, Y, weights=sample_weight, project=self.project_correlation
            )
            self.optimize_result_ = None
            # For the composite fit, report the objective that was actually
            # optimised: the summed pairwise log-likelihood, not the joint one.
            self.nll_ = -sum(
                pair_log_likelihood(
                    self.correlation_[j, k], eta[:, j], eta[:, k], Y[:, j], Y[:, k], sample_weight
                )
                for j in range(d)
                for k in range(j + 1, d)
            )
        else:
            raise ValueError(
                f"dependence must be 'joint' or 'pairwise'; got {self.dependence!r}"
            )

        _require_positive_definite(self.correlation_)
        return self

    def _fit_modal(self, X, Y, sample_weight):
        if not (isinstance(self.inner, str) and self.inner == "linear"):
            raise ValueError(
                'fitter="modal" fits linear margins only; use inner="linear" '
                '(or fitter="ifm" for other inner models)'
            )
        params = dict(self.inner_params or {})
        alpha = float(params.pop("alpha", 1e-6))
        if params.pop("fit_intercept", True) is not True or params:
            raise ValueError(
                'fitter="modal" accepts only inner_params={"alpha": ...}; '
                "the intercept is always fitted"
            )
        if isinstance(self.random_state, (int, np.integer)):
            seed = int(self.random_state)
        else:
            seed = 0
        out = _remote.fit_remote(
            X, Y, sample_weight, n_draws=int(self.n_draws), seed=seed, alpha=alpha, se=True
        )

        n, d = Y.shape
        p = X.shape[1]
        coef = np.asarray(out["coef"], dtype=float).reshape(d, p)
        intercept = np.asarray(out["intercept"], dtype=float).reshape(d)
        self.inner_models_ = []
        for j in range(d):
            model = ProbitRegressor(alpha=alpha)
            model.coef_ = coef[j].copy()
            model.intercept_ = float(intercept[j])
            model.classes_ = np.array([0, 1])
            model.n_iter_ = int(out["n_iter"])
            self.inner_models_.append(model)
        corr = np.asarray(out["corr"], dtype=float).reshape(d, d)
        self.correlation_ = (corr + corr.T) / 2.0
        np.fill_diagonal(self.correlation_, 1.0)
        self.nll_ = float(out["nll"])
        self.optimize_result_ = None
        self.fit_result_ = {
            "n_iter": int(out["n_iter"]),
            "converged": bool(out["converged"]),
            "grad_max": float(out["grad_max"]),
            "n_draws": int(out["n_draws"]),
            "seed": int(out["seed"]),
        }

        iu = np.triu_indices(d, 1)
        self.param_names_ = (
            [f"coef[{j},{k}]" for j in range(d) for k in range(p)]
            + [f"intercept[{j}]" for j in range(d)]
            + [f"rho[{j},{k}]" for j, k in zip(*iu)]
        )

        def unpack(se):
            se = np.asarray(se, dtype=float)
            rho = np.zeros((d, d))
            rho[iu] = se[d * p + d :]
            return {
                "coef": se[: d * p].reshape(d, p),
                "intercept": se[d * p : d * p + d],
                "correlation": rho + rho.T,
            }

        self.stderr_ = unpack(out["se_hessian"])
        self.stderr_robust_ = unpack(out["se_sandwich"])
        self.cov_params_ = np.asarray(out["cov_hessian"], dtype=float)
        self.cov_params_robust_ = np.asarray(out["cov_sandwich"], dtype=float)

        if not self.fit_result_["converged"]:
            warnings.warn(
                f"the remote fit stopped at its iteration limit "
                f"(max |gradient| {self.fit_result_['grad_max']:.2e}); the estimates "
                "may not be at the optimum",
                UserWarning,
                stacklevel=3,
            )
        self.eta_ = self.decision_function(X)
        self.calibration_ = self._calibrate(self.eta_, Y)
        _require_positive_definite(self.correlation_)
        return self

    def _calibrate(self, eta, Y):
        calibration = np.array(
            [_calibration_slope(eta[:, j], Y[:, j]) for j in range(Y.shape[1])],
            dtype=float,
        ).reshape(-1, 2)

        lo, hi = _CALIBRATION_BAND
        slopes = calibration[:, 1]
        off = np.flatnonzero(np.isfinite(slopes) & ((slopes < lo) | (slopes > hi)))
        if off.size:
            detail = ", ".join(f"outcome {j} slope {slopes[j]:.2f}" for j in off)
            warnings.warn(
                f"margin calibration slope outside [{lo}, {hi}] ({detail}); a "
                "slope near 1 is expected. This is the Cox calibration slope, a "
                "deliberately simple scale check on the fitted indices -- not a "
                "full calibration assessment, and not a sign the fit is invalid. "
                "It suggests the margins' probabilities may be worth calibrating "
                "(scikit-learn's CalibratedClassifierCV, for instance) before "
                "reading correlation_ closely, since stage two has no free "
                "parameter but the correlation to absorb margin error with. A "
                "slope far above 1 usually means the index was scored on rows it "
                "was fitted on, which cv= addresses. See calibration_ and "
                "docs/limitations.md.",
                UserWarning,
                stacklevel=3,
            )
        return calibration

    def _fit_margin(self, model, X, y, sample_weight):
        if sample_weight is None:
            model.fit(X, y)
        elif _supports_sample_weight(model):
            model.fit(X, y, sample_weight=sample_weight)
        else:
            warnings.warn(
                f"{model!r} does not accept sample_weight, so this margin is fitted "
                "unweighted; the correlation stage still uses the weights.",
                stacklevel=3,
            )
            model.fit(X, y)
        return model

    def _oof_decision_function(self, X, Y, specs, params, sample_weight, rng):
        n, d = Y.shape
        n_splits = int(self.cv)
        if not 2 <= n_splits <= n:
            raise ValueError(f"cv must be between 2 and n_samples ({n}); got {self.cv}")

        eta = np.empty((n, d))
        for train, test in _kfold_indices(n, n_splits, rng):
            weight = None if sample_weight is None else np.asarray(sample_weight)[train]
            for j, spec in enumerate(specs):
                fold_model = as_inner(spec, **params)
                self._fit_margin(fold_model, X[train], Y[train, j], weight)
                eta[test, j] = fold_model.latent(X[test])
        return eta

    # ------------------------------------------------------------- predict

    def _check_fitted(self):
        if not hasattr(self, "inner_models_"):
            raise RuntimeError("this MultivariateProbit is not fitted yet; call fit first")

    def _check_X(self, X):
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features but the model was fitted with {self.n_features_in_}"
            )
        return X

    def decision_function(self, X):
        """Latent indices ``eta``, shape (n, d), on (-inf, inf)."""
        X = self._check_X(X)
        return np.column_stack([m.latent(X) for m in self.inner_models_])

    def transform(self, X):
        """Alias of :meth:`decision_function`: features to latent scores."""
        return self.decision_function(X)

    def fit_transform(self, X, Y, **fit_params):
        return self.fit(X, Y, **fit_params).transform(X)

    def predict_proba(self, X):
        """Marginal probabilities, plus joint queries.

        Returns a :class:`~multivariate_probit.results.MultivariateProbitProba`,
        which behaves like the ``(n, d)`` array of marginal probabilities and
        also answers ``.joint(pattern)``, ``.all()``, ``.any()`` and
        ``.none()``.
        """
        return MultivariateProbitProba(
            self.decision_function(X),
            self.correlation_,
            n_quad=self.n_quad,
            evaluator=self.evaluator,
            resolution=self.resolution,
            n_draws=self.n_draws,
        )

    def predict_marginal_proba(self, X):
        """Marginal probabilities ``P(Y_j = 1 | x)`` as a plain (n, d) array."""
        return norm.cdf(self.decision_function(X))

    def predict(self, X, threshold=0.5):
        """Per-outcome 0/1 predictions at a marginal threshold, shape (n, d).

        For a joint decision -- thresholding ``P(all outcomes = 1)``, say --
        use ``predict_proba(X).all()`` / ``.any()`` / ``.joint(...)``.
        """
        return (self.predict_marginal_proba(X) >= threshold).astype(int)

    def joint_proba(self, X, Y):
        """``P(Y = y | x)`` for the given outcome pattern(s), shape (n,).

        ``Y`` may be one pattern of length ``d`` (broadcast over all rows) or an
        array of shape (n, d).
        """
        eta = self.decision_function(X)
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y[None, :]
        return pattern_prob(
            eta,
            Y,
            self.correlation_,
            n_quad=self.n_quad,
            evaluator=self.evaluator,
            resolution=self.resolution,
            n_draws=self.n_draws,
        )

    def joint_log_proba(self, X, Y):
        return np.log(np.clip(self.joint_proba(X, Y), _LL_EPS, None))

    def score(self, X, Y, sample_weight=None):
        """Mean joint log-likelihood -- higher is better."""
        ll = self.joint_log_proba(X, Y)
        if sample_weight is None:
            return float(np.mean(ll))
        w = np.asarray(sample_weight, dtype=float)
        return float(np.sum(w * ll) / np.sum(w))

    def sample(self, X, n_samples=1, random_state=None):
        """Draw outcome patterns from the fitted model.

        Returns shape (n, d) when ``n_samples == 1``, else (n_samples, n, d).
        """
        X = self._check_X(X)
        eta = self.decision_function(X)
        rng = np.random.default_rng(self.random_state if random_state is None else random_state)
        chol = np.linalg.cholesky(self.correlation_)
        n, d = eta.shape
        noise = rng.standard_normal((n_samples, n, d)) @ chol.T
        draws = (eta[None, :, :] + noise > 0).astype(int)
        return draws[0] if n_samples == 1 else draws

    # -------------------------------------------------------------- params

    def get_params(self, deep=True):
        return {
            "inner": self.inner,
            "inner_params": self.inner_params,
            "dependence": self.dependence,
            "cv": self.cv,
            "evaluator": self.evaluator,
            "n_quad": self.n_quad,
            "resolution": self.resolution,
            "optimizer": self.optimizer,
            "project_correlation": self.project_correlation,
            "random_state": self.random_state,
            "fitter": self.fitter,
            "n_draws": self.n_draws,
        }

    def set_params(self, **params):
        valid = self.get_params()
        for key, value in params.items():
            if key not in valid:
                raise ValueError(f"invalid parameter {key!r} for MultivariateProbit")
            setattr(self, key, value)
        return self

    def __repr__(self):
        return (
            f"MultivariateProbit(inner={self.inner!r}, dependence={self.dependence!r}, "
            f"cv={self.cv!r}, fitter={self.fitter!r})"
        )
