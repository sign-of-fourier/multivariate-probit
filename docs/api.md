# API reference

For the model and a quickstart see [../README.md](../README.md); for the
estimation algorithm see [ifm.md](ifm.md), and for the full-likelihood GPU fit
see [fiml.md](fiml.md).

## MultivariateProbit

```python
MultivariateProbit(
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
)
```

### Parameters

| Name | Default | Meaning |
| --- | --- | --- |
| `inner` | `"linear"` | Preset name, estimator instance, factory, or a list of length d giving one per outcome. Instances are deep-copied, so one instance can seed every margin. |
| `inner_params` | `None` | Keyword arguments forwarded to the preset factory. Ignored when `inner` is already an instance. |
| `dependence` | `"joint"` | `"joint"` maximises the full d-variate likelihood for Σ; `"pairwise"` maximises each pair's bivariate likelihood (composite likelihood, far cheaper). |
| `cv` | `5` | Folds used to cross-fit the latent indices that stage two consumes. `None` skips cross-fitting — see the warning below. |
| `n_quad` | `24` | Gauss-Legendre order for `evaluator="quadrature"`. Lower it if fitting with many outcomes gets slow. |
| `optimizer` | `"Nelder-Mead"` | Passed to `scipy.optimize.minimize` for `dependence="joint"`. Derivative-free by design. |
| `project_correlation` | `True` | Project a pairwise estimate onto the nearest positive-definite correlation matrix. No effect when `dependence="joint"`. |
| `random_state` | `None` | Controls the cross-fitting split and `sample`. |
| `evaluator` | `"quadrature"` | Backend for the orthant probabilities behind `dependence="joint"` and every joint query: `"quadrature"`, `"scipy"`, `"orthant"` or `"ghk"`. See [Evaluators](#evaluators). |
| `resolution` | `"high"` | Passed to `evaluator="orthant"`; ignored otherwise. `"high"`, `"highest"` (most accurate, about 2–3× the time of `"high"`: median error under 0.00005 on an equicorrelated Σ against up to 0.0001 at `"high"`, and 0.0001–0.0031 on a near-singular Σ against 0.0006–0.0061; see [benchmarks.md](benchmarks.md)), `"smooth"` (the cost of `"highest"`, continuous in the parameters with no threshold where the method changes, for gradient-based fitting; not uniformly more accurate than `"high"`), `"surgical"` (accurate mode for small problems, up to about 10 outcomes: on grouped covariances at d = 6, median error about 0.00002 against about 0.0003 at `"highest"`, no systematic lean, about 5–10× the cost of `"highest"`, growing with d²; from 0.3.5), `"low"` (cheapest) or `"ovus"` (Bhat's OVUS, for comparison). |
| `fitter` | `"ifm"` | `"ifm"`: the local two-stage fit. `"modal"`: full maximum likelihood on a hosted GPU service ([fiml.md](fiml.md)) — `inner="linear"` only, `inner_params` may set only `alpha`; `dependence`, `cv`, `optimizer` and `project_correlation` do not apply. Uploads X, Y and `sample_weight`. An int `random_state` seeds its Sobol draws (default seed 0). |
| `n_draws` | `512` | Sobol draws per row for `fitter="modal"` and `evaluator="ghk"`; ignored otherwise. Powers of 2 keep the Sobol set balanced. |

> **Reading `calibration_`.** This is the Cox calibration slope, a deliberately
> simple scale check: a probit of each outcome on its own fitted index. A slope
> near 1 is expected. It is *not* a calibration assessment — a slope of 1 rules
> out a first-order scale error and nothing more, and a departure from 1 has
> several possible causes: miscalibrated probabilities from the classifier, a
> correctly calibrated but noisy index, or an index scored on the rows it was
> fitted on. For a real assessment of a classifier's probabilities use a
> reliability curve; calibrating the margins is the caller's job, not the
> estimator's, and `CalibratedClassifierCV` is the usual way to do it.
>
> Slopes outside roughly [0.5, 2.0] emit a `UserWarning` and never raise. The
> band is a loose convenience, not a test with a calibrated error rate — a
> slope inside it is not a clean bill of health, and one outside it is a
> suggestion to look, not a verdict on the fit. A slope that is not identified
> — a constant or non-finite index, or a single-class outcome — is `nan` and
> stays silent. A slope near 1 is not evidence that Σ is trustworthy: the check
> is blind to omitted signal by construction. See
> [ifm.md](ifm.md#the-calibration-slope-sees-exactly-one-of-them) and
> [limitations.md](limitations.md).

> **`cv=None` is not a neutral speed-up.** In-sample margins drive every fitted
> correlation toward +1. It is defensible for the linear default and reckless
> for anything that can overfit. See
> [ifm.md](ifm.md#why-cross-fitting-is-required).

### Evaluators

The speed/accuracy trade-off is the caller's. None of the backends falls back to
another: one that cannot run as asked raises. All results are clipped to
[0, 1]. Within `"orthant"`, rows its engine puts at or below 0 (deep tail, true
probability around 1e-6) are recomputed at `resolution="ovus"`, so a positive
probability stays positive and its log finite (from 0.3.6; before, such rows
returned exactly 0). `dependence="pairwise"` needs only bivariate probabilities, which are
always computed in closed form, so it is unaffected during fitting; joint
queries on a pairwise fit still use the chosen backend.

| `evaluator` | What it is | Trade-off |
| --- | --- | --- |
| `"quadrature"` | Genz's recursive conditioning with a fixed Gauss-Legendre rule of order `n_quad` (see [implementation.md](implementation.md)). | Deterministic and accurate. Cost grows as `n_quad ** (d - 2)`, so it becomes impractical well before d = 10. |
| `"scipy"` | `scipy.stats.multivariate_normal.cdf`, one row at a time. | Reaches any d, but is slow per row and randomised: a `dependence="joint"` fit is not exactly reproducible, and its noisy objective can stall the simplex. |
| `"orthant"` | An optional compiled package bundled as `multivariate_probit.orthant`. Install with `pip install multivariate-probit[orthant]`. | Built for CPython 3.11 and 3.12 on x86-64 Linux only; elsewhere it raises `ImportError`. Without a key it accepts d ≤ 3 at `resolution="low"` only, and raises `ValueError` outside that. A key is read from `$ORTHANT_KEY` or `~/.orthant/key` at import, or passed at any time with `orthant.activate(key)` (returns `"paid"`; a wrong key raises `ValueError`). Each process needs its own key: on Spark, call `activate` inside the function the workers run, or set the variable in the cluster environment; see https://quantecarlo.com/orthant_key. Accuracy and speed against GHK and SciPy: [studies/ghk.md](studies/ghk.md). |
| `"ghk"` | The GHK simulator: per row, variables ordered by ascending limit, sequential truncated-normal conditioning on `n_draws` scrambled Sobol points shared by all rows (fixed seed). Pure NumPy, no key. | Deterministic and smooth in the parameters, reaches any d, vectorised over rows. Error falls with `n_draws` (roughly 1e-3 max, 1e-5 median at 128-512 draws, d 3-5); cost is linear in `n_draws` and about quadratic in d. |

For test sets too large for one machine, the same evaluator runs as a hosted
GPU service, `quantecarlo.orthant_cdf`: about a second per million rows at
d = 20, most of it upload. For a fitted model, `orthant_cdf(model.transform(X),
model.correlation_, signs=2 * y - 1)` is `P(Y = y | x)` for one pattern `y`; see
the
[quantecarlo README](https://github.com/sign-of-fourier/quantecarlo#orthant-probabilities-orthant_cdf).

#### Gradient: `orthant.cdf_grad` (from 0.3.7, licensed)

`orthant.cdf_grad(upper, cov, mean=None, *, resolution="high", dup_corr=0.03, chunk=256)`
returns `(P, dupper, dcov, analytic)`, for optimisers that move the limits or the
covariance, such as a chance constraint `P(all products clear their hurdle) >= 0.95`
solved with SLSQP:

- `P` is the same value `orthant.cdf` returns at that `resolution` (`"low"`, `"high"` or `"highest"`).
- `dupper` is dP/dupper, shaped like `upper`. dP/dmean = -`dupper`.
- `dcov` is dP/dcov, symmetric, so for a symmetric change of cov, dP ≈ Σ `dcov_ij` · Δcov_ij. Moving one
  off-diagonal pair cov_ij = cov_ji by h changes P by 2 · `dcov_ij` · h.
- `analytic` is True where the gradient is exact, which costs about 1.3-1.5 `cdf` calls at d = 48 (finite
  differences on the limits alone take 2d + 1 = 97). Rows with a near-duplicate pair (|corr| ≥ 1 - `dup_corr`),
  a zero variance, a mostly negative correlation pattern, d ≤ 2, or the deep-tail recompute get central differences
  of `cdf` itself instead, at about 2d + d(d + 1) calls per row.

The gradient is the derivative of the returned P, not of the true probability, so P and gradient
describe one function and can go to the optimiser together. Clipped values (exactly 0 or 1) have a zero
gradient. P can jump at the near-duplicate threshold, and so can the gradient. Without a key,
`cdf_grad` raises `ValueError`.

### Attributes

| Name | Shape | Meaning |
| --- | --- | --- |
| `inner_models_` | list, length d | The fitted margins, one per outcome. |
| `correlation_` | (d, d) | The fitted Σ. |
| `eta_` | (n, d) | The (cross-fitted) latent indices stage two was fitted on; for `fitter="modal"`, the in-sample indices of the fitted model. |
| `calibration_` | (d, 2) | Intercept and slope of a probit of each outcome on its own fitted index — the calibration slope. See the note below. |
| `nll_` | float | Negative log-likelihood at the end of the dependence fit. Joint and pairwise fits optimise different objectives, so the values are not comparable across settings. For `fitter="modal"`, the simulated joint negative log-likelihood of all margins and Σ. |
| `optimize_result_` | OptimizeResult or None | The SciPy result for `dependence="joint"`. `None` for `fitter="modal"`. |
| `stderr_`, `stderr_robust_` | dict | `fitter="modal"` only. Standard errors keyed `"coef"` (d, n_features), `"intercept"` (d,), `"correlation"` (d, d); inverse-Hessian and sandwich. |
| `cov_params_`, `cov_params_robust_` | (k, k) | `fitter="modal"` only. The matching covariance matrices, ordered as `param_names_`. |
| `param_names_` | list of str | `fitter="modal"` only. `coef[j,k]`, then `intercept[j]`, then `rho[j,k]` for j < k. |
| `fit_result_` | dict | `fitter="modal"` only. `n_iter`, `converged`, `grad_max`, `n_draws`, `seed`. |
| `n_outcomes_`, `n_features_in_` | int | |

### Methods

| Method | Returns | Notes |
| --- | --- | --- |
| `fit(X, Y, sample_weight=None)` | self | `Y` is (n, d) and strictly 0/1. Weights are forwarded to every margin, including the wrapped estimator inside `ProbitCalibrated`; a margin whose `fit` takes no `sample_weight` is fitted unweighted with a warning. |
| `decision_function(X)` / `transform(X)` | (n, d) | Latent indices η on (-∞, ∞). |
| `fit_transform(X, Y)` | (n, d) | |
| `predict_proba(X)` | `MultivariateProbitProba` | See below. |
| `predict_marginal_proba(X)` | (n, d) | Marginal probabilities as a plain array. |
| `predict(X, threshold=0.5)` | (n, d) | Per-outcome 0/1 at a marginal threshold. For a joint decision use `predict_proba(X).all()`. |
| `joint_proba(X, Y)` | (n,) | `P(Y = y | x)`. `Y` may be one pattern of length d, broadcast over rows, or an (n, d) array. |
| `joint_log_proba(X, Y)` | (n,) | |
| `score(X, Y, sample_weight=None)` | float | Mean joint log-likelihood. Higher is better. |
| `sample(X, n_samples=1, random_state=None)` | (n, d) or (n_samples, n, d) | Draws patterns from the fitted model. |
| `get_params` / `set_params` | | scikit-learn-style, without requiring scikit-learn. |

## MultivariateProbitProba

Returned by `predict_proba`. Behaves like the (n, d) array of marginal
probabilities — `np.asarray(proba)`, `proba[i, j]`, `proba.shape`, `len(proba)`
— and additionally answers the joint questions Σ was estimated for.

| Member | Returns | Meaning |
| --- | --- | --- |
| `.marginal` | (n, d) | `P(Y_j = 1 | x)`. Does not involve Σ. |
| `.eta` | (n, d) | The latent indices behind it. |
| `.corr` | (d, d) | The Σ used for joint queries. |
| `.joint(pattern)` | (n,) | `P(Y = pattern | x)` for a fully specified 0/1 pattern. |
| `.all(outcomes=None)` | (n,) | `P(every selected outcome = 1 | x)`. |
| `.any(outcomes=None)` | (n,) | `P(at least one selected outcome = 1 | x)`. |
| `.none(outcomes=None)` | (n,) | `P(no selected outcome = 1 | x)`. |
| `.conditional(event, given)` | (n,) | `P(event | given, x)`. Both map outcome index to 0/1; a value may be an (n,) array, so each row can be conditioned on its own observed outcomes. An int `event` means `{event: 1}`. |

`outcomes` takes a list of column indices, so "do these three co-occur" is a
one-liner.

```python
proba.conditional(2, given={0: 1, 1: 0})        # P(Y_2 = 1 | Y_0 = 1, Y_1 = 0, x)
proba.conditional({2: 1}, given={0: Y_test[:, 0]})  # condition each row on its observed Y_0
```

`conditional` computes `P(given)` as the sum over all values of the event
outcomes, so it costs `2 ** len(event)` orthant evaluations and the
conditionals of one event sum to 1 exactly. A row where `P(given) = 0` is NaN.

## Inner models

### The contract

An inner model is anything with `fit(X, y)` and `latent(X) -> (n,)`, where
`latent` returns a real-valued index on the probit scale.

Estimators that do not expose `latent` must expose `predict_proba`, and are
wrapped automatically by `ProbitCalibrated`, whose `latent(X)` is `Φ⁻¹(p̂)`
clipped away from 0 and 1. Anything else is a `TypeError` at coercion, before
any margin is fitted: an uncalibrated `decision_function` score is on an
arbitrary scale, so `Φ` applied to it is not a probability and no diagnostic
can detect the mismatch. Wrap such an estimator in a calibrator first
(`CalibratedClassifierCV`, or `SVC(probability=True)`).

The probability itself need not be any good. Inverting the link is exact for a
calibrated `p̂`, and a miscalibrated one is reported by `calibration_` rather
than repaired.

`predict_proba` is an interface requirement, not a quality bar, and the gap
between the two can be large. A fully grown `DecisionTreeClassifier` satisfies
the contract and emits only exact 0s and 1s, so every index is pinned at the
clip and Σ is fitted from thresholds that carry no information — on a synthetic
bivariate probit with true ρ = 0.5 it returned 0.914, with calibration slopes
of 0.11. The same tree at `min_samples_leaf=50` returned 0.362. Neither is
right, and the contract cannot tell them apart; `calibration_` flagged the
first and not the second.

### Presets

| Name | Aliases | Estimator | Requires |
| --- | --- | --- | --- |
| `linear` | `probit` | `ProbitRegressor` (native IRLS) | — |
| `xgboost` | `xgb` | `XGBClassifier`, defaults tuned for calibration rather than ranking | `xgboost` |
| `rf` | `random_forest` | `RandomForestClassifier` | `scikit-learn` |

The registry is deliberately thin. Under IFM there is no per-family estimation
logic — the presets differ only in which pre-wired instance stage one fits — so
a preset is a factory function and nothing more.

### Registry functions

| Function | Purpose |
| --- | --- |
| `available_inners()` | Sorted preset names. |
| `make_inner(name, **kwargs)` | Instantiate a preset, forwarding kwargs to the estimator. |
| `register_inner(name, factory, overwrite=False)` | Add a preset. `factory(**kwargs)` returns a fresh estimator. |
| `as_inner(spec, **kwargs)` | Coerce a name, factory, class, or instance into an unfitted inner model. |

### Mixing models per outcome

```python
MultivariateProbit(inner=["linear", "xgboost", "linear"])
MultivariateProbit(inner=["linear", make_inner("xgboost", max_depth=2)])
```

## ProbitRegressor

The default margin, usable on its own as a binary classifier.

```python
ProbitRegressor(alpha=1e-6, fit_intercept=True, max_iter=100, tol=1e-8)
```

`alpha` is an L2 penalty on the slopes only, never the intercept. Exposes
`coef_`, `intercept_`, `n_iter_`, `classes_`, and `fit` / `latent` /
`decision_function` / `predict_proba` / `predict`.

## Lower-level functions

Exported for callers who want the pieces without the estimator.

| Function | Purpose |
| --- | --- |
| `bvn_cdf(a, b, rho)` | Φ_2, vectorised, correlations may vary by row. |
| `mvn_orthant(A, corr_stack)` | Φ_d with a per-row correlation stack. |
| `orthant_prob(upper, corr)` | Φ_d with one shared correlation matrix. |
| `pattern_prob(eta, Y, corr)` | `P(Y = y | x)` via the sign trick. |
| `pairwise_correlation(eta, Y, ...)` | Stage two, composite likelihood. |
| `joint_correlation(eta, Y, ...)` | Stage two, full likelihood. Returns `(corr, result)`. |
| `pair_log_likelihood(rho, ...)` | Bivariate probit log-likelihood in ρ. |
| `joint_log_likelihood(corr, eta, Y, ...)` | d-variate log-likelihood in Σ. |
