"""GAM rung (docs/modelling_plan.md, D7 and D30 with its implementation notes).

``lap_time = mu_ir + delta_c + f_c(a) + s(l)``: B2 with a cubic P-spline in tyre age per
supported C-code (zero at the reference age, D1) and a smooth race-lap trend ``s(l)`` (sum to
zero over the training laps) in place of ``-g l``. Same training sample (D16), driver-race
intercepts and Huber loss (D4) as B2; one penalty per term, chosen by coordinate GCV over the
D7 grid. ``g_GAM`` is minus the least-squares slope of the fitted ``s(l)`` over the training
laps.

Each term has equally spaced interior knots on its range (ages ``1..A_max(c)`` of the window;
race laps ``first_training_race_lap..L_max``) and continues linearly with its derivative at the
nearer boundary outside it, in training and in forecasting alike. The constraint is absorbed
into the basis; with a second-order difference penalty the unpenalised part of each term is a
line, so the GAM nests B2. The driver level ``mu`` at an origin and unsupported C-codes (the
prior, fed with ``delta_c`` and the fitted age curve's least-squares slope) follow B2.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from f1_strategy import config
from f1_strategy.forecast import b2, support
from f1_strategy.forecast.b2 import B2Config, huber_location, robust_sd
from f1_strategy.forecast.harness import History
from f1_strategy.simulation.support import a_max as support_a_max

# The [gam] settings this module implements; any other value is refused.
_IMPLEMENTED = {
    "age_constraint": "zero_at_reference_age",
    "lap_trend_constraint": "sum_to_zero",
    "gcv_order": "age_by_ccode_then_lap",
    "extrapolation": "linear_boundary_slope",
}
LAP = "lap"  # name of the s(l) penalty


@dataclass(frozen=True)
class GAMConfig:
    b2: B2Config
    degree: int
    age_knots: int
    lap_knots: int
    lambda_grid: tuple[float, ...]
    gcv_sweeps: int

    @classmethod
    def from_config(cls) -> GAMConfig:
        g = config.load("model")["gam"]
        for key, value in _IMPLEMENTED.items():
            if g[key] != value:
                raise ValueError(f"[gam] {key} = {g[key]!r}; only {value!r} is implemented")
        return cls(
            b2=B2Config.from_config(),
            degree=g["spline_degree"],
            age_knots=g["age_knots"],
            lap_knots=g["lap_knots"],
            lambda_grid=tuple(float(v) for v in g["lambda_grid"]),
            gcv_sweeps=g["gcv_sweeps"],
        )


# --- spline terms ------------------------------------------------------------------------


def _bspline(x: np.ndarray, t: np.ndarray, p: int) -> np.ndarray:
    """Degree-``p`` B-spline basis on knots ``t`` at ``x`` (Cox-de Boor), for
    ``t[0] <= x < t[-1]``; ``len(t) - p - 1`` columns."""
    x = np.asarray(x, dtype=float)[:, None]
    b = ((t[:-1] <= x) & (x < t[1:])).astype(float)
    for d in range(1, p + 1):
        b = (x - t[: -d - 1]) / (t[d:-1] - t[: -d - 1]) * b[:, :-1] + (t[d + 1 :] - x) / (
            t[d + 1 :] - t[1:-d]
        ) * b[:, 1:]
    return b


def _dbspline(x: np.ndarray, t: np.ndarray, p: int) -> np.ndarray:
    """First derivative of the degree-``p`` basis at ``x``."""
    b = _bspline(x, t, p - 1)
    return p * (b[:, :-1] / (t[p:-1] - t[: -p - 1]) - b[:, 1:] / (t[p + 1 :] - t[1:-p]))


def _null_space(c: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the null space of the rows of ``c`` (constraint absorption)."""
    q, _ = np.linalg.qr(c.T, mode="complete")
    return q[:, c.shape[0] :]


@dataclass(frozen=True, eq=False)
class Term:
    """One spline term on ``[lo, hi]``: ``n_knots`` equally spaced interior knots, linear
    continuation outside with the derivative at the nearer boundary, constraint absorbed by
    ``z`` (constrained rows = raw rows @ z), penalty root ``D2 @ z``."""

    lo: float
    hi: float
    knots: np.ndarray
    degree: int
    z: np.ndarray
    coef: np.ndarray | None = None

    @classmethod
    def build(cls, lo: float, hi: float, n_knots: int, degree: int) -> Term:
        h = (hi - lo) / (n_knots + 1)
        knots = lo + h * np.arange(-degree, n_knots + 2 + degree)
        k = len(knots) - degree - 1
        return cls(float(lo), float(hi), knots, degree, np.eye(k))

    def raw_rows(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        rows = _bspline(np.clip(x, self.lo, self.hi), self.knots, self.degree)
        for end, side in ((self.hi, x > self.hi), (self.lo, x < self.lo)):
            if side.any():
                slope = _dbspline(np.array([end]), self.knots, self.degree)
                rows[side] += (x[side] - end)[:, None] * slope
        return rows

    def constrain(self, c: np.ndarray) -> Term:
        """Absorb the linear constraints ``c @ raw_coef = 0`` (rows of ``c``)."""
        return replace(self, z=_null_space(np.atleast_2d(c)))

    def rows(self, x) -> np.ndarray:
        return self.raw_rows(x) @ self.z

    def penalty_root(self) -> np.ndarray:
        """Second-order difference penalty on the raw coefficients, in constrained form."""
        k = len(self.knots) - self.degree - 1
        return np.diff(np.eye(k), 2, axis=0) @ self.z

    def __call__(self, x) -> np.ndarray:
        return self.rows(x) @ self.coef


@dataclass(frozen=True, eq=False)
class _Line:
    """Age effect of a C-code that takes the prior: ``d (a - ref)``."""

    d: float
    ref: int

    def __call__(self, a) -> np.ndarray:
        return self.d * (np.asarray(a, dtype=float) - self.ref)


# --- penalised Huber IRLS ----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class IRLSResult:
    coef: np.ndarray
    weights: np.ndarray  # final Huber weights (input order)
    scale: float  # MAD-based SD of the final residuals
    iterations: int
    gcv: float
    edf: float


def huber_irls(
    x: np.ndarray, y: np.ndarray, group: np.ndarray, penalty: np.ndarray, k: float
) -> IRLSResult:
    """D4's IRLS (scale re-estimated each iteration, ``b2.MAX_ITER``; then the fixed-scale
    fallback to ``b2.MAX_ITER_FIXED``) for penalised least squares with one unpenalised
    intercept per group, profiled out exactly. ``penalty`` is the (p, p) matrix ``S``; zero
    gives B2's estimator. GCV at the converged fit: ``n sum(w r^2) / (n - edf)^2`` with edf =
    groups + trace of the within hat matrix."""
    _, idx = np.unique(group, return_inverse=True)
    order = np.argsort(idx, kind="stable")
    g = idx[order]
    starts = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    counts = np.diff(np.r_[starts, g.size])
    xs, ys = x[order].astype(float), y[order].astype(float)
    # Unweighted group centring first: a per-group constant is absorbed by the intercept, and
    # centring keeps the normal equations free of cancellation at lap-time magnitudes.
    xs = xs - (np.add.reduceat(xs, starts, axis=0) / counts[:, None])[g]
    ys = ys - (np.add.reduceat(ys, starts) / counts)[g]

    def solve(w):
        wx = xs * w[:, None]
        sw = np.add.reduceat(w, starts)
        gx = np.add.reduceat(wx, starts, axis=0)
        gy = np.add.reduceat(w * ys, starts)
        gxs = gx / sw[:, None]
        a = xs.T @ wx - gxs.T @ gx
        coef = np.linalg.solve(a + penalty, wx.T @ ys - gxs.T @ gy)
        mu = (gy - gx @ coef) / sw
        return coef, mu, a

    w = np.ones(ys.size)
    coef, mu, a = solve(w)
    for iterations in range(1, b2.MAX_ITER + 1):  # noqa: B007 (reported after the loop)
        r = ys - xs @ coef - mu[g]
        scale = robust_sd(r)
        if scale == 0:  # exact fit
            break
        w = np.minimum(1.0, k * scale / np.maximum(np.abs(r), 1e-300))
        new, mu, a = solve(w)
        done = np.max(np.abs(new - coef)) < b2.TOL
        coef = new
        if done:
            break
    else:
        for extra in range(1, b2.MAX_ITER_FIXED + 1):  # noqa: B007 (reported after the loop)
            r = ys - xs @ coef - mu[g]
            w = np.minimum(1.0, k * scale / np.maximum(np.abs(r), 1e-300))
            new, mu, a = solve(w)
            done = np.max(np.abs(new - coef)) < b2.TOL
            coef = new
            if done:
                break
        else:
            raise RuntimeError(
                f"GAM Huber fit did not converge in {b2.MAX_ITER} + {b2.MAX_ITER_FIXED} iterations"
            )
        iterations = b2.MAX_ITER + extra
    r = ys - xs @ coef - mu[g]
    n = ys.size
    edf = starts.size + float(np.trace(np.linalg.solve(a + penalty, a)))
    weights = np.empty(n)
    weights[order] = w
    return IRLSResult(
        coef=coef,
        weights=weights,
        scale=robust_sd(r),
        iterations=iterations,
        gcv=float(n * np.sum(w * r**2) / (n - edf) ** 2),
        edf=edf,
    )


# --- history fit -------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class GAMFit:
    compounds: tuple[str, ...]
    delta: dict[str, float]  # at the reference age, relative to compounds[0]
    age: dict[str, Term]  # f_c, zero at the reference age
    lap: Term  # s(l), sum to zero over the training laps
    g: float  # g_GAM
    d: dict[str, float]  # least-squares slope of f_c over its training laps (prior input)
    a_max: dict[str, int]
    lambdas: dict[str, float]
    scale: float  # MAD-based SD of the final residuals
    iterations: int
    gcv: float
    edf: float
    supported: frozenset[str] | None = None
    races: tuple = ()  # training races, for the prior


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """Unweighted least-squares slope of ``y`` on ``x``."""
    xc = x - x.mean()
    return float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))


def fit_history(
    group: np.ndarray,
    compound: np.ndarray,
    age: np.ndarray,
    lap: np.ndarray,
    y: np.ndarray,
    a_max: Mapping[str, int],
    cfg: GAMConfig,
    lambdas: Mapping[str, float] | None = None,
) -> GAMFit | None:
    """GAM fit of the supported history laps; ``None`` exactly when B2's rank check fails on
    the same sample (or there are no laps). ``lambdas`` fixes the penalties (no GCV search)."""
    if y.size == 0:
        return None
    ref, k = cfg.b2.reference_age, cfg.b2.huber_k
    compounds = tuple(sorted(set(compound.tolist())))
    xb = b2.design(compound, age, lap, compounds, ref)
    _, idx = np.unique(group, return_inverse=True)
    means = np.column_stack([np.bincount(idx, v) for v in xb.T]) / np.bincount(idx)[:, None]
    if np.linalg.matrix_rank(xb - means[idx]) < xb.shape[1]:
        return None
    lap_f = lap.astype(float)
    if lap_f.max() <= cfg.b2.first_training_race_lap:
        return None  # no range for s(l)

    ages = {}
    for c in compounds:
        t = Term.build(1, a_max[c], cfg.age_knots, cfg.degree)
        ages[c] = t.constrain(t.raw_rows(np.array([ref])))
    t = Term.build(cfg.b2.first_training_race_lap, lap_f.max(), cfg.lap_knots, cfg.degree)
    lap_term = t.constrain(t.raw_rows(lap_f).sum(axis=0))

    blocks = [np.column_stack([np.zeros(y.size)] + [(compound == c) for c in compounds[1:]])[:, 1:]]
    blocks += [(compound == c)[:, None] * ages[c].rows(age) for c in compounds]
    blocks.append(lap_term.rows(lap_f))
    x = np.column_stack(blocks)
    names = [*compounds, LAP]
    terms = [*(ages[c] for c in compounds), lap_term]
    sizes = [b.shape[1] for b in blocks]
    bounds = np.cumsum([0, *sizes])
    roots = [tm.penalty_root() for tm in terms]

    def penalty(lam: tuple[float, ...]) -> np.ndarray:
        s = np.zeros((x.shape[1], x.shape[1]))
        for j, (root, value) in enumerate(zip(roots, lam, strict=True)):
            lo, hi = bounds[j + 1], bounds[j + 2]
            s[lo:hi, lo:hi] = value * (root.T @ root)
        return s

    cache: dict[tuple[float, ...], IRLSResult] = {}

    def at(lam: tuple[float, ...]) -> IRLSResult:
        if lam not in cache:
            cache[lam] = huber_irls(x, y, group, penalty(lam), k)
        return cache[lam]

    if lambdas is not None:
        lam = tuple(float(lambdas[n]) for n in names)
    else:
        lam = (max(cfg.lambda_grid),) * len(names)
        at(lam)
        for _ in range(cfg.gcv_sweeps):
            for j in range(len(names)):
                trial = [(at(lam[:j] + (v,) + lam[j + 1 :]).gcv, -v) for v in cfg.lambda_grid]
                lam = lam[:j] + (-min(trial)[1],) + lam[j + 1 :]  # ties: the larger lambda
    res = at(lam)

    coef = np.split(res.coef, bounds[1:-1])
    nc = len(compounds)
    fitted_age = {c: replace(ages[c], coef=coef[1 + i]) for i, c in enumerate(compounds)}
    fitted_lap = replace(lap_term, coef=coef[-1])
    age_f = age.astype(float)
    d = {}
    for c in compounds:
        m = compound == c
        d[c] = _slope(age_f[m], fitted_age[c](age_f[m]))
    return GAMFit(
        compounds=compounds,
        delta={
            compounds[0]: 0.0,
            **dict(zip(compounds[1:], coef[0][: nc - 1].tolist(), strict=True)),
        },
        age=fitted_age,
        lap=fitted_lap,
        g=-_slope(lap_f, fitted_lap(lap_f)),
        d=d,
        a_max={c: int(a_max[c]) for c in compounds},
        lambdas=dict(zip(names, lam, strict=True)),
        scale=res.scale,
        iterations=res.iterations,
        gcv=res.gcv,
        edf=res.edf,
    )


# --- forecasts ---------------------------------------------------------------------------


def race_terms(
    fit: GAMFit, session_key, nominations: Mapping[int, Mapping[str, str]], ref: int
) -> tuple[dict[str, float], dict]:
    """delta and the age effect per C-code used in one race: fitted terms of supported
    C-codes, and the prior line for nominated C-codes unsupported in the window."""
    ok = [c for c in fit.compounds if fit.supported is None or c in fit.supported]
    delta = {c: fit.delta[c] for c in ok}
    age = {c: fit.age[c] for c in ok}
    if fit.supported is None:
        return delta, age
    current = nominations.get(session_key, {})
    past = [nominations[r] for r in fit.races if r in nominations]
    values = {c: (fit.delta[c], fit.d[c]) for c in ok}
    for code in set(current.values()) - set(ok):
        p = support.prior(code, current, past, ok, values)
        if p is not None:
            delta[code], age[code] = float(p[0]), _Line(float(p[1]), ref)
    return delta, age


def pace(delta, age, lap_term: Term, compound, tyre_age, lap) -> np.ndarray:
    """delta_c + f_c(a) + s(l); NaN for a C-code without a value."""
    compound = np.asarray(compound).astype(str)
    a = np.asarray(tyre_age, dtype=float)
    out = np.full(compound.size, np.nan)
    for c in delta:
        m = compound == c
        if m.any():
            out[m] = delta[c] + age[c](a[m])
    return out + lap_term(np.asarray(lap, dtype=float))


class GAM:
    """Walk-forward GAM: fitted on the race's history, ``mu`` per origin at t0 (as B2)."""

    name = "GAM"
    uses_history = True

    def __init__(
        self,
        cfg: GAMConfig | None = None,
        nominations: Mapping[int, Mapping[str, str]] | None = None,
    ):
        self.cfg = cfg or GAMConfig.from_config()
        self.nominations = nominations or {}

    def fit(self, history: History | None, lambdas: Mapping[str, float] | None = None):
        bc = self.cfg.b2
        races = tuple(dict.fromkeys(history.laps["session_key"].tolist()))
        prof = support.history_profile(history, bc.reference_age)
        hist, ok = support.supported_history(history, bc.reference_age, bc.support)
        h = hist.laps
        fit = fit_history(
            np.array(
                [f"{s}:{d}" for s, d in zip(h["session_key"], h["driver_number"], strict=True)]
            ),
            h["compound_code"].astype(str),
            h["tyre_age"].astype(int),
            h["lap_number"].astype(int),
            h["lap_duration"].astype(float),
            {c: support_a_max(prof, c, bc.support) for c in ok},
            self.cfg,
            lambdas,
        )
        if fit is None:
            return None
        return replace(fit, supported=ok, races=races)

    def mu_hat(self, fit: GAMFit, delta, age, own_laps, fallback: bool) -> float:
        """Driver level at t0 as D16, with the GAM's pace for the partial residuals."""
        bc = self.cfg.b2
        rows = [r for r in own_laps if fallback or r[0] >= bc.first_training_race_lap]
        if not rows or any(r[1] not in delta for r in rows):
            return float("nan")
        lap, comp, a, dur = (np.array(v) for v in zip(*rows, strict=True))
        partial = dur.astype(float) - pace(delta, age, fit.lap, comp, a, lap)
        return huber_location(partial, fit.scale, bc.huber_k)

    def predict(self, fitted: GAMFit | None, grid: Mapping[str, np.ndarray]) -> np.ndarray:
        out = np.full(len(grid["stint_lap"]), np.nan)
        if fitted is None:
            return out
        ref = self.cfg.b2.reference_age
        for sk in dict.fromkeys(grid["session_key"].tolist()):
            sel = np.flatnonzero(grid["session_key"] == sk)
            delta, age = race_terms(fitted, sk, self.nominations, ref)
            rows = grid["origin_row"][sel]
            mu = {}
            for i, j in zip(*np.unique(rows, return_index=True), strict=True):
                k = sel[j]
                mu[i] = self.mu_hat(
                    fitted, delta, age, grid["own_laps"][k], bool(grid["mu_fallback"][k])
                )
            p = pace(delta, age, fitted.lap, grid["compound_code"][sel], grid["tyre_age"][sel],
                     grid["lap_number"][sel])  # fmt: skip
            out[sel] = np.array([mu[i] for i in rows]) + p
        return out
