"""Tensor operations for fitting and applying column transforms."""

from __future__ import annotations

import math

import torch

__all__ = [
    "KNOT_LIMIT",
    "RankKnots",
    "hard_clip_",
    "power_apply",
    "power_fit",
    "rank_apply",
    "rank_fit",
    "robust_apply",
    "robust_fit",
    "sigma_apply_",
    "sigma_fit",
    "sorted_with_sentinel",
    "standardize_apply_",
    "standardize_fit",
]

STD_OFFSET = 1e-6
HARD_BOUND = 100.0
SAT_BOUND = 3.0
KNOT_LIMIT = 8192
POWER_WIDTH_FACTOR = 20.0
POWER_ACCURACY = 1e-8
SIGMA_THRESHOLD = 4.0
SIGMA_FLOOR = 1e-6

_EPS = float(torch.finfo(torch.float64).eps)
_TINY = float(torch.finfo(torch.float64).tiny)
_BIG = float(torch.finfo(torch.float64).max)
_BELOW_ONE = math.nextafter(1.0, 0.0)
_INF = float("inf")

_LO_NUM = math.log(_TINY) - math.log(_EPS)
_HI_NUM = math.log(_BIG) + math.log(_EPS)

# search schedules for the power parameter: (points per round, rounds) such
# that the final bracket is at most POWER_ACCURACY times the start interval.
_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


def _rounds_for(points: int) -> int:
    shrink = 2.0 / (points + 1)
    return math.ceil(math.log(POWER_ACCURACY) / math.log(shrink) - 1e-12)


_GOLDEN_ROUNDS = math.ceil(math.log(POWER_ACCURACY) / math.log(_GOLDEN) - 1e-12)
#: (points, rounds) of the grid search, largest first
_GRID_SCHEDULES = tuple((k, _rounds_for(k)) for k in (31, 15, 7))
#: element budget of one temporary of the parameter search
_SEARCH_ELEMENTS = 1 << 20


def standardize_fit(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and divisor ``sqrt(v) + offset`` over the finite values of each column."""
    fin = torch.isfinite(x)
    cnt = fin.sum(-1).clamp_min_(1).to(torch.float64)
    xz = torch.where(fin, x, 0.0)
    mu = xz.sum(-1).div_(cnt)
    xz.sub_(mu[:, None]).mul_(fin)
    var = torch.linalg.vector_norm(xz, dim=-1).square_().div_(cnt)
    return mu, var.sqrt_().add_(STD_OFFSET)


def standardize_apply_(x: torch.Tensor, mu: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Standardize the values and apply the hard clip in place."""
    x.sub_(mu[:, None]).div_(scale[:, None])
    return hard_clip_(x)


def hard_clip_(x: torch.Tensor) -> torch.Tensor:
    return x.clamp_(-HARD_BOUND, HARD_BOUND)


class _PowerData:
    """Per-table quantities of the parameter search (finite values only)."""

    __slots__ = ("cnt", "fin_f", "ll_const", "logm", "neg_cnt", "norm_floor", "slog", "ssum")

    def __init__(self, xz: torch.Tensor, fin_f: torch.Tensor, cnt: torch.Tensor) -> None:
        self.fin_f = fin_f
        self.cnt = cnt
        self.logm = torch.log1p(xz.abs())  # ln(1 + |y|), zero where missing
        self.slog = torch.sign(xz).mul_(self.logm)  # sign(y) ln(1 + |y|)
        self.ssum = self.slog.sum(-1)
        # L(a) = -(c/2) ln(||g - mean||^2 / c) + (a - 1) S
        #      = -c ln ||g - mean|| + (c/2) ln c + (a - 1) S
        self.neg_cnt = -cnt
        self.ll_const = cnt * 0.5 * torch.log(cnt)
        # s2 >= tiny  <=>  ||g - mean|| >= sqrt(tiny * c)
        self.norm_floor = torch.sqrt(cnt * _TINY)

    def evaluate(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the log-likelihood, mean and centered norm for each candidate and column.

        For ``a`` of shape ``(k, W)``, the mean and norm refer to the transformed
        values ``g(y, a)``. All three outputs have the same shape as ``a``.
        """
        g = _power_map(self.logm, self.slog, a)
        mean = g.sum(-1).div_(self.cnt)
        g.addcmul_(self.fin_f, mean[..., None], value=-1.0)
        norm = torch.linalg.vector_norm(g, dim=-1)
        del g
        ll = torch.addcmul(self.ll_const, a - 1.0, self.ssum)
        ll.addcmul_(torch.log(norm), self.neg_cnt)
        return torch.where(norm >= self.norm_floor, ll, -_INF), mean, norm

    def moments(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mean and population variance of ``g(y, a)`` for ``a`` of shape ``(W,)``."""
        _, mean, norm = self.evaluate(a[None])
        return mean[0], norm[0].square().div_(self.cnt)


def _power_map(logm: torch.Tensor, slog: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Yeo-Johnson map from ``ln(1+|x|)`` and ``sign(x) ln(1+|x|)``.

    With ``b = a`` (x >= 0) or ``b = 2 - a`` (x < 0) and ``t = b ln(1+|x|)``,
    ``g = sign(x) ln(1+|x|) * expm1(t) / t``; ``t = 0`` gives the logarithmic
    branch.  ``a`` broadcasts against the leading axes of the table.
    """
    t = torch.addcmul(logm, slog, (a - 1.0)[..., None])
    g = torch.expm1(t)
    g.div_(t)
    torch.nan_to_num_(g, nan=1.0, posinf=_INF, neginf=-_INF)
    return g.mul_(slog)


def _near_constant(mu: torch.Tensor, var: torch.Tensor, cnt: torch.Tensor) -> torch.Tensor:
    return var <= cnt * _EPS * var + (cnt * mu * _EPS).square()


def power_fit(
    x: torch.Tensor,
    fin: torch.Tensor,
    fin_f: torch.Tensor,
    cnt_i: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parameter ``a``, mean and scale of the power transform per column."""
    cnt = cnt_i.clamp_min(1).to(torch.float64)
    xz = torch.where(fin, x, 0.0)
    data = _PowerData(xz, fin_f, cnt)

    mu = xz.sum(-1).div_(cnt)
    dev = torch.addcmul(xz, fin_f, mu[:, None], value=-1.0)
    var = torch.linalg.vector_norm(dev, dim=-1).square_().div_(cnt)
    del dev
    fixed = _near_constant(mu, var, cnt)

    big = xz.abs().amax(-1) if xz.shape[-1] else torch.zeros_like(cnt)
    any_neg = (xz < 0).any(-1) if xz.shape[-1] else torch.zeros_like(fixed)
    any_nonneg = (fin & (x >= 0)).any(-1) if xz.shape[-1] else torch.zeros_like(fixed)
    del xz
    fixed = fixed | (big == 0)
    width = torch.log1p(big * POWER_WIDTH_FACTOR).mul_(2.0)
    width = torch.where(fixed, 1.0, width)
    lo0 = _LO_NUM / width
    hi0 = _HI_NUM / width
    lo_mix = torch.maximum(2.0 - hi0, lo0)
    hi_mix = torch.minimum(2.0 - lo_mix, hi0)
    lo = torch.where(any_neg, torch.where(any_nonneg, lo_mix, 2.0 - hi0), lo0)
    hi = torch.where(any_neg, torch.where(any_nonneg, hi_mix, 2.0 - lo0), hi0)
    lo = torch.where(fixed, 1.0, lo)
    hi = torch.where(fixed, 1.0, hi)

    a = _search(data, lo, hi, x.shape[-1] * x.shape[0])
    mean_g, var_g = data.moments(a)
    sd_g = torch.where(_near_constant(mean_g, var_g, cnt), 1.0, var_g.sqrt())
    return a, mean_g, sd_g


def _search(data: _PowerData, lo: torch.Tensor, hi: torch.Tensor, elements: int) -> torch.Tensor:
    """Maximiser of ``L`` over ``[lo, hi]`` per column, to ``POWER_ACCURACY * (hi - lo)``."""
    for points, rounds in _GRID_SCHEDULES:
        if points * max(elements, 1) <= _SEARCH_ELEMENTS:
            return _grid_search(data, lo, hi, points, rounds)
    return _golden_search(data, lo, hi)


def _grid_search(
    data: _PowerData,
    lo: torch.Tensor,
    hi: torch.Tensor,
    points: int,
    rounds: int,
) -> torch.Tensor:
    """Bracket shrinking with ``points`` equally spaced interior points per round."""
    frac = torch.arange(1, points + 1, dtype=torch.float64, device=lo.device).div_(points + 1)
    step = 1.0 / (points + 1)
    for _ in range(rounds):
        span = hi - lo
        grid = torch.addcmul(lo[None], frac[:, None], span[None])
        ll, _, _ = data.evaluate(grid)
        best = ll.argmax(0).to(torch.float64)
        new_lo = torch.addcmul(lo, best, span, value=step)
        hi = torch.addcmul(lo, best + 2.0, span, value=step)
        lo = new_lo
    return (lo + hi).mul_(0.5)


def _golden_search(data: _PowerData, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    r = _GOLDEN
    a, b = lo, hi
    c = b - r * (b - a)
    d = a + r * (b - a)
    ll, _, _ = data.evaluate(torch.stack((c, d)))
    fc, fd = ll[0], ll[1]
    for _ in range(_GOLDEN_ROUNDS):
        left = fc >= fd  # maximiser in [a, d]
        kept = torch.where(left, c, d)  # interior point that stays interior
        a = torch.where(left, a, c)
        b = torch.where(left, d, b)
        x_new = (a + b).sub_(kept)  # golden symmetry: a + b - kept
        f_new = data.evaluate(x_new[None])[0][0]
        c, d = torch.where(left, x_new, d), torch.where(left, c, x_new)
        fc, fd = torch.where(left, f_new, fd), torch.where(left, fc, f_new)
    return (a + b).mul_(0.5)


def power_apply(
    x: torch.Tensor,
    a: torch.Tensor,
    mean_g: torch.Tensor,
    sd_g: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Apply the power transform while preserving NaNs."""
    logm = torch.log1p(x.abs())
    slog = torch.sign(x).mul_(logm)
    g = _power_map(logm, slog, a)
    del logm, slog
    g.sub_(mean_g[:, None]).div_(sd_g[:, None])
    return torch.clamp(g, -_BIG, _BIG, out=out)


def sorted_with_sentinel(x: torch.Tensor, nan_mask: torch.Tensor) -> torch.Tensor:
    """Each column sorted ascending, missing values replaced by +inf (placed last)."""
    return torch.sort(torch.where(nan_mask, _INF, x), dim=-1, stable=True).values


def robust_fit(srt: torch.Tensor, cnt_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Median and quartile distance per column; NaN for columns without values."""
    w, n = srt.shape
    dev = srt.device
    p = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64, device=dev)
    h = p[None, :] * (cnt_i.to(torch.float64) - 1.0)[:, None]
    fl = torch.floor(h)
    fr = h - fl
    i0 = fl.to(torch.int64).clamp_(0, max(n - 1, 0))
    i1 = (i0 + 1).clamp_(max=max(n - 1, 0))
    y0 = torch.gather(srt, 1, i0)
    y1 = torch.gather(srt, 1, i1)
    q = torch.where(fr == 0, y0, torch.addcmul(y0, fr, y1 - y0))
    q = torch.where((cnt_i == 0)[:, None], float("nan"), q)
    d = q[:, 2] - q[:, 0]
    d = torch.where(q[:, 0] == q[:, 2], 1.0, d)
    return q[:, 1].contiguous(), d


def robust_apply(
    x: torch.Tensor,
    med: torch.Tensor,
    d: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Robust scaling followed by the saturating clip."""
    z = torch.sub(x, med[:, None]).div_(d[:, None])
    t = z / SAT_BOUND
    tt = torch.addcmul(torch.ones((), dtype=t.dtype, device=t.device), t, t)
    sat = torch.isinf(tt)
    res = t.div_(tt.sqrt_()).mul_(SAT_BOUND)
    return torch.where(sat, torch.sign(z).mul_(SAT_BOUND), res, out=out)


class RankKnots:
    """Knot values / probabilities per column, padded with +inf; ``count`` knots are valid."""

    __slots__ = ("count", "probs", "values")

    def __init__(self, values: torch.Tensor, probs: torch.Tensor, count: torch.Tensor) -> None:
        self.values = values
        self.probs = probs
        self.count = count


def rank_fit(srt: torch.Tensor, cnt_i: torch.Tensor) -> RankKnots:
    """Knots of the rank-Gaussian transform from the sorted columns."""
    w, n = srt.shape
    dev = srt.device
    lt = torch.searchsorted(srt, srt, right=False)
    le = torch.searchsorted(srt, srt, right=True)
    two_f = cnt_i.clamp_min(1).to(torch.float64).mul_(2.0)
    prob = lt.add_(le).to(torch.float64).div_(two_f[:, None]).clamp_(max=_BELOW_ONE)
    del lt, le
    if n <= KNOT_LIMIT:
        # every distinct value is a knot; duplicates share their probability
        return RankKnots(srt, prob, cnt_i)

    k = KNOT_LIMIT
    pos = torch.arange(n, device=dev)
    valid = pos[None, :] < cnt_i[:, None]
    first = torch.ones_like(valid)
    first[:, 1:] = srt[:, 1:] != srt[:, :-1]
    first &= valid
    distinct = first.sum(-1)

    # (a) at most K distinct values: compact the distinct values
    slot = torch.cumsum(first, dim=-1).sub_(1)
    slot = torch.where(first & (slot < k), slot, k)
    comp_v = torch.full((w, k + 1), _INF, dtype=torch.float64, device=dev)
    comp_p = torch.full((w, k + 1), 0.5, dtype=torch.float64, device=dev)
    comp_v.scatter_(1, slot, srt)
    comp_p.scatter_(1, slot, prob)
    del slot, first

    last = (cnt_i - 1).clamp_min(0)
    p_first = prob[:, 0]
    p_last = torch.gather(prob, 1, last[:, None])[:, 0]
    z0 = torch.special.ndtri(p_first)
    z1 = torch.special.ndtri(p_last)
    kk = torch.arange(k, dtype=torch.float64, device=dev).div_(k - 1)
    target = torch.special.ndtr(torch.addcmul(z0[:, None], (z1 - z0)[:, None], kk[None, :]))
    prob_s = torch.where(valid, prob, 2.0)
    up = torch.searchsorted(prob_s, target, right=False)
    del prob_s, valid
    up = torch.minimum(up, last[:, None])
    dn = (up - 1).clamp_min_(0)
    p_dn = torch.gather(prob, 1, dn)
    p_up = torch.gather(prob, 1, up)
    pick = torch.where((target - p_dn) < (p_up - target), dn, up)
    pick[:, 0] = 0
    pick[:, k - 1] = last
    sel_v = torch.gather(srt, 1, pick)
    sel_p = torch.gather(prob, 1, pick)

    many = (distinct > k)[:, None]
    values = torch.where(many, sel_v, comp_v[:, :k])
    probs = torch.where(many, sel_p, comp_p[:, :k])
    count = torch.where(distinct > k, k, distinct)
    return RankKnots(values.contiguous(), probs.contiguous(), count)


def rank_apply(x: torch.Tensor, knots: RankKnots, out: torch.Tensor) -> torch.Tensor:
    """Interpolated probability between neighbouring knots, then ``Phi^-1``."""
    kv, kp = knots.values, knots.probs
    top = (knots.count - 1).clamp_min(0)[:, None]
    idx = torch.searchsorted(kv, x, right=True)
    hi_i = torch.minimum(idx, top)
    lo_i = torch.minimum(idx.sub_(1).clamp_min_(0), top)
    v_lo = torch.gather(kv, 1, lo_i)
    v_hi = torch.gather(kv, 1, hi_i)
    p_lo = torch.gather(kp, 1, lo_i)
    p_hi = torch.gather(kp, 1, hi_i)
    same = lo_i == hi_i
    del idx, lo_i, hi_i
    frac = torch.sub(x, v_lo).div_(v_hi.sub_(v_lo))
    p = torch.addcmul(p_lo, frac, p_hi.sub_(p_lo))
    p = torch.where(same, p_lo, p)
    res = torch.special.ndtri(p)
    bad = torch.isnan(x) | (knots.count == 0)[:, None]
    return torch.where(bad, res.new_full((), float("nan")), res, out=out)


def sigma_fit(
    u: torch.Tensor,
    fin: torch.Tensor,
    cnt_i: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower and upper bound ``m2 -/+ T s2`` for a stack ``(O, W, R)``."""
    cnt = cnt_i.to(torch.float64)
    c1 = cnt.clamp_min(1.0)
    uz = torch.where(fin, u, 0.0)
    m1 = uz.sum(-1).div_(c1)
    uz.sub_(m1[..., None]).mul_(fin)
    ss1 = torch.linalg.vector_norm(uz, dim=-1).square_()
    del uz
    s1 = ss1.div_((cnt - 1.0).clamp_min(1.0)).sqrt_().clamp_min_(SIGMA_FLOOR)
    lo1 = m1 - SIGMA_THRESHOLD * s1
    hi1 = m1 + SIGMA_THRESHOLD * s1
    keep = (u >= lo1[..., None]) & (u <= hi1[..., None])
    k = keep.sum(-1).to(torch.float64)
    kz = torch.where(keep, u, 0.0)
    m2 = kz.sum(-1).div_(k.clamp_min(1.0))
    kz.sub_(m2[..., None]).mul_(keep)
    del keep
    ss2 = torch.linalg.vector_norm(kz, dim=-1).square_()
    del kz
    s2 = ss2.div_((k - 1.0).clamp_min(1.0)).sqrt_().clamp_min_(SIGMA_FLOOR)
    some = k >= 1.0
    m2 = torch.where(some, m2, m1)
    s2 = torch.where(some, s2, s1)
    return m2 - SIGMA_THRESHOLD * s2, m2 + SIGMA_THRESHOLD * s2


def sigma_apply_(u: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """In place: ``min(max(x, lo - ln(1+|x|)), hi + ln(1+|x|))``."""
    soft = torch.log1p(u.abs())
    lower = torch.sub(lo[..., None], soft)
    soft.add_(hi[..., None])
    return torch.clamp(u, lower, soft, out=u)
