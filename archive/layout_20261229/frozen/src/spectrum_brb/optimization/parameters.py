"""Chapter 4 calibration of the frozen SA16 model; no upstream replacement."""
from types import SimpleNamespace
import numpy as np
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES, local_distribution
from spectrum_brb.inference.routing import rank_routes

STORED_INDICES = tuple(i for i in range(19) if i != 7)
GROUPS = tuple(np.array([MODULE_IDS.index(m) for m in ids]) for ids in ROUTES.values())


def pack(theta):
    x = validate(theta)
    return x[list(STORED_INDICES)].copy()


def expand(coordinates):
    z = np.asarray(coordinates, float)
    if z.shape != (18,):
        raise ValueError('Expected 18 independent coordinates')
    x = np.empty(19)
    x[list(STORED_INDICES)] = z
    x[7] = x[0]
    return x


def validate(theta):
    x = np.asarray(theta, float)
    if x.shape != (19,) or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError('All 19 parameters must be finite and strictly positive')
    if x[0] != x[7]:
        raise ValueError('Attenuator and calibration source must remain tied')
    return x


def project(z):
    z = np.asarray(z, float)
    if z.shape != (18,) or not np.isfinite(z).all():
        raise ValueError('Nonfinite optimizer candidate')
    return expand(np.clip(z, .1, 5.))


def scalar_predict(system, evidence, theta, temperatures):
    # Reuse the exact original prior/evidence/floor calculation. Validation here
    # removes only the box check so w/o-Proj is not silently reprojected.
    x = validate(theta)
    c = SimpleNamespace(values=tuple(x))
    local = {s: local_distribution(s, {m: evidence[m] for m in ids},
             dict.fromkeys(ids, 1./len(ids)), c) for s, ids in ROUTES.items()}
    result = rank_routes(system, {s:v['local_probability'] for s,v in local.items()},
                         temperatures, secondary_lift=False)
    return local, result


def batch_predict(evidence, route_weights, theta, temperatures):
    """Vectorized equivalent of prior*evidence**gamma -> floor -> T -> mixture."""
    x = validate(theta)
    e = np.asarray(evidence, float)
    w = np.asarray(route_weights, float)
    if e.ndim != 2 or e.shape[1] != 16 or w.shape != (len(e), 3):
        raise ValueError('Invalid cached shapes')
    if not np.isfinite(e).all() or (e <= 0).any() or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Invalid cached evidence or route weights')
    local = np.zeros_like(e)
    calibrated = np.zeros_like(e)
    final = np.zeros_like(e)
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        for g, (state, ids) in enumerate(zip(ROUTES, GROUPS)):
            prior = np.full(len(ids), 1./len(ids)) * x[ids]
            prior /= prior.sum()
            raw = prior * e[:, ids] ** x[16+g]
            floored = np.maximum(raw, .005)
            p = floored / floored.sum(axis=1, keepdims=True)
            local[:, ids] = p
            z = np.log(p) / temperatures[state]
            q = np.exp(z-z.max(axis=1, keepdims=True))
            q /= q.sum(axis=1, keepdims=True)
            calibrated[:, ids] = q
            final[:, ids] = q * w[:, g, None]
    if not np.isfinite(final).all():
        raise ValueError('Nonfinite final output')
    return final, local, calibrated


def rankings(final):
    order = np.argsort(-final, axis=1, kind='stable')
    return np.where(np.take_along_axis(final, order, axis=1) > 0, order, -1)


def objective(final, truth, theta, center, rank_mu=.1, alpha_lambda=.05,
              gamma_lambda=.001, margin=.1):
    y = np.asarray(truth, int)
    if set(y) != set(range(16)):
        raise ValueError('Fixed evaluation requires all 16 supported classes')
    p = np.asarray(final, float)
    totals = p.sum(axis=1)
    valid = totals > 0
    if (p < 0).any() or not np.isfinite(p).all() or not np.allclose(totals[valid], 1., atol=1e-12):
        raise ValueError('Invalid final module distribution')
    rank = rankings(p)
    correct = rank[:, 0] == y
    bal = float(np.mean([correct[y == c].mean() for c in range(16)]))
    other = p.copy()
    other[np.arange(len(y)), y] = -np.inf
    true_margin = p[np.arange(len(y)), y] - other.max(axis=1)
    loss_rank = float(np.maximum(0., margin-true_margin).mean())
    diff = validate(theta)-validate(center)
    ra = float(np.square(diff[:16]).sum())
    rg = float(np.square(diff[16:]).sum())
    empirical = 1-bal
    return dict(BalAcc=bal, Top1=float(correct.mean()),
        Top3=float(np.any(rank[:, :3] == y[:, None], axis=1).mean()),
        empirical=empirical, rank_loss=loss_rank, R_alpha=ra, R_gamma=rg,
        weighted_rank=rank_mu*loss_rank, weighted_alpha=alpha_lambda*ra,
        weighted_gamma=gamma_lambda*rg,
        objective=empirical+rank_mu*loss_rank+alpha_lambda*ra+gamma_lambda*rg,
        displacement=float(np.linalg.norm(diff)), no_output=int((~valid).sum()))


def confidence(final, candidate_count):
    """Whole final distribution; entropy normalized by active candidate count."""
    p = np.asarray(final, float)
    totals = p.sum(axis=1)
    valid = totals > 0
    q = np.divide(p, totals[:, None], out=np.zeros_like(p), where=valid[:, None])
    logs = np.zeros_like(q)
    np.log(q, out=logs, where=q > 0)
    h = -(q*logs).sum(axis=1)
    k = np.asarray(candidate_count)
    h = np.divide(h, np.log(np.maximum(k, 2)), out=np.zeros_like(h), where=k > 1)
    s = np.sort(q, axis=1)[:, ::-1]
    result = np.stack([h, s[:, 0]-s[:, 1], s[:, :3].sum(axis=1)], axis=1)
    result[~valid] = np.nan
    return result
