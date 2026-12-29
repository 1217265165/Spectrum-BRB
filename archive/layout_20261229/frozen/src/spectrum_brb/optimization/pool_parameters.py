"""Six-coordinate pooling/sensitivity calibration with immutable priors."""
import numpy as np


def initial_coordinates(center):
    center = np.asarray(center, float)
    if center.shape != (19,) or not np.isfinite(center).all():
        raise ValueError('Expected finite 19-slot baseline')
    return np.r_[np.zeros(3), center[16:]]


def decode(coordinates, center):
    z = np.asarray(coordinates, float)
    if z.shape != (6,) or not np.isfinite(z).all():
        raise ValueError('Expected six finite coordinates: rho then gamma')
    x = np.asarray(center, float).copy()
    initial_coordinates(x)
    if np.any(x <= 0) or x[0] != x[7]:
        raise ValueError('Invalid frozen priors or binding')
    rho = np.clip(z[:3], 0., 1.)
    x[16:] = np.clip(z[3:], .1, 5.)
    return x, rho, np.r_[rho, x[16:]]


def comparison_key(row):
    return (0 if row['feasible'] else 1,
            0. if row['feasible'] else row['normalized_deficit'],
            row['objective'], row['evaluation'])


def advancement(baseline, runs, selected_seed):
    """No seed is chosen by holdout; this only tests a frozen selection."""
    chosen = next(r for r in runs if r['seed'] == selected_seed)
    average1 = sum(r['Top1_hits'] for r in runs) / len(runs)
    average3 = sum(r['Top3_hits'] for r in runs) / len(runs)
    selected_ok = (chosen['Top1_hits'] >= baseline['Top1_hits'] and
                   chosen['Top3_hits'] > baseline['Top3_hits'])
    average_ok = (average1 >= baseline['Top1_hits'] and
                  average3 > baseline['Top3_hits'])
    return dict(passed=selected_ok and average_ok, selected_ok=selected_ok,
                all_seed_average_ok=average_ok, mean_Top1_hits=average1,
                mean_Top3_hits=average3, selected_seed=selected_seed)
