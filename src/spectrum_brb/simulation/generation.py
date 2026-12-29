"""Original SA16 formal generation primitives, with explicit inputs."""
import numpy as np
from spectrum_brb.simulation.kernels import draw_parameters, generate_kernel, constrain
SEVERITIES=("light","mid","severe")
EXPECTED={"amp_error":[2,3,7,11,12,13,14,15,16],"freq_error":[4,5,6],"ref_error":[1,8,9,10]}

def check_routes(cfg):
    for state, numbers in EXPECTED.items():
        actual = [m['fault_module_id'] for m in cfg['modules'] if m['system_state'] == state]
        if actual != [f'SA16_{n:02d}' for n in numbers]:
            raise ValueError('STOP_ROUTE_MISMATCH: '+state)
    if len(cfg['modules']) != 16 or any(m['candidate_subnet'] != m['system_state'] for m in cfg['modules']):
        raise ValueError('STOP_ROUTE_OR_CANDIDATE_MISMATCH')


def stream_key(parent, module, severity, replicate, attempt):
    return [int(parent), int(module), int(severity), int(replicate), int(attempt)]


def sample(m, c, residuals, cfg, split, severity, replicate, attempt):
    module_no = int(m['fault_module_id'][-2:]) if m else 0
    level = SEVERITIES.index(severity)+1 if m else 0
    key = stream_key(cfg['split_seeds'][split], module_no, level, replicate, attempt)
    sequence = np.random.SeedSequence(key)
    fingerprint = sequence.generate_state(8).tobytes().hex()
    rng = np.random.default_rng(sequence)
    strength = float(rng.uniform(*cfg['replicate_strength_range']))
    nuisance = int(rng.integers(0, 2**63-1))
    p = draw_parameters(m,c,cfg['severity_mapping'][severity],strength,nuisance) if m else {}
    kernel, extra = generate_kernel(m,c,p) if m else (c['r'].copy(),{})
    constrained, reasons = constrain(kernel,c,p) if m else (kernel.copy(),[])
    pair = rng.choice(cfg['healthy_residual_parent_pools'][split],2,replace=False)
    weight = float(rng.uniform(.25,.75))
    fraction = cfg['observation']['measurement_residual_fraction']
    noise = fraction*(weight*residuals[pair[0]]+(1-weight)*residuals[pair[1]])
    final = constrained+noise
    if not np.isfinite(kernel).all() or not np.isfinite(final).all(): reasons.append('NONFINITE_FULL_GRID')
    if not np.array_equal(kernel,constrained): reasons.append('STOP_CONSTRAINT_CHANGED_RESPONSE')
    record = dict(parameters=p,auxiliary=extra,strength=strength,stream_key=key,stream_fingerprint=fingerprint,
                  healthy_parent_indices=pair.tolist(),measurement_weight=weight,measurement_fraction=fraction)
    return kernel, constrained, final, record, reasons


def replay(c, residuals, m, record):
    kernel, extra = generate_kernel(m,c,record['parameters']) if m else (c['r'].copy(),{})
    pair = record['healthy_parent_indices']; w = record['measurement_weight']
    noise = record['measurement_fraction']*(w*residuals[pair[0]]+(1-w)*residuals[pair[1]])
    return kernel, kernel+noise
