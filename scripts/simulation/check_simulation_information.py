"""Check frozen kernel semantics; never generate a replacement performance dataset."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json, write_json, digest
from spectrum_brb.simulation.generation import check_routes
from spectrum_brb.simulation.kernels import context, draw_parameters, generate_kernel, constrain


def audit(root, output):
    config_path = root/'configs/simulation_source.json'
    source = root/'outputs/simulation/reference/figure_response_source_data.csv'
    config = read_json(config_path)
    check_routes(config)
    frame = pd.read_csv(source)
    scale = config['resolved_scale_db']
    # Only the archived healthy reference and frozen scalar scale are needed.
    # These endpoint probes are not labeled train/development/test samples.
    c = context(dict(frequency=frame.frequency_hz.to_numpy(), rrs=frame.rrs_dbm.to_numpy(),
                     upper=frame.rrs_dbm.to_numpy()+scale, lower=frame.rrs_dbm.to_numpy()-scale))
    np.testing.assert_allclose([c['S'], c['df']], [scale, config['resolved_grid_step_hz']], rtol=1e-12)
    rows, equivalences = [], []
    flat = {'SA16_01', 'SA16_07', 'SA16_08', 'SA16_13', 'SA16_14', 'SA16_15'}
    strengths = [config['replicate_strength_range'][0], 1.0, config['replicate_strength_range'][1]]
    for module in config['modules']:
        for severity, factor in config['severity_mapping'].items():
            for strength in strengths:
                parameters = draw_parameters(module, c, factor, strength, 0)
                y, _ = generate_kernel(module, c, parameters)
                constrained, reasons = constrain(y, c, parameters)
                assert not reasons and np.array_equal(y, constrained), (module['fault_module_id'], reasons)
                residual = y[2:-2]-c['r'][2:-2]
                ptp = float(np.ptp(residual))
                if module['fault_module_id'] in flat:
                    assert ptp < 1e-10
                rows.append(dict(module_id=module['fault_module_id'], module_name=module['module_name'],
                    kernel=module['kernel_name'], severity=severity, strength=strength,
                    parameter_value=parameters['value'], residual_mean_db=float(residual.mean()),
                    residual_ptp_db=ptp, residual_shape_std_db=float(residual.std()),
                    constant_offset=ptp < 1e-10, constraint_changed_response=False))
    modules = {m['fault_module_id']: m for m in config['modules']}
    for severity, factor in config['severity_mapping'].items():
        for strength in strengths:
            responses = [generate_kernel(modules[mid], c, draw_parameters(modules[mid], c, factor, strength, 0))[0]
                         for mid in ('SA16_01', 'SA16_08')]
            difference = float(np.max(abs(responses[0]-responses[1])))
            assert difference < 1e-10
            equivalences.append(dict(severity=severity, strength=strength, max_abs_difference_db=difference))
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(output/'kernel_probes.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(equivalences).to_csv(output/'shared_evidence_check.csv', index=False, encoding='utf-8-sig')
    sources = [config_path, source, root/'src/spectrum_brb/simulation/kernels.py',
               root/'src/spectrum_brb/simulation/generation.py', Path(__file__).resolve()]
    write_json(output/'scope.json', dict(kind='Deterministic kernel consistency probes, not a new accuracy experiment',
        probes=len(rows), parameter_selection='Three predefined severities and lower/mid/upper frozen strength',
        nuisance_seed=0, measurement_noise=False, scale_source='Frozen healthy scale; no fitting',
        constant_offset_modules=sorted(flat), matched_attenuator_calibrator_checks=len(equivalences),
        prediction_or_optimization_run=False, training_dataset_replaced=False, development_read=False,
        reserved_evaluation_read=False, conclusion='No response constraint mismatch found in these probes; not an exhaustive proof of simulator validity',
        limitation='Identical shape does not imply identical amplitude distributions or a bound on achievable Top-k accuracy',
        sources=[dict(path=str(p.relative_to(root)), sha256=digest(p)) for p in sources]))
    print(f'{len(rows)} frozen kernel probes passed; {len(equivalences)} shared-evidence checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.root.resolve(), args.output.resolve())
