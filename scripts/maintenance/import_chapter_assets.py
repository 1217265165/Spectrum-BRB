"""Import explicitly selected chapter artifacts; never open reserved observations."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    source = a.workspace.resolve()
    manifest_path = root / 'docs/source_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    entries = {r['destination']: r for r in manifest}
    def copy(src, dst):
        assert src.is_file(), src
        assert src.name not in {'formal_curves.npz', 'test_manifest.csv', 'features_test.csv'}
        target = root / dst
        if target.exists() and target.read_bytes() != src.read_bytes():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        entries[dst] = dict(source=src.relative_to(source).as_posix(), destination=dst,
                            original_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                            published_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                            change='Exact archived artifact; chapter isolation')
    stats = source / 'Output/ch2_sa16_statistics_20261027_160916'
    paper = source / 'Output/ch2_sa16_paper_final_20261027_165154'
    for name in ['figure_response_source_data.csv', 'figure_representative_indices.csv',
                 'training_quality_metrics.csv', 'boxplot_statistics.csv',
                 'table1_3_healthy_residual_statistics.csv']:
        copy(stats/name, 'outputs/simulation/reference/'+name)
    for stem in ['figure2_8_healthy_and_abnormal', 'figure2_9_quality_distributions', 'figure2_10_module_residuals']:
        for ext in ['svg', 'pdf', 'png']:
            copy(paper/(stem+'.'+ext), 'outputs/chapters/chapter2/figures/'+stem+'.'+ext)
    route = source / 'Output/sa16_route_revision_20261031_235033'
    for path in (route/'tables').glob('*.csv'):
        copy(path, 'outputs/chapters/chapter3/tables/'+path.name)
    for name in ['validation_system.csv', 'validation_modules_selected.csv', 'validation_route_predictions.csv',
                 'all_module_stage_scores.csv']:
        copy(route/'predictions'/name, 'outputs/chapters/chapter3/predictions/'+name)
    for path in (route/'figure_source_data').glob('*.csv'):
        copy(path, 'outputs/chapters/chapter3/figure_source_data/'+path.name)
    for path in (route/'figures').iterdir():
        if path.suffix in ['.svg', '.pdf', '.png'] and '_preview' not in path.stem:
            copy(path, 'outputs/chapters/chapter3/figures/'+path.name)
    for name in ['pre_run_protocol.json', 'selected_model_hash.json']:
        copy(route/'config'/name, 'outputs/chapters/chapter3/config/'+name)
    formal = source / 'Output/sa16_formal_934_20261026_220048'
    copy(formal/'validation_manifest.csv', 'data/development/manifest.csv')
    copy(formal/'data_isolation_report.json', 'outputs/simulation/reference/archived_isolation.json')
    copy(source/'Output/sa16_ch3_formal_20261030_165642/features_validation.csv', 'data/development/features.csv')
    manifest_path.write_bytes((json.dumps(list(entries.values()), ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
    print(json.dumps(dict(manifest_entries=len(entries), test_observations_opened=False)))


if __name__ == '__main__':
    main()
