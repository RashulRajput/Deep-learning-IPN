"""Compare prespecified gas thresholds and refit LASSO at 4 and 5 mL."""
import argparse
import json
import os

import numpy as np
import pandas as pd

from train_radiomics12 import ROOT, ENDPOINTS, load_inputs, run
from run_no_gas_culture_pipeline import bootstrap_auc, metrics


THRESHOLDS = (0.01, 0.10, 0.25, 0.50, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0)
RUNS = {4.0: 'original_culture_or_gas_4ml', 5.0: 'original_culture_or_gas_5ml'}
OLD = 'original_culture_or_gas_0p1ml'
EXCLUDED = os.environ.get('RADIOMICS_SENSITIVITY_CASE', '').strip()
OUT = ROOT / 'results' / 'gas_threshold_sensitivity'


def detector_metrics(cases, threshold):
    culture = cases.original_culture.eq(1)
    flags = cases.gas_volume_ml.ge(threshold)
    tp, tn = int((flags & culture).sum()), int((~flags & ~culture).sum())
    fp, fn = int((flags & ~culture).sum()), int((~flags & culture).sum())
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {'cases': len(cases), 'total_flagged': int(flags.sum()), 'culture_negative_flagged': fp,
            'sensitivity_vs_culture': sensitivity, 'specificity_vs_culture': specificity,
            'balanced_accuracy_vs_culture': (sensitivity + specificity) / 2,
            'agreement': (tp + tn) / len(cases), 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
            'composite_positive_count': int((culture | flags).sum())}


def prepare():
    audit = pd.read_csv(ROOT / 'inputs' / 'endpoint_audit.csv').set_index('case_id', verify_integrity=True)
    train = audit.loc[audit.split.eq('train_cv')]
    test = audit.loc[audit.split.eq('locked_test')]
    if not EXCLUDED:
        raise ValueError('Set RADIOMICS_SENSITIVITY_CASE to a held-out case ID')
    if EXCLUDED not in test.index or (len(train), len(test)) != (95, 44):
        raise ValueError('Unexpected training or test split')
    windows = {'train_cv': train, 'locked_test': test, 'locked_test_without_selected_case': test.drop(EXCLUDED)}
    sweep = pd.DataFrame([{'split': split, 'volume_threshold_ml': threshold, **detector_metrics(cases, threshold)}
                          for split, cases in windows.items() for threshold in THRESHOLDS])
    eligible = sweep.loc[sweep.split.eq('train_cv') & sweep.volume_threshold_ml.ge(.1)]
    selection = eligible.sort_values(['balanced_accuracy_vs_culture', 'specificity_vs_culture',
                                      'volume_threshold_ml'], ascending=False).iloc[0]
    OUT.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(OUT / 'detector_threshold_sweep.csv', index=False)
    columns = ['split', 'original_culture', 'gas_volume_ml', 'gas_interior_volume_ml',
               'workbook_category', 'workbook_note', 'gas_detection_flags']
    flags = audit[columns].copy()
    for volume, name in RUNS.items():
        flags[f'gas_at_{int(volume)}ml'] = audit.gas_volume_ml.ge(volume).astype(int)
        flags[name] = (audit.original_culture.eq(1) | audit.gas_volume_ml.ge(volume)).astype(int)
    flags.to_csv(OUT / 'threshold_case_audit.csv')
    (OUT / 'threshold_study_settings.json').write_text(json.dumps({
        'candidate_thresholds_ml': THRESHOLDS,
        'selection': 'Highest balanced accuracy against original culture on training cases among thresholds at or above 0.1 mL. Ties favor specificity and then a higher threshold.',
        'chosen_threshold_ml': float(selection.volume_threshold_ml),
        'refitted_thresholds_ml': list(RUNS),
        'excluded_case_for_test_sensitivity_only': EXCLUDED,
    }, indent=2) + '\n')
    print(f'Strict threshold selected on training: {selection.volume_threshold_ml:g} mL')


def train_at(volume):
    train, test, audit = load_inputs(ROOT / 'inputs' / 'yao924_features.csv')
    endpoint = RUNS[volume]
    audit[endpoint] = (audit.original_culture.eq(1) | audit.gas_volume_ml.ge(volume)).astype(int)
    ENDPOINTS[endpoint] = f'Original culture or gas at {volume:g} mL'
    run(endpoint, OUT / endpoint, train, test, audit)


def summarize():
    audit = pd.read_csv(ROOT / 'inputs' / 'endpoint_audit.csv').set_index('case_id', verify_integrity=True)
    test_ids = set(audit.index[audit.split.eq('locked_test')])
    all_rows = []
    for volume, endpoint in {0.1: OLD, **RUNS}.items():
        source = ROOT / 'results' / endpoint if endpoint == OLD else OUT / endpoint
        observed = pd.read_csv(source / 'test_metrics.csv', float_precision='round_trip')
        predicted = pd.read_csv(source / 'test_predictions.csv', float_precision='round_trip')
        for entry in observed.itertuples(index=False):
            cases = predicted.loc[predicted.model.eq(entry.model)].set_index('case_id', verify_integrity=True)
            assert set(cases.index) == test_ids
            truth = (audit.loc[cases.index, 'original_culture'].eq(1) |
                     audit.loc[cases.index, 'gas_volume_ml'].ge(volume)).to_numpy(dtype=int)
            np.testing.assert_array_equal(cases.y, truth)
            for frame, scenario in [(cases, 'All 44 test cases'), (cases.drop(EXCLUDED), f'Without {EXCLUDED}')]:
                y, probs = frame.y.to_numpy(dtype=int), frame.probability.to_numpy()
                computed = metrics(y, probs, entry.threshold)
                low, high = bootstrap_auc(y, probs)
                if scenario == 'All 44 test cases':
                    assert np.isclose(computed['auc'], entry.auc)
                    assert computed['true_positives'] == entry.true_positives
                all_rows.append({'volume_threshold_ml': volume, 'scenario': scenario, 'model': entry.model,
                                 'cv_winner': entry.cv_winner, 'cv_auc': entry.cv_auc, 'test_cases': len(frame),
                                 'test_positive': int(y.sum()), 'test_negative': int((y == 0).sum()),
                                 'test_auc_ci_low': low, 'test_auc_ci_high': high,
                                 'cutoff': entry.threshold, **computed})
    summary = pd.DataFrame(all_rows)
    summary.to_csv(OUT / 'lasso_threshold_and_case_sensitivity.csv', index=False)
    display_columns = ['volume_threshold_ml', 'scenario', 'model', 'cv_auc', 'auc',
                       'sensitivity', 'specificity', 'test_positive', 'test_negative']
    print(summary.loc[summary.cv_winner, display_columns].round(4).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--summarize', action='store_true')
    group.add_argument('--train-at', type=float, choices=list(RUNS))
    parser.add_argument('--out', type=type(OUT), default=OUT)
    args = parser.parse_args()
    OUT = args.out
    if args.prepare:
        prepare()
    elif args.summarize:
        summarize()
    else:
        train_at(args.train_at)
