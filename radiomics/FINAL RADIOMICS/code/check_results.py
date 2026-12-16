"""Reconcile the notebook, fitted models, and exported held-out results."""

import json
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd

from train_final import ENDPOINTS, ROOT, load_inputs


def check_endpoint(folder, endpoint, train, test, labels):
    metrics = pd.read_csv(folder / 'test_metrics.csv', float_precision='round_trip')
    predicted = pd.read_csv(folder / 'test_predictions.csv', float_precision='round_trip')
    cv = pd.read_csv(folder / 'cv_predictions.csv', float_precision='round_trip')
    selection = json.loads((folder / 'final_signature.json').read_text())
    for row in metrics.itertuples(index=False):
        cases = predicted.loc[predicted.model.eq(row.model)].set_index('case_id', verify_integrity=True)
        folds = cv.loc[cv.model.eq(row.model)].set_index('case_id', verify_integrity=True)
        assert cases.index.equals(test.index) and set(folds.index) == set(train.index)
        assert folds.fold.nunique() == 5 and labels.loc[folds.index, endpoint].eq(folds.y).all()
        assert labels.loc[cases.index, endpoint].eq(cases.y).all()
        decision = cases.probability.ge(row.threshold)
        assert decision.astype(int).equals(cases.prediction)
        positive = cases.y.eq(1)
        tp, tn = (decision & positive).sum(), (~decision & ~positive).sum()
        fp, fn = (decision & ~positive).sum(), (~decision & positive).sum()
        assert (tn, fp, fn, tp) == (row.true_negatives, row.false_positives, row.false_negatives, row.true_positives)
        diff = cases.loc[positive, 'probability'].to_numpy()[:, None] - cases.loc[~positive, 'probability'].to_numpy()
        auc = ((diff > 0) + 0.5 * (diff == 0)).mean()
        np.testing.assert_allclose([auc, tp / (tp + fn), tn / (tn + fp), 2 * tp / (2 * tp + fp + fn)],
                                   [row.auc, row.sensitivity, row.specificity, row.f1], rtol=0, atol=1e-12)
        if row.model == 'Extra Trees' or row.cv_winner:
            path = folder / ('extra_trees_model.joblib' if row.model == 'Extra Trees' else 'cv_winner_model.joblib')
            model = joblib.load(path)
            score = model.predict_proba(test[selection['feature_names']])[:, 1]
            np.testing.assert_allclose(score, cases.probability, rtol=0, atol=1e-12)
    return metrics


def render(metrics, audit):
    extra = metrics.query("model == 'Extra Trees'")
    winner = metrics[metrics.cv_winner]
    provenance = json.loads((ROOT / 'inputs' / 'provenance.json').read_text())
    lines = [
        '# Final radiomics experiment', '',
        'This run extracted 924 radiomic features again from the original CT and mask files for all 139 workbook cases. '
        'The cohort includes 111 `good` and 28 `gas` rows from `Sheet1` of the attached workbook. '
        'The inherited split has 95 training cases and 44 internal test cases.', '',
        '[Executed notebook](Final_LASSO_ExtraTrees_139.ipynb) · [Endpoint audit](inputs/endpoint_audit.csv) · '
        '[Cohort counts](inputs/class_counts.csv) · [Extracted features](features/yao924_features.csv) · '
        '[Extraction settings](features/extraction_parameters.json)', '',
        '## Held-out results for Extra Trees', '',
        '| Outcome | Test positive / negative | Features | Training CV AUC | Test AUC (95% CI) | Sens. | Spec. | F1 | TN / FP / FN / TP |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for endpoint, name in ENDPOINTS.items():
        r = extra.loc[extra.endpoint.eq(endpoint)].iloc[0]
        lines.append(f'| {name} | {r.test_positive}/{r.test_negative} | {r.n_features} | {r.cv_auc:.3f} | '
                     f'{r.auc:.3f} ({r.test_auc_ci_low:.3f}–{r.test_auc_ci_high:.3f}) | {r.sensitivity:.1%} | '
                     f'{r.specificity:.1%} | {r.f1:.3f} | '
                     f'{r.true_negatives}/{r.false_positives}/{r.false_negatives}/{r.true_positives} |')
    lines.extend(['', '## Classifiers selected by training CV', '',
                  '| Outcome | CV winner | CV AUC | Test AUC |', '|---|---|---:|---:|'])
    for r in winner.itertuples(index=False):
        lines.append(f'| {ENDPOINTS[r.endpoint]} | {r.model} | {r.cv_auc:.3f} | {r.auc:.3f} |')
    lines.extend(['', '## How labels and features were handled', '',
                  f"The attached workbook's culture values disagreed with the earlier workbook on {provenance['culture_disagreements']} cases. "
                  f"The gas tag and automated CT flag disagreed on {provenance['gas_disagreements']} cases. "
                  'Both sources remain visible in the case audit. The workbook gas tag changes '
                  f"{int((audit.culture_or_workbook_gas - audit.culture).sum())} culture-negative labels, while the automated flag changes "
                  f"{int((audit.culture_or_automated_gas - audit.culture).sum())}.", '',
                  'The radiomics model uses only CT-derived features. The workbook gas tag and automated gas flag are used to '
                  'build outcome labels. With the automated endpoint, the CT scan contributes to both the flag and the radiomics features. '
                  'The workbook tags and automated findings have no completed radiologist adjudication in the saved review files. '
                  'The 44 test cases come from a split previously used in this project.', '',
                  'All feature selection, penalty tuning, model comparisons, and threshold selection used training data. '
                  'Training used five outer CV folds with five inner folds for selecting the LASSO penalty. '
                  'Each test metric was independently reconstructed from the patient predictions. '
                  'Repeat-reader masks were unavailable for ICC.', '', '## Results by outcome', ''])
    for endpoint, name in ENDPOINTS.items():
        prefix = f'results/{endpoint}'
        lines.append(f'- **{name}** · [Metrics]({prefix}/test_metrics.csv) · '
                     f'[Predictions]({prefix}/test_predictions.csv) · [Selected features]({prefix}/selected_features.csv) · '
                     f'[Confusion matrix]({prefix}/extra_trees_confusion_matrix.png) · '
                     f'[ROC and precision–recall]({prefix}/extra_trees_roc_and_precision_recall.png) · '
                     f'[Extra Trees model]({prefix}/extra_trees_model.joblib)')
    lines.extend(['', '## Reproduce', '',
                  'Open the executed notebook. `RETRAIN` repeats the fits in a new output folder and `REEXTRACT` runs the extractor again. '
                  'Run the command below from `/home/rashul/PFC_INFECTION` to rebuild the notebook. '
                  'The package directory `.runtime` contains the pinned NumPy and trimesh versions for this experiment.', '',
                  '```bash',
                  'PYTHONPATH="$PWD/FINAL RADIOMICS/.runtime" python "FINAL RADIOMICS/code/build_notebook.py"',
                  '```', '',
                  '[Training code](code/train_final.py) · [Verification code](code/check_results.py) · '
                  '[Matching code](code/match_workbook.py) · [Extraction code](code/extract_yao924_holdout.py)', ''])
    (ROOT / 'START_HERE.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    train, test, audit = load_inputs(ROOT / 'features' / 'yao924_features.csv')
    tables = [check_endpoint(ROOT / 'results' / name, name, train, test, audit) for name in ENDPOINTS]
    metrics = pd.concat(tables, ignore_index=True)
    notebook = nbformat.read(ROOT / 'Final_LASSO_ExtraTrees_139.ipynb', as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    outputs = [out for cell in code_cells for out in cell.outputs]
    assert all(cell.execution_count for cell in code_cells)
    assert not any(out.output_type == 'error' for out in outputs)
    assert sum('image/png' in out.get('data', {}) for out in outputs) >= 3
    metrics.to_csv(ROOT / 'results' / 'all_metrics.csv', index=False)
    render(metrics, audit)
    columns = ['endpoint', 'model', 'cv_auc', 'auc', 'sensitivity', 'specificity', 'f1', 'n_features']
    print(metrics.loc[metrics.model.eq('Extra Trees') | metrics.cv_winner, columns].round(4).to_string(index=False))
    print(f'Checked {len(code_cells)} executed notebook cells and {len(metrics)} model results.')
