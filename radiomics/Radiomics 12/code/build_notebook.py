"""Build and execute the Radiomics 12 original-culture and gas-audit notebook."""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'Radiomics12_LASSO_Original_Culture_Gas_Audit.ipynb'
ENDPOINTS = ('original_culture', 'original_culture_or_gas_0p1ml')


def markdown(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def build():
    cells = [markdown('# Radiomics 12 · LASSO with original culture labels'), markdown('''
## 1. Define the reference outcome

The primary outcome is the original `Culture` column from `data/culture_inp.xlsx`, where `0` is the study's sterile label and `1` is its infected label. The 139 CT cases and the 95-training and 44-test assignments come from the preceding experiment. Culture stays separate from the CT detector so agreement and disagreement can be measured by case ID. A second analysis adds the stricter automated gas flag to the original culture to show how changing the outcome affects the same LASSO pipeline.
'''), code('''
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, roc_auc_score

get_ipython().run_line_magic('matplotlib', 'inline')
ROOT = Path.cwd().resolve()
if not (ROOT / 'code' / 'train_radiomics12.py').is_file():
    ROOT = ROOT / 'Radiomics 12'
assert (ROOT / 'code' / 'train_radiomics12.py').is_file(), ROOT
INPUTS = ROOT / 'inputs'
RESULTS = ROOT / 'results'
THRESHOLD_RESULTS = RESULTS / 'gas_threshold_sensitivity'
OUTCOMES = {'original_culture': 'Original culture',
            'original_culture_or_gas_0p1ml': 'Original culture or gas ≥ 0.1 mL'}
RETRAIN = False
if RETRAIN:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    RESULTS = ROOT / 'reproductions' / stamp
    THRESHOLD_RESULTS = RESULTS / 'gas_threshold_sensitivity'
    RESULTS.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    runtime = ROOT.parent / 'FINAL RADIOMICS' / '.runtime'
    if runtime.is_dir():
        env['PYTHONPATH'] = str(runtime)
    for outcome in OUTCOMES:
        with (RESULTS / f'{outcome}.log').open('w') as log:
            subprocess.run([sys.executable, '-u', str(ROOT / 'code' / 'train_radiomics12.py'), outcome,
                            '--out', str(RESULTS / outcome)], env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    threshold_code = ROOT / 'code' / 'gas_threshold_sensitivity.py'
    for switches in (['--prepare'], ['--train-at', '4'], ['--train-at', '5'], ['--summarize']):
        subprocess.run([sys.executable, '-u', str(threshold_code), *switches, '--out', str(THRESHOLD_RESULTS)],
                       env=env, check=True)
print(RESULTS)
'''), markdown('''
## 2. Audit the original file and the gas detector

The detector keeps connected pockets of at least 5 mm³ within the collection mask using a threshold below −200 HU. The old scan-level minimum was 10 mm³ (0.01 mL). The revised rule applies a fixed minimum of 100 mm³ (0.1 mL) to the same measured total volume, independent of culture. The 3 mm interior measurement remains a diagnostic field. The workbook column and culture values are preserved in the audit.
'''), code('''
audit = pd.read_csv(INPUTS / 'endpoint_audit.csv').set_index('case_id', verify_integrity=True)
settings = json.loads((INPUTS / 'gas_settings.json').read_text())
raw = pd.read_csv(INPUTS / 'yao924_features.csv').set_index('case_id', verify_integrity=True)
assert raw.shape == (139, 924) and set(raw.index) == set(audit.index)
assert audit.automated_gas_0p1ml.eq(audit.gas_volume_ml.ge(settings['minimum_total_ml'])).all()
assert audit.original_culture_or_gas_0p1ml.eq((audit.original_culture.eq(1) | audit.automated_gas_0p1ml.eq(1)).astype(int)).all()
print(settings['original_culture_source'])
display(pd.Series({key: settings[key] for key in ('hu_candidates_strictly_below', 'minimum_connected_pocket_mm3',
    'old_minimum_total_mm3', 'minimum_total_mm3', 'interior_measurement_mm')}, name='Gas detector setting').to_frame())
print('Cases with different culture values in the original and supplied workbooks')
display(audit.loc[audit.original_culture.ne(audit.culture), ['split', 'original_culture', 'culture']])

def gas_counts(column):
    table = pd.crosstab(audit.original_culture, audit[column]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    return {'Gas flagged': int(table[1].sum()), 'Original culture 0 and gas 0': table.loc[0, 0],
            'Original culture 0 and gas 1': table.loc[0, 1], 'Original culture 1 and gas 0': table.loc[1, 0],
            'Original culture 1 and gas 1': table.loc[1, 1], 'Matches original culture': np.trace(table)}

display(pd.DataFrame({'Old minimum 0.01 mL': gas_counts('previous_automated_gas'),
                      'New minimum 0.1 mL': gas_counts('automated_gas_0p1ml')}))
print('Cases whose combined label changed under the original culture source')
display(audit.loc[audit.original_culture_composite_changed, ['split', 'original_culture', 'gas_volume_ml',
                    'previous_automated_gas', 'automated_gas_0p1ml']].round(5))
'''), markdown('## 3. Reconcile the training and test labels'), code('''
for outcome, name in OUTCOMES.items():
    print(name)
    display(pd.crosstab(audit.split, audit[outcome]).rename(columns={0: 'Negative', 1: 'Positive'}))
'''), markdown('''
## 4. Select features and tune LASSO within training

Median imputation, constant-feature removal, two-sided Mann–Whitney U, standardization, and Pearson filtering occur inside the fitting folds. Inner five-fold CV selects the penalty using minimum average binomial deviance. Each logistic LASSO fit retains the features with nonzero coefficients. Nine classifiers use the chosen signature. Outer training CV ranks the classifiers by AUC and provides the out-of-fold predictions for each cutoff. The same patients are held out in both analyses. The outer training folds are stratified separately for the two outcome definitions.
'''), code('''
stage_keys = ['n_raw', 'n_nonconstant', 'n_mann_whitney', 'n_pearson', 'n_selected', 'lambda_used']
signatures = {outcome: json.loads((RESULTS / outcome / 'final_signature.json').read_text())
              for outcome in OUTCOMES}
display(pd.DataFrame({OUTCOMES[key]: [value[field] for field in stage_keys]
                      for key, value in signatures.items()}, index=stage_keys))
for outcome, name in OUTCOMES.items():
    print(name)
    display(pd.read_csv(RESULTS / outcome / 'selected_features.csv').round(5))
    display(pd.read_csv(RESULTS / outcome / 'fold_feature_counts.csv')
            [['fold', 'fit_cases', 'validation_cases', 'lambda_used', 'n_selected']].round(5))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
for ax, (outcome, name) in zip(axes, OUTCOMES.items()):
    curve = pd.read_csv(RESULTS / outcome / 'lambda_cv_summary.csv')
    ax.errorbar(np.log(curve['lambda']), curve['mean'], yerr=curve['se'], fmt='o-', ms=3, capsize=2)
    lam = signatures[outcome]['lambda_used']
    ax.axvline(np.log(lam), color='#243750', ls='--', label=f'Selected λ {lam:.4g}')
    ax.set(title=name, xlabel='log(λ)', ylabel='Mean validation binomial deviance')
    ax.legend()
plt.show()
'''), markdown('''
## 5. Evaluate the 44 held-out cases

The original-culture results are the primary results. The composite results evaluate a different outcome that includes the CT gas flag. Both are shown on the same case split. AUC intervals resample the positive and negative test cases within each outcome. Sensitivity, specificity, and F1 use the training out-of-fold cutoff.
'''), code('''
metrics = pd.concat([pd.read_csv(RESULTS / outcome / 'test_metrics.csv', float_precision='round_trip')
                     for outcome in OUTCOMES], ignore_index=True)
assert len(metrics) == 18
columns = ['model', 'cv_winner', 'cv_auc', 'auc', 'test_auc_ci_low', 'test_auc_ci_high', 'sensitivity',
           'specificity', 'f1', 'true_negatives', 'false_positives', 'false_negatives', 'true_positives']
for outcome, name in OUTCOMES.items():
    scores = pd.read_csv(RESULTS / outcome / 'test_predictions.csv', float_precision='round_trip')
    results = metrics.loc[metrics.endpoint.eq(outcome)].set_index('model', verify_integrity=True)
    for model, rows in scores.groupby('model'):
        picked = results.loc[model]
        assert len(rows) == 44 and set(rows.case_id) == set(audit.index[audit.split.eq('locked_test')])
        np.testing.assert_array_equal(rows.y, audit.loc[rows.case_id, outcome])
        y = rows.y.to_numpy(dtype=int)
        probabilities = rows.probability.to_numpy()
        decision = probabilities >= picked.threshold
        np.testing.assert_array_equal(decision, rows.prediction)
        assert np.isclose(roc_auc_score(y, probabilities), picked.auc)
        assert tuple(picked[['true_negatives', 'false_positives', 'false_negatives', 'true_positives']]) == (
            (~decision & (y == 0)).sum(), (decision & (y == 0)).sum(),
            (~decision & (y == 1)).sum(), (decision & (y == 1)).sum())
    print(name)
    display(results.reset_index()[columns].round(4))
'''), code('''
fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.7), layout='constrained')
curves, curve_axes = plt.subplots(1, 2, figsize=(11.7, 4.5), layout='constrained')
for ax, (outcome, name) in zip(axes, OUTCOMES.items()):
    winner = metrics.loc[metrics.endpoint.eq(outcome) & metrics.cv_winner].iloc[0]
    saved = pd.read_csv(RESULTS / outcome / 'test_predictions.csv', float_precision='round_trip')
    cases = saved.loc[saved.model.eq(winner.model)].set_index('case_id', verify_integrity=True)
    filename = 'extra_trees_model.joblib' if winner.model == 'Extra Trees' else 'cv_winner_model.joblib'
    model = joblib.load(RESULTS / outcome / filename)
    score = model.predict_proba(raw.loc[cases.index, signatures[outcome]['feature_names']])[:, 1]
    np.testing.assert_allclose(score, cases.probability, atol=1e-12, rtol=0)
    ConfusionMatrixDisplay.from_predictions(cases.y, cases.prediction, labels=[0, 1], ax=ax,
                                            display_labels=['Negative', 'Positive'], cmap='Blues', colorbar=False)
    label = f'{name} · {winner.model}'
    ax.set(title=label, xlabel='Model prediction', ylabel='Reference outcome')
    RocCurveDisplay.from_predictions(cases.y, score, ax=curve_axes[0], name=label)
    PrecisionRecallDisplay.from_predictions(cases.y, score, ax=curve_axes[1], name=label)
curve_axes[0].plot([0, 1], [0, 1], '--', color='#646b72')
curve_axes[0].set(title='ROC for the training-CV winners')
curve_axes[1].set(title='Precision–recall for the training-CV winners')
plt.show()
'''), markdown('''
## 6. Compare higher gas-volume thresholds

The candidate cutoffs were fixed before refitting. The comparison of candidate cutoffs uses balanced accuracy against original culture on the 95 training cases. The chosen threshold among cutoffs at or above 0.1 mL is assessed separately from the original 0.01 mL setting. The 4 and 5 mL experiments repeat the full LASSO selection and classifier fitting on their new composite labels.
'''), code('''
sweep = pd.read_csv(THRESHOLD_RESULTS / 'detector_threshold_sweep.csv')
choice = json.loads((THRESHOLD_RESULTS / 'threshold_study_settings.json').read_text())
training = sweep.loc[sweep.split.eq('train_cv')].copy()
print(f"Chosen stricter cutoff on training: {choice['chosen_threshold_ml']:g} mL")
cols = ['volume_threshold_ml', 'sensitivity_vs_culture', 'specificity_vs_culture',
        'balanced_accuracy_vs_culture', 'culture_negative_flagged', 'total_flagged']
display(training[cols].round(4))
print('Held-out comparison at the original threshold and the two proposed thresholds')
display(sweep.loc[sweep.split.eq('locked_test') & sweep.volume_threshold_ml.isin([.01, .1, 4, 5]), cols].round(4))

fig, ax = plt.subplots(figsize=(7.7, 4.5), layout='constrained')
for key, name in [('sensitivity_vs_culture', 'Sensitivity'), ('specificity_vs_culture', 'Specificity'),
                  ('balanced_accuracy_vs_culture', 'Balanced accuracy')]:
    ax.plot(training.volume_threshold_ml, training[key], 'o-', ms=4, label=name)
ax.set(xscale='log', ylim=(0, 1.02), xlabel='Minimum total measured volume (mL)',
       ylabel='Agreement metric', title='Gas flags compared with original culture in training')
ax.axvline(choice['chosen_threshold_ml'], color='#666970', ls='--', label='Selected stricter cutoff')
ax.legend(ncols=2)
plt.show()
'''), code('''
threshold_cases = pd.read_csv(THRESHOLD_RESULTS / 'threshold_case_audit.csv').set_index('case_id', verify_integrity=True)
negatives = threshold_cases.loc[threshold_cases.original_culture.eq(0) & threshold_cases.gas_at_4ml.eq(1)]
print('Originally culture-negative cases that qualify as positive at 4 mL')
display(negatives[['split', 'gas_volume_ml', 'gas_interior_volume_ml', 'gas_at_5ml']].round(4))

training_cases = threshold_cases.loc[threshold_cases.split.eq('train_cv')]
test_cases = threshold_cases.loc[threshold_cases.split.eq('locked_test')]
assert training_cases.original_culture_or_gas_4ml.equals(training_cases.original_culture_or_gas_5ml)
changed_test = test_cases.loc[test_cases.original_culture_or_gas_4ml.ne(test_cases.original_culture_or_gas_5ml)]
print('The 4 and 5 mL composite labels agree for every training patient.')
print('Test cases with a different composite label at the two thresholds')
display(changed_test[['original_culture', 'gas_volume_ml', 'original_culture_or_gas_4ml',
                      'original_culture_or_gas_5ml']].round(4))

summarized = pd.read_csv(THRESHOLD_RESULTS / 'lasso_threshold_and_case_sensitivity.csv')
threshold_columns = ['volume_threshold_ml', 'model', 'cv_winner', 'cv_auc', 'auc', 'test_positive',
                     'test_negative', 'sensitivity', 'specificity', 'f1']
print('Refitted LASSO classifiers at 4 and 5 mL, with all 44 test cases')
display(summarized.loc[summarized.scenario.eq('All 44 test cases') &
                      summarized.volume_threshold_ml.isin([4, 5]), threshold_columns].round(4))
'''), markdown('''
## 7. Test sensitivity to excluding the selected test case

the selected test case is a held-out case. It is included in the primary results and omitted in this separate sensitivity calculation. Omitting it leaves the fitted models and training-derived decision cutoffs the same. An empty detector quality flag means the script did not record a quality issue for the case.
'''), code('''
display(threshold_cases.loc[[choice['excluded_case_for_test_sensitivity_only']], ['split', 'original_culture', 'workbook_category',
        'gas_volume_ml', 'gas_interior_volume_ml', 'gas_detection_flags']].round(4))
print('Results for the CV-winning model at each threshold')
display(summarized.loc[summarized.cv_winner, ['scenario', *threshold_columns]].round(4))
'''), markdown('''
## 8. Interpretation

The 0.1 mL cutoff removes small measured volumes. Gas flags still disagree with some original culture labels. The automated flag remains part of the reference outcome only in the composite analysis, where radiomics and the flag use the same CT. The held-out cases have been reused in earlier experiments. These results describe this internal cohort.
''')]
    return nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})


def main():
    notebook = build()
    nbf.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            compile(cell.source, '<notebook cell>', 'exec')
    NotebookClient(notebook, timeout=1800, kernel_name='python3',
                   resources={'metadata': {'path': str(ROOT)}}).execute()
    metrics = pd.concat([pd.read_csv(ROOT / 'results' / outcome / 'test_metrics.csv')
                         for outcome in ENDPOINTS], ignore_index=True)
    primary = metrics.loc[metrics.endpoint.eq('original_culture') & metrics.cv_winner].iloc[0]
    notebook.cells[0].source += (f'\n\nWith original culture as the reference, **{primary.model}** ranked first '
                                 f'in training CV and reached **{primary.auc:.3f} test AUC**. The notebook also '
                                 'reports agreement of the gas detector with original culture and the results for '
                                 'the separate 0.1 mL composite outcome.')
    nbf.validate(notebook)
    nbf.write(notebook, NOTEBOOK)
    images = [output for cell in notebook.cells if cell.cell_type == 'code' for output in cell.outputs
              if 'image/png' in output.get('data', {})]
    assert len(images) == 4
    metrics.to_csv(ROOT / 'results' / 'all_original_culture_model_metrics.csv', index=False)
    print(NOTEBOOK)


if __name__ == '__main__':
    main()
