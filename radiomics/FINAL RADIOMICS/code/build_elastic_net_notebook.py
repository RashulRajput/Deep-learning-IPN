"""Build the standalone Elastic Net comparison notebook."""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'Elastic_Net_Culture_or_Automated_Gas_139.ipynb'
RESULTS = ROOT / 'results' / 'elastic_net_culture_or_automated_gas'


def markdown(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def build():
    cells = [markdown('# Elastic Net for culture or automated CT gas'), markdown('''
## 1. Compare the feature selectors

The case IDs, 95-training and 44-test split, culture-or-automated-gas endpoint, 924 radiomic measurements, and classifier settings match the LASSO experiment. Within each training fit, the initial feature screen still uses median imputation, constant-feature removal, Mann–Whitney U, and Pearson correlation filtering. Elastic Net replaces logistic LASSO at the final selection stage.

Inner five-fold CV compares L1 fractions of 0.25, 0.50, and 0.75 on the original penalty grid. We select the combination with the lowest mean binomial deviance that yields a nonempty signature. The chosen model then keeps features with nonzero coefficients. Nine classifiers use the same signature within each training fold. Extra Trees remains the prespecified reference classifier. Five outer folds estimate model AUC and supply the probabilities used to set the cutoff.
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
if not (ROOT / 'code' / 'train_elastic_net.py').is_file():
    ROOT = ROOT / 'FINAL RADIOMICS'
assert (ROOT / 'code' / 'train_elastic_net.py').is_file(), ROOT
BASELINE = ROOT / 'reproductions' / '20261216T055905Z' / 'culture_or_automated_gas'
RESULTS = ROOT / 'results' / 'elastic_net_culture_or_automated_gas'
COMPARISON = ROOT / 'results' / 'elastic_net_classifier_comparison'
ENDPOINT = 'culture_or_automated_gas'
RETRAIN = False
if RETRAIN:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    RESULTS = ROOT / 'reproductions' / stamp / 'elastic_net_culture_or_automated_gas'
    COMPARISON = RESULTS.parent / 'classifier_comparison'
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if (ROOT / '.runtime').is_dir():
        environment['PYTHONPATH'] = str(ROOT / '.runtime')
    with (RESULTS.parent / 'elastic_net.log').open('w') as log:
        subprocess.run([sys.executable, '-u', str(ROOT / 'code' / 'train_elastic_net.py'), '--out', str(RESULTS)],
                       env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (RESULTS.parent / 'classifier_comparison.log').open('w') as log:
        subprocess.run([sys.executable, '-u', str(ROOT / 'code' / 'compare_elastic_net_classifiers.py'),
                        '--elastic-source', str(RESULTS), '--out', str(COMPARISON)], env=environment,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
print(RESULTS)
'''), markdown('''
## 2. Verify the cohort and reference label

A positive culture or an automated CT gas flag makes the composite label positive. The culture column retains the workbook value.
'''), code('''
audit = pd.read_csv(ROOT / 'inputs' / 'endpoint_audit.csv').set_index('case_id', verify_integrity=True)
raw = pd.read_csv(ROOT / 'features' / 'yao924_features.csv').set_index('case_id', verify_integrity=True)
assert raw.shape == (139, 924) and set(audit.index) == set(raw.index)
assert (audit[ENDPOINT] == (audit.culture.eq(1) | audit.automated_gas.eq(1)).astype(int)).all()
display(pd.crosstab(audit.split, audit[ENDPOINT]).rename(columns={0: 'Negative', 1: 'Positive'}))
print(f'{len(raw)} cases, {raw.shape[1]} radiomic inputs')
'''), markdown('## 3. Inspect Elastic Net tuning and the final selected features'), code('''
signature = json.loads((RESULTS / 'final_signature.json').read_text())
baseline_signature = json.loads((BASELINE / 'final_signature.json').read_text())
counts = ['n_raw', 'n_nonconstant', 'n_mann_whitney', 'n_pearson', 'n_selected']
stages = ['Raw', 'Nonconstant', 'Mann–Whitney p < 0.05', 'After Pearson', 'Selected features']
display(pd.DataFrame({'Elastic Net': [signature[k] for k in counts],
                      'LASSO': [baseline_signature[k] for k in counts]}, index=stages))
folds = pd.read_csv(RESULTS / 'fold_feature_counts.csv')
display(folds[['fold', 'n_pearson', 'n_selected', 'lambda_used', 'l1_ratio_used', 'lambda_selection']].round(4))
selected = pd.read_csv(RESULTS / 'selected_features.csv').set_index('feature')
selected['Also selected by LASSO'] = selected.index.isin(baseline_signature['feature_names'])
print(f"Final L1 fraction {signature['l1_ratio_used']:.2f}, λ {signature['lambda_used']:.5f}.")
display(selected.round(5))
'''), code('''
grid = pd.read_csv(RESULTS / 'inner_cv_deviance.csv')
grid = grid.groupby(['l1_ratio', 'lambda']).binomial_deviance.agg(['mean', 'sem']).reset_index()
path = pd.read_csv(RESULTS / 'coefficient_path.csv').set_index('feature')
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
for ratio, values in grid.groupby('l1_ratio'):
    axes[0].plot(np.log(values['lambda']), values['mean'], marker='.', label=f'L1 fraction {ratio:.2f}')
axes[0].set(title='Inner CV for λ and L1 fraction', xlabel='log(λ)', ylabel='Mean binomial deviance')
axes[0].legend()
x = np.log(path.columns.astype(float))
axes[1].plot(x, path.to_numpy().T, color='#c1cbd6', alpha=.5)
axes[1].plot(x, path.loc[selected.index].to_numpy().T, linewidth=1.2)
axes[1].set(title='Coefficient paths at selected L1 fraction', xlabel='log(λ)', ylabel='Standardized coefficient')
for ax in axes:
    ax.axvline(np.log(signature['lambda_used']), ls='--', color='#223348')
plt.show()
'''), markdown('''
## 4. Compare nine classifiers on the same cases

The metrics below pair each classifier with its own LASSO baseline. Decision thresholds for each run were determined from training out-of-fold probabilities. The bootstrap interval in the next cell resamples the same held-out positives and negatives for both selectors.
'''), code('''
elastic = pd.read_csv(COMPARISON / 'elastic_net' / 'test_metrics.csv', float_precision='round_trip').set_index('model', verify_integrity=True)
lasso = pd.read_csv(COMPARISON / 'lasso' / 'test_metrics.csv', float_precision='round_trip').set_index('model', verify_integrity=True)
comparison = pd.DataFrame({'LASSO CV AUC': lasso.cv_auc, 'Elastic Net CV AUC': elastic.cv_auc,
                           'LASSO test AUC': lasso.auc, 'Elastic Net test AUC': elastic.auc,
                           'Test AUC change': elastic.auc - lasso.auc})
comparison = comparison.sort_values('Elastic Net CV AUC', ascending=False)
display(comparison.round(4))
display(elastic[['cv_winner', 'test_auc_ci_low', 'test_auc_ci_high', 'average_precision', 'threshold',
                 'sensitivity', 'specificity', 'accuracy', 'balanced_accuracy', 'f1', 'true_negatives',
                 'false_positives', 'false_negatives', 'true_positives']].round(4))
for selector, result in [('Elastic Net', elastic), ('LASSO', lasso)]:
    selected_model = result.loc[result.cv_winner].iloc[0]
    print(f'{selector} CV winner: {selected_model.name} (CV AUC {selected_model.cv_auc:.3f}, test AUC {selected_model.auc:.3f})')

fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.6), sharey=True, layout='constrained')
y = np.arange(len(comparison))
for ax, sample in zip(axes, ['CV', 'test']):
    ax.scatter(comparison[f'LASSO {sample} AUC'], y + 0.11, color='#3b5c99', label='LASSO')
    ax.scatter(comparison[f'Elastic Net {sample} AUC'], y - 0.11, color='#b65b2a', label='Elastic Net')
    ax.axvline(0.5, color='#7a7a7a', ls='--', linewidth=0.8)
    ax.set(xlim=(0.45, 1), xlabel='ROC AUC', title=f'{sample.title()} comparison')
    ax.grid(axis='x', alpha=0.2)
axes[0].set_yticks(y, comparison.index)
axes[0].invert_yaxis()
axes[1].legend(loc='lower right')
plt.show()
'''), code('''
def scores_for(folder, name):
    rows = pd.read_csv(folder / 'test_predictions.csv', float_precision='round_trip')
    return rows.loc[rows.model.eq(name)].set_index('case_id', verify_integrity=True).sort_index()

baseline_extra = scores_for(BASELINE, 'Extra Trees')
new_extra = scores_for(RESULTS, 'Extra Trees')
assert baseline_extra.index.equals(new_extra.index) and baseline_extra.y.equals(new_extra.y)
assert set(new_extra.index) == set(audit.index[audit.split.eq('locked_test')])
assert new_extra.y.equals(audit.loc[new_extra.index, ENDPOINT])
labels = new_extra.y.to_numpy(dtype=int)
positive_indices = np.flatnonzero(labels == 1)
negative_indices = np.flatnonzero(labels == 0)
rng = np.random.default_rng(42)
positive_draws = rng.choice(len(positive_indices), (4000, len(positive_indices)), replace=True)
negative_draws = rng.choice(len(negative_indices), (4000, len(negative_indices)), replace=True)

def resampled_auc(score):
    pairs = score[positive_indices, None] - score[None, negative_indices]
    concordance = (pairs > 0) + 0.5 * (pairs == 0)
    return concordance[positive_draws[:, :, None], negative_draws[:, None, :]].mean(axis=(1, 2))

changes = resampled_auc(new_extra.probability.to_numpy()) - resampled_auc(baseline_extra.probability.to_numpy())
low, high = np.percentile(changes, [2.5, 97.5])
print(f'Extra Trees paired AUC change: {comparison.loc["Extra Trees", "Test AUC change"]:+.3f}')
print(f'Paired bootstrap 95% interval: {low:+.3f} to {high:+.3f}')
'''), markdown('## 5. Verify and plot the final Extra Trees model'), code('''
model = joblib.load(RESULTS / 'extra_trees_model.joblib')
score = model.predict_proba(raw.loc[new_extra.index, signature['feature_names']])[:, 1]
np.testing.assert_allclose(score, new_extra.probability, atol=1e-12, rtol=0)
cutoff = elastic.loc['Extra Trees', 'threshold']
np.testing.assert_array_equal(score >= cutoff, new_extra.prediction)
assert np.isclose(elastic.loc['Extra Trees', 'auc'], roc_auc_score(labels, score))

fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), layout='constrained')
for ax, label, predictions in zip(axes, ['LASSO', 'Elastic Net'], [baseline_extra, new_extra]):
    ConfusionMatrixDisplay.from_predictions(labels, predictions.prediction, labels=[0, 1], ax=ax, cmap='Blues',
                                            display_labels=['Negative', 'Positive'], colorbar=False)
    ax.set(title=f'{label} + Extra Trees', xlabel='Model prediction', ylabel='Reference label')

curves, curve_axes = plt.subplots(1, 2, figsize=(10.8, 4.5), layout='constrained')
for name, values in [('LASSO', baseline_extra.probability), ('Elastic Net', new_extra.probability)]:
    RocCurveDisplay.from_predictions(labels, values, ax=curve_axes[0], name=name)
    PrecisionRecallDisplay.from_predictions(labels, values, ax=curve_axes[1], name=name)
curve_axes[0].plot([0, 1], [0, 1], '--', color='#646b72')
curve_axes[0].set(title='Extra Trees ROC on the internal test')
curve_axes[1].set(title='Extra Trees precision–recall on the internal test')
plt.show()
'''), markdown('''
## 6. Interpret the comparison

The 44 test cases were used in previous experiments, and nine are negative under this label. The automated gas flag and the radiomic inputs come from the same CT scan. The test measures discrimination of the combined outcome in this internal cohort.
''')]
    return nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})


def main():
    notebook = build()
    nbf.validate(notebook)
    NotebookClient(notebook, timeout=1800, kernel_name='python3',
                   resources={'metadata': {'path': str(ROOT)}}).execute()
    results = pd.read_csv(RESULTS / 'test_metrics.csv').set_index('model')
    extra = results.loc['Extra Trees']
    expanded = pd.read_csv(ROOT / 'results' / 'elastic_net_classifier_comparison' / 'elastic_net' / 'test_metrics.csv')
    best_test = expanded.loc[expanded.auc.idxmax()]
    notebook.cells[0].source += (f'\n\nElastic Net selected **{int(extra.n_features)} features** in the final fit. '
                                 f'Among nine classifiers, **{best_test.model}** had the highest observed test AUC '
                                 f'(**{best_test.auc:.3f}**) on the 44 held-out cases. **Extra Trees** ranked first '
                                 f'in training CV and reached **{extra.auc:.3f} test AUC**.')
    nbf.validate(notebook)
    nbf.write(notebook, NOTEBOOK)
    images = [output for cell in notebook.cells if cell.cell_type == 'code' for output in cell.outputs
              if 'image/png' in output.get('data', {})]
    assert len(images) == 4
    print(NOTEBOOK)


if __name__ == '__main__':
    main()
