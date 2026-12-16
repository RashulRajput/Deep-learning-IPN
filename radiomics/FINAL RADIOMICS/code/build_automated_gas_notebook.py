"""Build the standalone notebook for the culture-or-automated-gas endpoint."""

from pathlib import Path

import nbformat as nbf
import pandas as pd
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
RUN = Path('reproductions/20261216T055905Z/culture_or_automated_gas')
NOTEBOOK = ROOT / 'Final_Culture_or_Automated_Gas_139.ipynb'


def markdown(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def build():
    cells = [markdown('# Culture or automated CT gas'), markdown('''
## 1. Set up the experiment

This notebook covers the 139 CT cases selected from the workbook's `good` and `gas` rows. For this experiment, the reference label is positive when the workbook culture is positive or the CT detector flags gas. The input features are the 924 extracted radiomic measurements. The original 95-training and 44-test case assignments come from the earlier internal split.
'''), code(f'''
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
if not (ROOT / 'code' / 'train_final.py').is_file():
    ROOT = ROOT / 'FINAL RADIOMICS'
assert (ROOT / 'code' / 'train_final.py').is_file(), ROOT
INPUTS = ROOT / 'inputs'
FEATURES = ROOT / 'features' / 'yao924_features.csv'
RESULTS = ROOT / {str(RUN)!r}
ENDPOINT = 'culture_or_automated_gas'
RERUN_EXTRACTION = False
RERUN_TRAINING = False
environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='1')
if (ROOT / '.runtime').is_dir():
    environment['PYTHONPATH'] = str(ROOT / '.runtime')
stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
print(f'Saved experiment: {{RESULTS}}')
'''), markdown('''
## 2. Match the scans, masks, culture results, and gas flags

The saved case audit joins the source workbook, CT and mask manifest, and automated detector output by case ID. The detector counted connected voxels below −200 HU within the collection mask, kept pockets of at least 5 mm³, and flagged a case at a total of 10 mm³ or more. Gas volume within 3 mm of the mask boundary contributed to the flag. The detector findings are unreviewed.
'''), code('''
audit = pd.read_csv(INPUTS / 'endpoint_audit.csv').set_index('case_id', verify_integrity=True)
manifest = pd.read_csv(INPUTS / 'extraction_manifest.csv').set_index('case_id', verify_integrity=True)
provenance = json.loads((INPUTS / 'provenance.json').read_text())
assert len(audit) == 139 and set(audit.index) == set(manifest.index)
assert audit[['culture', 'automated_gas', ENDPOINT]].isin([0, 1]).all().all()
assert (audit[ENDPOINT] == (audit.culture.eq(1) | audit.automated_gas.eq(1)).astype(int)).all()
print(f"Culture source: {provenance['culture_source']}")
print(f"Automated flags: {provenance['automated_gas_source']}")
display(audit.groupby(['split', 'culture', 'automated_gas', ENDPOINT]).size().rename('Cases').reset_index())
display(pd.crosstab(audit.split, audit[ENDPOINT]).rename(columns={0: 'Negative', 1: 'Positive'}))
print(f'Gas flags: {int(audit.automated_gas.sum())} of {len(audit)}')
print(f'Culture-negative cases reclassified by the gas flag: {int((audit[ENDPOINT] - audit.culture).sum())}')
'''), markdown('''
## 3. Review the feature extraction

The packaged feature table was extracted afresh from the original CT and mask files using PyRadiomics, with 3 mm isotropic resampling and 3D feature calculations. The source manifests and extraction parameters are saved in the project folder. Set `RERUN_EXTRACTION` in the setup cell to launch a new extraction and train on its output.
'''), code('''
if RERUN_EXTRACTION:
    new_features = ROOT / 'reproductions' / stamp / 'features'
    new_features.mkdir(parents=True, exist_ok=False)
    with (new_features / 'extraction.log').open('w') as log:
        subprocess.run([sys.executable, str(ROOT / 'code' / 'extract_yao924_holdout.py'),
                        '--manifest', str(INPUTS / 'extraction_manifest.csv'), '--out', str(new_features),
                        '--split', 'all', '--workers', '14'], env=environment, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    FEATURES = new_features / 'yao924_features.csv'

raw = pd.read_csv(FEATURES).set_index('case_id', verify_integrity=True)
assert raw.shape == (139, 924) and set(raw.index) == set(audit.index)
protocol = json.loads((FEATURES.parent / 'extraction_parameters.json').read_text())
display(pd.Series(protocol['settings'], name='Extraction setting').to_frame())
print('Image types:', ', '.join(protocol['image_types']))
print(f'Feature table: {raw.shape[0]} cases × {raw.shape[1]} features. Missing values: {int(raw.isna().sum().sum())}.')
'''), markdown('''
## 4. Fit the models with nested cross-validation

Within each training fold, the pipeline fits median imputation, removes constant features, applies the two-sided Mann–Whitney U screen at p < 0.05, and drops redundant features at absolute Pearson r > 0.90. Inner five-fold cross-validation tunes the logistic LASSO penalty by mean binomial deviance. Extra Trees, LightGBM, KNN, and SVM use the selected radiomics signature. Five outer folds estimate training CV AUC and produce out-of-fold probabilities. Each model's cutoff maximizes Youden J over cutoff values of at least 0.50. The held-out cases enter only the final scoring step.

The notebook loads the verified single-endpoint rerun by default. Set `RERUN_TRAINING` to fit the same pipeline again and save its outputs in a new folder.
'''), code('''
if RERUN_TRAINING or RERUN_EXTRACTION:
    RESULTS = ROOT / 'reproductions' / stamp / ENDPOINT
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with (RESULTS.parent / 'run.log').open('w') as log:
        subprocess.run([sys.executable, '-u', str(ROOT / 'code' / 'train_final.py'), ENDPOINT,
                        '--features', str(FEATURES), '--out', str(RESULTS)], env=environment,
                       stdout=log, stderr=subprocess.STDOUT, check=True)

folds = pd.read_csv(RESULTS / 'fold_feature_counts.csv')
cv = pd.read_csv(RESULTS / 'cv_model_comparison.csv')
metrics = pd.read_csv(RESULTS / 'test_metrics.csv', float_precision='round_trip')
display(folds[['fold', 'fit_cases', 'validation_cases', 'n_nonconstant', 'n_mann_whitney', 'n_pearson',
               'n_selected', 'lambda_used']].round(4))
display(cv.round(4))
'''), markdown('## 5. Inspect the LASSO signature'), code('''
signature = json.loads((RESULTS / 'final_signature.json').read_text())
stages = ['n_raw', 'n_nonconstant', 'n_mann_whitney', 'n_pearson', 'n_selected']
stage_names = ['Raw', 'Nonconstant', 'Mann–Whitney p < 0.05', 'After Pearson', 'After LASSO']
display(pd.Series(dict(zip(stage_names, [signature[key] for key in stages])), name='Features').to_frame())
selected = pd.read_csv(RESULTS / 'selected_features.csv').set_index('feature')
display(selected.round(5))
curve = pd.read_csv(RESULTS / 'lambda_cv_summary.csv')
path = pd.read_csv(RESULTS / 'coefficient_path.csv').set_index('feature')
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
axes[0].errorbar(np.log(curve['lambda']), curve['mean'], yerr=curve['se'], fmt='o-', ms=3, capsize=2)
axes[0].set(xlabel='log(λ)', ylabel='Mean binomial deviance', title='Inner five-fold CV')
path_x = np.log(path.columns.astype(float))
axes[1].plot(path_x, path.to_numpy().T, color='#b7c3d1', alpha=.55)
axes[1].plot(path_x, path.loc[selected.index].to_numpy().T, linewidth=1.2)
axes[1].set(xlabel='log(λ)', ylabel='Standardized coefficient', title='LASSO coefficient paths')
for ax in axes:
    ax.axvline(np.log(signature['lambda_used']), ls='--', color='#253449', label='Selected λ')
    ax.legend()
plt.show()
'''), markdown('''
## 6. Evaluate the 44 held-out cases

Extra Trees is shown as the prespecified reference classifier. The model ranked first by training CV is also shown. AUC confidence intervals are stratified bootstrap intervals over the held-out patients.
'''), code('''
result_columns = ['model', 'cv_winner', 'cv_auc', 'auc', 'test_auc_ci_low', 'test_auc_ci_high',
                  'average_precision', 'sensitivity', 'specificity', 'accuracy', 'balanced_accuracy', 'f1']
display(metrics[result_columns].round(4))
winner = metrics.loc[metrics.cv_winner, 'model'].iloc[0]
highlights = list(dict.fromkeys(['Extra Trees', winner]))
display(metrics.loc[metrics.model.isin(highlights), ['model', 'threshold', 'precision', 'negative_predictive_value',
        'true_negatives', 'false_positives', 'false_negatives', 'true_positives']].round(4))

predictions = pd.read_csv(RESULTS / 'test_predictions.csv', float_precision='round_trip')
fig, axes = plt.subplots(1, len(highlights), figsize=(4.7 * len(highlights), 4.3), layout='constrained')
roc_fig, curves = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
for ax, model_name in zip(np.atleast_1d(axes), highlights):
    picked = metrics.loc[metrics.model.eq(model_name)].iloc[0]
    scores = predictions.loc[predictions.model.eq(model_name)].set_index('case_id', verify_integrity=True)
    assert set(scores.index) == set(audit.index[audit.split.eq('locked_test')])
    np.testing.assert_array_equal(scores.y, audit.loc[scores.index, ENDPOINT])
    model_file = 'extra_trees_model.joblib' if model_name == 'Extra Trees' else 'cv_winner_model.joblib'
    model = joblib.load(RESULTS / model_file)
    reproduced = model.predict_proba(raw.loc[scores.index, signature['feature_names']])[:, 1]
    np.testing.assert_allclose(reproduced, scores.probability, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(reproduced >= picked.threshold, scores.prediction)
    assert np.isclose(roc_auc_score(scores.y, reproduced), picked.auc)
    ConfusionMatrixDisplay.from_predictions(scores.y, scores.prediction, labels=[0, 1], ax=ax,
                                            display_labels=['Negative', 'Positive'], cmap='Blues', colorbar=False)
    ax.set(title=f'{model_name} | Cutoff {picked.threshold:.3f}', xlabel='Model prediction', ylabel='Reference label')
    RocCurveDisplay.from_predictions(scores.y, reproduced, name=model_name, ax=curves[0])
    PrecisionRecallDisplay.from_predictions(scores.y, reproduced, name=model_name, ax=curves[1])
curves[0].plot([0, 1], [0, 1], '--', color='#62666c', linewidth=1)
curves[0].set(title='Internal test ROC curves')
curves[1].set(title='Internal test precision–recall curves')
plt.show()
print('Verified the saved probabilities, labels, cutoffs, and AUCs for both highlighted models.')
'''), markdown('''
## 7. Interpret the results

The CT contributes to both the radiomic input features and the automated portion of the reference label. The test AUC therefore measures prediction of this composite outcome. The nine negative test cases limit the precision of the specificity estimate, and the internal split has been used in earlier experiments. There was one segmentation per case, so repeat-reader ICC filtering was unavailable.

The run folder contains fitted models, fold-specific feature lists, training and test predictions, model settings, and diagnostic figures.
''')]
    return nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})


def main():
    notebook = build()
    nbf.validate(notebook)
    NotebookClient(notebook, timeout=3600, kernel_name='python3',
                   resources={'metadata': {'path': str(ROOT)}}).execute()
    results = pd.read_csv(ROOT / RUN / 'test_metrics.csv')
    extra = results.loc[results.model.eq('Extra Trees')].iloc[0]
    winner = results.loc[results.cv_winner].iloc[0]
    notebook.cells[0].source += (f'\n\n**Extra Trees test AUC {extra.auc:.3f}** on 44 internal test cases '
                                 f'with {int(extra.test_positive)} positive and {int(extra.test_negative)} negative '
                                 f'labels. **{winner.model}** ranked first by training CV AUC ({winner.cv_auc:.3f}) '
                                 f'and scored **{winner.auc:.3f}** on the test set.')
    nbf.validate(notebook)
    nbf.write(notebook, NOTEBOOK)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    outputs = [item for cell in code_cells for item in cell.outputs]
    if sum('image/png' in item.get('data', {}) for item in outputs) != 3:
        raise RuntimeError('Expected three captured plot outputs')
    print(f'{NOTEBOOK}\nExecuted {len(code_cells)} code cells with the saved single-endpoint model results.')


if __name__ == '__main__':
    main()
