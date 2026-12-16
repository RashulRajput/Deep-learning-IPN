"""Build and execute the final workbook-cohort notebook."""

from pathlib import Path

import nbformat as nbf
import pandas as pd
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'Final_LASSO_ExtraTrees_139.ipynb'


def markdown(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def build():
    cells = [markdown('# Final radiomics model for 139 CT cases'), markdown('## 1. Set up the run'), code('''
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, os, subprocess, sys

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
RESULTS = ROOT / 'results'
ENDPOINTS = {
    'culture_or_workbook_gas': 'Culture or workbook gas tag',
    'culture_or_automated_gas': 'Culture or automated CT gas',
    'culture': 'Culture only',
}
RETRAIN = False  # True writes a new results folder with a run timestamp.
REEXTRACT = False  # True repeats raw CT extraction into a new timestamped folder.
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
           ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='1')
if (ROOT / '.runtime').exists():
    env['PYTHONPATH'] = str(ROOT / '.runtime')
print(ROOT)
'''), markdown('''
## 2. Build the cohort and reconcile the endpoint labels

The supplied workbook lists the eligible cases on `Sheet1`. Include rows marked `good` or `gas` in column H. The original patient split was carried over from Radiomics 5. The attached workbook supplies the culture values for all three endpoints. A workbook `gas` tag and an automated flag are two sources with different case assignments. The automated flags have no completed radiologist adjudication on file.
'''), code('''
provenance = json.loads((INPUTS / 'provenance.json').read_text())
audit = pd.read_csv(INPUTS / 'endpoint_audit.csv').set_index('case_id', verify_integrity=True)
assert len(audit) == 139
display(pd.crosstab(audit.workbook_category, audit.split).rename_axis('Workbook category'))
display(pd.crosstab(audit.workbook_gas, audit.automated_gas).rename_axis('Workbook gas tag', axis=0)
        .rename_axis('Automated CT gas', axis=1))
print(f"Culture disagreements with the earlier workbook: {provenance['culture_disagreements']}")
print(f"Gas source disagreements: {provenance['gas_disagreements']}")
counts = pd.read_csv(INPUTS / 'class_counts.csv')
counts['endpoint'] = counts.endpoint.map(ENDPOINTS)
display(counts.pivot(index=['endpoint', 'split'], columns='label', values='cases')
        .rename(columns={0: 'Negative', 1: 'Positive'}))
'''), markdown('''
## 3. Extract and validate the 924 radiomic features

The extraction uses the existing PyRadiomics configuration from Radiomics 8, with 3 mm isotropic resampling, 3D calculations, and LBP3D. The saved feature file was extracted again from the original CT volumes and masks for this cohort. Flip `REEXTRACT` in the setup cell to repeat extraction into a new folder. The original CT and mask paths are in the manifest.
'''), code('''
from datetime import datetime, timezone

stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
if REEXTRACT:
    new_feature_dir = ROOT / 'reproductions' / stamp / 'features'
    new_feature_dir.mkdir(parents=True, exist_ok=False)
    with (new_feature_dir / 'extraction.log').open('w') as log:
        subprocess.run([sys.executable, str(ROOT / 'code' / 'extract_yao924_holdout.py'),
                        '--manifest', str(INPUTS / 'extraction_manifest.csv'), '--out', str(new_feature_dir),
                        '--split', 'all', '--workers', '14'], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    FEATURES = new_feature_dir / 'yao924_features.csv'
    RESULTS = ROOT / 'reproductions' / stamp / 'results'
protocol = json.loads((FEATURES.parent / 'extraction_parameters.json').read_text())
raw = pd.read_csv(FEATURES).set_index('case_id', verify_integrity=True)
assert raw.shape == (139, 924) and set(raw.index) == set(audit.index)
print(f"{len(raw)} extracted scans, {raw.shape[1]} features, {int(raw.isna().sum().sum())} missing feature values")
display(pd.Series(protocol['settings'], name='Extractor setting').to_frame())
print('Image filters:', ', '.join(protocol['image_types']))
'''), markdown('''
## 4. Run nested CV and fit the radiomics classifiers

For each outer training fold, fit median imputation and remove constant features. Apply the two-sided Mann–Whitney U screen at p < 0.05, standardize, then remove redundant features with absolute Pearson r > 0.90. A five-fold inner CV fits logistic LASSO across a penalty grid and minimizes mean binomial deviance. Extra Trees is the prespecified reference classifier. SVM, KNN, and LightGBM use the same selected features for each fold. The cutoff maximizes Youden J among training out-of-fold cutoffs of at least 0.50. The held-out cases enter only the final scoring step.

Existing completed results load by default. Set `RETRAIN` in the setup cell to generate a new fit and keep both runs.
'''), code('''
if RETRAIN:
    RESULTS = ROOT / 'reproductions' / stamp / 'results'
RESULTS.mkdir(parents=True, exist_ok=True)

def train_endpoint(endpoint):
    destination = RESULTS / endpoint
    if (destination / 'test_metrics.csv').is_file():
        return endpoint
    task = [sys.executable, '-u', str(ROOT / 'code' / 'train_final.py'), endpoint,
            '--features', str(FEATURES), '--out', str(destination)]
    logs = ROOT / 'logs' if RESULTS == ROOT / 'results' else RESULTS.parent
    logfile = logs / f'{endpoint}.log'
    with logfile.open('w') as log:
        child = subprocess.run(task, env=env, stdout=log, stderr=subprocess.STDOUT)
    if child.returncode:
        raise RuntimeError(f'{endpoint} failed. Read {logfile}.\\n' + logfile.read_text()[-3500:])
    return endpoint

with ThreadPoolExecutor(max_workers=3) as pool:
    print('Completed:', ', '.join(pool.map(train_endpoint, ENDPOINTS)))
'''), markdown('## 5. Inspect feature selection and the outer CV results'), code('''
all_metrics = pd.concat([pd.read_csv(RESULTS / name / 'test_metrics.csv', float_precision='round_trip')
                         for name in ENDPOINTS], ignore_index=True)
focus = 'culture_or_workbook_gas'
signature = json.loads((RESULTS / focus / 'final_signature.json').read_text())
stages = ['n_raw', 'n_nonconstant', 'n_mann_whitney', 'n_pearson', 'n_selected']
names = ['Raw', 'Nonconstant', 'Mann–Whitney p < 0.05', 'After Pearson', 'After LASSO']
summary = []
for endpoint, label in ENDPOINTS.items():
    selected = json.loads((RESULTS / endpoint / 'final_signature.json').read_text())
    summary.append({'Endpoint': label, **dict(zip(names, [selected[k] for k in stages])),
                    'λ min': selected['lambda_min'], 'λ used': selected['lambda_used'],
                    'Selection rule': selected['lambda_selection']})
display(pd.DataFrame(summary).round(4))
display(all_metrics.assign(endpoint=all_metrics.endpoint.map(ENDPOINTS))
        [['endpoint', 'model', 'cv_auc', 'cv_auc_sd', 'cv_winner']].round(4))
display(pd.read_csv(RESULTS / focus / 'fold_feature_counts.csv').round(4))
'''), code('''
target = RESULTS / focus
curve = pd.read_csv(target / 'lambda_cv_summary.csv')
path = pd.read_csv(target / 'coefficient_path.csv').set_index('feature')
selected = pd.read_csv(target / 'selected_features.csv').set_index('feature')
display(selected.round(4))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout='constrained')
axes[0].errorbar(np.log(curve['lambda']), curve['mean'], yerr=curve['se'], fmt='o-', ms=3, capsize=2)
axes[0].set(xlabel='log(λ)', ylabel='Mean binomial deviance', title='Inner five-fold CV')
path_x = np.log(path.columns.astype(float))
axes[1].plot(path_x, path.to_numpy().T, color='#bac4cd', alpha=.6)
axes[1].plot(path_x, path.loc[selected.index].to_numpy().T, linewidth=1.1)
axes[1].set(xlabel='log(λ)', ylabel='Standardized coefficient', title='LASSO coefficient paths')
for ax in axes:
    ax.axvline(np.log(signature['lambda_used']), ls='--', color='#293747', label='Selected λ')
    ax.legend()
plt.show()
'''), markdown('## 6. Evaluate the 44 held-out patients'), code('''
extra = all_metrics.loc[all_metrics.model.eq('Extra Trees')].copy()
held_metrics = ['cv_auc', 'auc', 'test_auc_ci_low', 'test_auc_ci_high', 'average_precision', 'sensitivity',
                'specificity', 'accuracy', 'balanced_accuracy', 'precision', 'negative_predictive_value', 'f1']
display(extra.assign(endpoint=extra.endpoint.map(ENDPOINTS)).set_index('endpoint')[held_metrics].round(4).T)
confusion_cols = ['threshold', 'test_positive', 'test_negative', 'true_negatives', 'false_positives',
                  'false_negatives', 'true_positives']
display(extra.assign(endpoint=extra.endpoint.map(ENDPOINTS)).set_index('endpoint')[confusion_cols].round(4))
display(all_metrics.loc[all_metrics.cv_winner].assign(endpoint=lambda d: d.endpoint.map(ENDPOINTS))
        [['endpoint', 'model', 'cv_auc', 'auc', 'sensitivity', 'specificity', 'f1']].round(4))
'''), code('''
fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), layout='constrained')
fig2, curves = plt.subplots(1, 2, figsize=(11.6, 4.6), layout='constrained')
for ax, endpoint in zip(axes, ENDPOINTS):
    result_dir = RESULTS / endpoint
    saved = pd.read_csv(result_dir / 'test_predictions.csv', float_precision='round_trip').query("model == 'Extra Trees'")
    model = joblib.load(result_dir / 'extra_trees_model.joblib')
    columns = json.loads((result_dir / 'final_signature.json').read_text())['feature_names']
    reproduced = model.predict_proba(raw.loc[saved.case_id, columns])[:, 1]
    np.testing.assert_allclose(reproduced, saved.probability, atol=1e-12, rtol=0)
    assert np.array_equal(saved.y, audit.loc[saved.case_id, endpoint])
    row = extra.loc[extra.endpoint.eq(endpoint)].iloc[0]
    assert np.isclose(roc_auc_score(saved.y, reproduced), row.auc)
    assert np.array_equal(reproduced >= row.threshold, saved.prediction)
    ConfusionMatrixDisplay.from_predictions(saved.y, saved.prediction, labels=[0, 1], ax=ax,
                                            display_labels=['Negative', 'Positive'], cmap='Blues', colorbar=False)
    ax.set(title=ENDPOINTS[endpoint], xlabel='Prediction', ylabel='Reference label')
    RocCurveDisplay.from_predictions(saved.y, reproduced, name=ENDPOINTS[endpoint], ax=curves[0])
    PrecisionRecallDisplay.from_predictions(saved.y, reproduced, name=ENDPOINTS[endpoint], ax=curves[1])
curves[0].plot([0, 1], [0, 1], '--', color='#646b72', linewidth=1)
curves[0].set(title='Internal test ROC curves')
curves[1].set(title='Internal test precision–recall curves')
plt.show()
print('Verified saved model probabilities and endpoint labels for all three Extra Trees fits.')
'''), markdown('''
## 7. Interpretation

These held-out cases were used in earlier project experiments. The workbook gas endpoint uses a tag from the supplied workbook. The automated gas endpoint uses low-HU findings from the same CT analyzed for radiomics. The test performance describes prediction of each defined endpoint in this internal cohort. The extraction used one mask per case, so repeat-reader ICC filtering was unavailable.

The result folders contain the fold predictions, selected feature lists, fitted model, test scores, confidence intervals, and diagnostic plots for each endpoint.
''')]
    return nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})


def main():
    notebook = build()
    nbf.validate(notebook)
    NotebookClient(notebook, timeout=3600, kernel_name='python3',
                   resources={'metadata': {'path': str(ROOT)}}).execute()
    outputs = pd.read_csv(ROOT / 'results' / 'culture_or_workbook_gas' / 'test_metrics.csv')
    extra = outputs.loc[outputs.model.eq('Extra Trees')].iloc[0]
    notebook.cells[0].source += (f'\n\nOn the workbook-based endpoint, Extra Trees achieved a '
                                 f'5-fold training CV AUC of **{extra.cv_auc:.3f}** and an internal test AUC of '
                                 f'**{extra.auc:.3f}**. The experiment extracted 924 features on 139 cases and used '
                                 f'{int(extra.n_features)} features in the final fit.')
    nbf.validate(notebook)
    nbf.write(notebook, NOTEBOOK)
    print(NOTEBOOK)


if __name__ == '__main__':
    main()
