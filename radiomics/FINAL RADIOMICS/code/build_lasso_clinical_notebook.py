"""Build and execute the LASSO radiomics plus clinical feature experiment notebook."""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'LASSO_Radiomics_and_Clinical_139.ipynb'
RESULTS = ROOT / 'results' / 'lasso_clinical_culture_or_automated_gas'


def markdown(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def build():
    cells = [markdown('# LASSO radiomics with clinical features'), markdown('''
## 1. Define the clinical addition experiment

This experiment keeps the original culture-or-automated-CT-gas endpoint and its 95 training and 44 internal test cases. Each classifier sees the same case split in four groups.

| Group | Inputs |
|---|---|
| Radiomics only | Features retained by Mann–Whitney, Pearson filtering, and LASSO |
| Clinical only | Age, sex, etiology, CRP, and PCT |
| Radiomics + CRP/PCT | The LASSO signature and both lab measurements |
| Radiomics + all clinical | The LASSO signature and all five clinical variables |

Culture and the automated CT gas flag define the outcome. Clinical features are predictors only. The notebook uses the saved results by default. Set `RETRAIN` to run the comparison again in a new output folder.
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
if not (ROOT / 'code' / 'train_lasso_clinical.py').is_file():
    ROOT = ROOT / 'FINAL RADIOMICS'
assert (ROOT / 'code' / 'train_lasso_clinical.py').is_file(), ROOT
RESULTS = ROOT / 'results' / 'lasso_clinical_culture_or_automated_gas'
ENDPOINT = 'culture_or_automated_gas'
PANELS = ['Radiomics only', 'Clinical only', 'Radiomics + CRP/PCT', 'Radiomics + all clinical']
RETRAIN = False
if RETRAIN:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    RESULTS = ROOT / 'reproductions' / stamp / 'lasso_clinical_culture_or_automated_gas'
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if (ROOT / '.runtime').is_dir():
        environment['PYTHONPATH'] = str(ROOT / '.runtime')
    with (RESULTS.parent / 'lasso_clinical.log').open('w') as log:
        subprocess.run([sys.executable, '-u', str(ROOT / 'code' / 'train_lasso_clinical.py'), '--out', str(RESULTS)],
                       env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
print(RESULTS)
'''), markdown('''
## 2. Validate the patient join and clinical variables

The clinical measurements come from `Sheet1` of the supplied workbook. CRP is recorded in mg/L and PCT in ng/mL. The workbook did not supply dates for these lab draws, APACHE II, or MCTSI. The comparison evaluates whether the supplied measurements help predict the existing composite label.
'''), code('''
audit = pd.read_csv(ROOT / 'inputs' / 'endpoint_audit.csv').set_index('case_id', verify_integrity=True)
features = pd.read_csv(ROOT / 'features' / 'yao924_features.csv').set_index('case_id', verify_integrity=True)
settings = json.loads((RESULTS / 'run_settings.json').read_text())
assert features.shape == (139, 924) and set(features.index) == set(audit.index)
assert audit[ENDPOINT].eq((audit.culture.eq(1) | audit.automated_gas.eq(1)).astype(int)).all()
print(settings['clinical_source'])
display(pd.crosstab(audit.split, audit[ENDPOINT]).rename(columns={0: 'Negative', 1: 'Positive'}))
display(pd.read_csv(RESULTS / 'clinical_missing_by_split.csv').set_index('split'))
signature = settings['final_radiomic_features']
print('Final LASSO radiomic features:')
display(pd.DataFrame({'Feature': signature}))
'''), markdown('''
## 3. Compare training cross-validation and held-out discrimination

The saved radiomics-only baseline and the clinical experiments share the same five outer training folds. The LASSO signature for a fold was selected using only that fold's training cases. For each clinical fit, CRP and PCT are log1p-transformed, the continuous variables are median-imputed and standardized, and the categorical variables are one-hot encoded. The model cutoff maximizes Youden J among training out-of-fold cutoffs of at least 0.50.
'''), code('''
metrics = pd.read_csv(RESULTS / 'all_metrics.csv', float_precision='round_trip')
paired = pd.read_csv(RESULTS / 'paired_vs_radiomics.csv')
assert len(metrics) == 36 and set(metrics.panel) == set(PANELS)
prediction_rows = pd.read_csv(RESULTS / 'test_predictions.csv', float_precision='round_trip')
test_ids = set(audit.index[audit.split.eq('locked_test')])
for (panel, model), rows in prediction_rows.groupby(['panel', 'model']):
    assert len(rows) == 44 and set(rows.case_id) == test_ids
    y = audit.loc[rows.case_id, ENDPOINT].to_numpy()
    np.testing.assert_array_equal(rows.y, y)
    result = metrics.loc[metrics.panel.eq(panel) & metrics.model.eq(model)].iloc[0]
    np.testing.assert_array_equal(rows.probability.ge(result.threshold), rows.prediction)
    assert np.isclose(result.auc, roc_auc_score(y, rows.probability))

for metric, title in [('cv_auc', 'Mean training CV AUC'), ('auc', 'Held-out test AUC')]:
    print(title)
    table = metrics.pivot(index='model', columns='panel', values=metric)[PANELS]
    display(table.sort_values('Radiomics only', ascending=False).round(4))

columns = ['panel', 'model', 'cv_auc', 'auc', 'test_auc_ci_low', 'test_auc_ci_high',
           'sensitivity', 'specificity', 'f1']
panel_winners = metrics.loc[metrics.cv_winner].set_index('panel').loc[PANELS].reset_index()
print('Training CV winners')
display(panel_winners[columns].round(4))
'''), markdown('## 4. Compare each model with its own radiomics-only baseline'), code('''
combined = paired.loc[paired.panel.isin(PANELS[2:])].copy()
display(combined[['panel', 'model', 'radiomics_auc', 'test_auc', 'delta_auc', 'delta_ci_low', 'delta_ci_high']]
        .sort_values(['panel', 'delta_auc'], ascending=[True, False]).round(4))

order = metrics.query("panel == 'Radiomics only'").sort_values('cv_auc', ascending=False).model.tolist()
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True, layout='constrained')
for ax, panel in zip(axes, PANELS[2:]):
    rows = combined.loc[combined.panel.eq(panel)].set_index('model').loc[order]
    positions = np.arange(len(rows))
    bounds = np.vstack([rows.delta_auc - rows.delta_ci_low, rows.delta_ci_high - rows.delta_auc])
    ax.errorbar(rows.delta_auc, positions, xerr=np.maximum(bounds, 0), fmt='o', color='#325576', capsize=3)
    ax.axvline(0, ls='--', color='#666b70')
    ax.set(title=panel, xlabel='Test AUC change vs. radiomics alone (95% CI)')
    ax.grid(axis='x', alpha=.22)
axes[0].set_yticks(positions, order)
axes[0].invert_yaxis()
plt.show()
'''), markdown('''
## 5. Inspect operating points for the training CV winners

Each confusion matrix uses the threshold obtained from training. The ROC and precision–recall curves use the underlying test probabilities. The four winning models were chosen separately within their predictor groups using training CV.
'''), code('''
fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.8), layout='constrained')
curves, curve_axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
for ax, row in zip(axes.flat, panel_winners.itertuples(index=False)):
    cases = prediction_rows.loc[prediction_rows.panel.eq(row.panel) & prediction_rows.model.eq(row.model)]
    ConfusionMatrixDisplay.from_predictions(cases.y, cases.prediction, labels=[0, 1], ax=ax,
                                            display_labels=['Negative', 'Positive'], cmap='Blues', colorbar=False)
    ax.set(title=f'{row.panel}\\n{row.model} | cutoff {row.threshold:.3f}',
           xlabel='Model prediction', ylabel='Reference label')
    RocCurveDisplay.from_predictions(cases.y, cases.probability, ax=curve_axes[0], name=row.panel)
    PrecisionRecallDisplay.from_predictions(cases.y, cases.probability, ax=curve_axes[1], name=row.panel)
curve_axes[0].plot([0, 1], [0, 1], '--', color='#626970')
curve_axes[0].set(title='ROC by predictor group')
curve_axes[1].set(title='Precision–recall by predictor group')
plt.show()
'''), markdown('''
## 6. Interpret the internal comparison

The automated component of the outcome and the radiomic features come from the same CT. The held-out cases have been reused in earlier project comparisons, and there are nine negative cases under this outcome. Paired intervals resample the same positive and negative patients across predictor groups. The intervals describe test-set uncertainty for the saved models.
''')]
    return nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})


def main():
    notebook = build()
    nbf.validate(notebook)
    NotebookClient(notebook, timeout=1800, kernel_name='python3',
                   resources={'metadata': {'path': str(ROOT)}}).execute()
    metrics = pd.read_csv(RESULTS / 'all_metrics.csv')
    base = metrics.loc[metrics.panel.eq('Radiomics only') & metrics.cv_winner].iloc[0]
    combined = metrics.loc[metrics.panel.eq('Radiomics + all clinical') & metrics.cv_winner].iloc[0]
    notebook.cells[0].source += (f'\n\nOn the 44 internal test cases, the training-CV winner for '
                                 f'radiomics alone ({base.model}) scored **{base.auc:.3f} AUC**. The CV winner '
                                 f'with all clinical variables ({combined.model}) scored **{combined.auc:.3f} AUC**. '
                                 'The notebook also compares the clinical addition within each of the nine classifiers.')
    nbf.validate(notebook)
    nbf.write(notebook, NOTEBOOK)
    images = [output for cell in notebook.cells if cell.cell_type == 'code' for output in cell.outputs
              if 'image/png' in output.get('data', {})]
    assert len(images) == 3
    print(NOTEBOOK)


if __name__ == '__main__':
    main()
