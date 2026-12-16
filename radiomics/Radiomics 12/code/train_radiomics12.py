"""Fit the LASSO radiomics models on the stricter 0.1 mL gas endpoint."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

sys.path.append(str(Path(__file__).resolve().parents[2] / 'FINAL RADIOMICS' / 'code'))
from compare_elastic_net_classifiers import MODEL_NAMES, candidates as classifier_candidates
from run_lasso import LAMBDAS, SEED, lasso_path, model_pipeline, plot_lasso, select_lambda
from run_no_gas_culture_pipeline import bootstrap_auc, metrics
from train_yao_replication import screen


ROOT = Path(__file__).resolve().parents[1]
ENDPOINTS = {
    'original_culture': 'Original culture',
    'original_culture_or_gas_0p1ml': 'Original culture or gas at 0.1 mL',
    'culture_or_automated_gas_0p1ml': 'Supplied workbook culture or gas at 0.1 mL',
}
REFERENCE_MODEL = 'Extra Trees'


def load_inputs(features):
    audit = pd.read_csv(ROOT / 'inputs' / 'endpoint_audit.csv').set_index('case_id', verify_integrity=True)
    data = pd.read_csv(features).set_index('case_id', verify_integrity=True).sort_index()
    if data.shape != (139, 924) or set(data.index) != set(audit.index):
        raise ValueError('Expected exactly 139 matched scans and 924 radiomic features per scan')
    if not audit[list(ENDPOINTS)].isin([0, 1]).all().all():
        raise ValueError('All endpoints must be binary with complete labels')
    split = audit.loc[data.index, 'split']
    train, test = data.loc[split.eq('train_cv')], data.loc[split.eq('locked_test')]
    if (len(train), len(test)) != (95, 44):
        raise ValueError('Expected the inherited 95/44 internal split')
    return train, test, audit


def fit_signature(x, y, seed):
    values = x.to_numpy(dtype=float)
    minimum, inner, curve = select_lambda(values, y, seed)
    details = {}
    screened, _, retained, p_fallback = screen(values, values, y, audit=details)
    coefficients = np.column_stack([model.coef_[0].copy() for _, model in lasso_path(screened, y)])
    path = pd.DataFrame(coefficients, index=x.columns[retained], columns=LAMBDAS).rename_axis('feature')
    ranking = curve.sort_index(ascending=False).sort_values('mean', kind='stable')
    nonzero = path.abs().gt(1e-10)
    eligible = ranking.index[nonzero.any(axis=0).reindex(ranking.index)]
    if eligible.empty:
        # Keep the first screened feature and record the failed sparse fit explicitly.
        used = minimum
        names = path.index[:1].tolist()
        selection = 'first_screened_feature'
    else:
        used = float(eligible[0])
        names = path.index[nonzero[used]].tolist()
        selection = 'minimum_deviance' if used == minimum else 'minimum_deviance_with_nonzero_features'
    details.update({'lambda_min': minimum, 'lambda_used': used, 'p_value_fallback': bool(p_fallback),
                    'lambda_selection': selection, 'n_selected': len(names), 'feature_names': names})
    return names, path, curve, inner, details


def find_cutoff(y, score):
    fp, tp, cutoffs = roc_curve(y, score, drop_intermediate=False)
    table = pd.DataFrame({'cutoff': cutoffs, 'sensitivity': tp, 'specificity': 1 - fp})
    table = table.loc[np.isfinite(table.cutoff) & table.cutoff.ge(0.5)].copy()
    at_half = score >= 0.5
    table.loc[len(cutoffs)] = [0.5, at_half[y == 1].mean(), (~at_half[y == 0]).mean()]
    table['youden_j'] = (table.sensitivity + table.specificity - 1).round(12)
    return table.sort_values(['youden_j', 'specificity', 'cutoff'], ascending=False).iloc[0].to_dict()


def figures(out, endpoint, model, y, score, threshold):
    tag = 'extra_trees' if model == REFERENCE_MODEL else 'cv_winner'
    fig, ax = plt.subplots(figsize=(5.3, 4.8), layout='constrained')
    ConfusionMatrixDisplay.from_predictions(y, score >= threshold, labels=[0, 1], ax=ax, cmap='Blues',
                                            colorbar=False, display_labels=['Negative', 'Positive'])
    ax.set(title=f'{model} | Training CV cutoff {threshold:.3f}', xlabel='Model prediction', ylabel=ENDPOINTS[endpoint])
    fig.savefig(out / f'{tag}_confusion_matrix.png', dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), layout='constrained')
    RocCurveDisplay.from_predictions(y, score, name=model, ax=axes[0], plot_chance_level=True)
    PrecisionRecallDisplay.from_predictions(y, score, name=model, ax=axes[1], plot_chance_level=True)
    axes[0].set(title='Internal test ROC curve')
    axes[1].set(title='Internal test precision–recall curve')
    fig.suptitle(ENDPOINTS[endpoint])
    fig.savefig(out / f'{tag}_roc_and_precision_recall.png', dpi=200)
    plt.close(fig)


def run(endpoint, out, train, test, audit, *, fit_selector=fit_signature,
        plot_signature=plot_lasso, plot_name='lasso_deviance_and_path.png'):
    y = audit.loc[train.index, endpoint].to_numpy(dtype=int)
    truth = audit.loc[test.index, endpoint].to_numpy(dtype=int)
    available = classifier_candidates()
    candidates = {name: available[name] for name in MODEL_NAMES}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_metrics, details, predictions = [], [], []
    for fold, (fit, val) in enumerate(folds.split(train, y), start=1):
        names, _, _, _, selection = fit_selector(train.iloc[fit], y[fit], SEED + fold)
        details.append({'fold': fold, 'fit_cases': len(fit), 'validation_cases': len(val), **selection})
        for name, candidate in candidates.items():
            model = model_pipeline(candidate).fit(train.iloc[fit][names], y[fit])
            score = model.predict_proba(train.iloc[val][names])[:, 1]
            fold_metrics.append({'fold': fold, 'model': name, 'auc': roc_auc_score(y[val], score)})
            predictions.append(pd.DataFrame({'fold': fold, 'model': name, 'case_id': train.index[val],
                                             'y': y[val], 'probability': score}))
        print(f'{endpoint} fold {fold} λ {selection["lambda_used"]:.6g}, features {len(names)}', flush=True)

    fold_metrics = pd.DataFrame(fold_metrics)
    comparison = (fold_metrics.groupby('model', as_index=False).agg(cv_auc=('auc', 'mean'), cv_auc_sd=('auc', 'std'))
                  .sort_values(['cv_auc', 'model'], ascending=[False, True]))
    predictions = pd.concat(predictions, ignore_index=True)
    winner = comparison.iloc[0].model
    names, path, curve, inner_cv, final = fit_selector(train, y, SEED)
    out.mkdir(parents=True, exist_ok=False)
    comparison.to_csv(out / 'cv_model_comparison.csv', index=False)
    fold_metrics.to_csv(out / 'cv_fold_metrics.csv', index=False)
    predictions.to_csv(out / 'cv_predictions.csv', index=False)
    pd.DataFrame(details).drop(columns='feature_names').to_csv(out / 'fold_feature_counts.csv', index=False)
    (out / 'fold_signatures.json').write_text(json.dumps(details, indent=2) + '\n')
    (out / 'final_signature.json').write_text(json.dumps(final, indent=2) + '\n')
    inner_cv.to_csv(out / 'inner_cv_deviance.csv', index=False)
    curve.to_csv(out / 'lambda_cv_summary.csv')
    path.to_csv(out / 'coefficient_path.csv')
    path.loc[names, final['lambda_used']].rename('coefficient').to_csv(out / 'selected_features.csv')
    plot_signature(curve, path, names, final['lambda_used'], out / plot_name)

    result, held_out, settings = [], [], {}
    for row in comparison.itertuples(index=False):
        oof = predictions.loc[predictions.model.eq(row.model)]
        cutoff = find_cutoff(oof.y.to_numpy(), oof.probability.to_numpy())
        threshold = cutoff['cutoff']
        model = model_pipeline(candidates[row.model]).fit(train[names], y)
        score = model.predict_proba(test[names])[:, 1]
        low, high = bootstrap_auc(truth, score)
        result.append({'endpoint': endpoint, 'model': row.model, 'cv_winner': row.model == winner,
                       'cv_auc': row.cv_auc, 'cv_auc_sd': row.cv_auc_sd, 'n_train': len(y), 'n_test': len(truth),
                       'test_positive': int(truth.sum()), 'test_negative': int((truth == 0).sum()),
                       'n_features': len(names), 'lambda_min': final['lambda_min'], 'lambda_used': final['lambda_used'],
                       'threshold': threshold, 'test_auc_ci_low': low, 'test_auc_ci_high': high,
                       **metrics(truth, score, threshold)})
        held_out.append(pd.DataFrame({'case_id': test.index, 'model': row.model, 'y': truth,
                                      'probability': score, 'prediction': (score >= threshold).astype(int)}))
        settings[row.model] = {'cutoff': cutoff, 'parameters': candidates[row.model].get_params()}
        if row.model in [REFERENCE_MODEL, winner]:
            tag = 'extra_trees' if row.model == REFERENCE_MODEL else 'cv_winner'
            joblib.dump(model, out / f'{tag}_model.joblib', compress=3)
            figures(out, endpoint, row.model, truth, score, threshold)
    pd.DataFrame(result).to_csv(out / 'test_metrics.csv', index=False)
    pd.concat(held_out, ignore_index=True).to_csv(out / 'test_predictions.csv', index=False)
    (out / 'model_and_cutoff.json').write_text(json.dumps({'cv_winner': winner, 'models': settings,
                                                           'signature': names}, indent=2, default=str) + '\n')
    print(pd.DataFrame(result)[['model', 'cv_auc', 'auc', 'sensitivity', 'specificity', 'f1']].round(4).to_string(index=False),
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('endpoint', choices=ENDPOINTS)
    parser.add_argument('--features', type=Path, default=ROOT / 'inputs' / 'yao924_features.csv')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run(args.endpoint, args.out or ROOT / 'results' / args.endpoint, *load_inputs(args.features))
