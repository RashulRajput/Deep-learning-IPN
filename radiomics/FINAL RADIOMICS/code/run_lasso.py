"""Select radiomic features with logistic LASSO and evaluate the CV winner."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    log_loss, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_no_gas_culture_pipeline import bootstrap_auc, metrics, select_cutoff
from train_yao_replication import SEED, classifiers, screen

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# In sklearn SAGA, C = 1 / (n * lambda) gives the mean loss plus L1 objective.
LAMBDAS = np.unique(np.r_[np.geomspace(0.001, 1.0, 31), 0.060])[::-1]


def lasso_path(x, y):
    estimator = LogisticRegression(
        solver='saga', l1_ratio=1.0, max_iter=20000, tol=1e-5,
        random_state=SEED, warm_start=True,
    )
    for penalty in LAMBDAS:
        estimator.set_params(C=1.0 / (len(y) * penalty), max_iter=20000).fit(x, y)
        if estimator.n_iter_[0] >= estimator.max_iter:
            estimator.set_params(max_iter=100000).fit(x, y)
        if estimator.n_iter_[0] >= estimator.max_iter:
            raise RuntimeError(f'LASSO did not converge at lambda {penalty:.6g}')
        yield penalty, estimator


def select_lambda(x, y, seed):
    rows = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (fit, val) in enumerate(folds.split(x, y), 1):
        xt, xv, _, _ = screen(x[fit], x[val], y[fit])
        for penalty, model in lasso_path(xt, y[fit]):
            probability = model.predict_proba(xv)[:, 1]
            rows.append({
                'inner_fold': fold, 'lambda': penalty,
                'binomial_deviance': 2 * log_loss(y[val], probability, labels=[0, 1]),
            })
    curve = pd.DataFrame(rows)
    summary = curve.groupby('lambda').binomial_deviance.agg(['mean', 'std', 'count'])
    summary['se'] = summary['std'] / np.sqrt(summary['count'])
    winner = float(summary.sort_index(ascending=False)['mean'].idxmin())
    return winner, curve, summary


def signature(x, y, penalty, columns):
    xt, _, screened, fallback = screen(x, x, y)
    path = []
    keep = None
    for candidate, model in lasso_path(xt, y):
        coefficients = model.coef_[0].copy()
        path.append(coefficients)
        if candidate == penalty:
            keep = np.abs(coefficients) > 1e-10
    if keep is None or not keep.any():
        raise ValueError('Minimum-deviance LASSO selected no nonzero coefficients')
    retained = columns[screened].tolist()
    path = pd.DataFrame(np.array(path).T, index=retained, columns=LAMBDAS)
    path.index.name = 'feature'
    names = columns[screened[keep]].tolist()
    return names, path, bool(fallback)


def models():
    result = classifiers(0)
    result['LightGBM'].set_params(device_type='cpu')
    result['Extra Trees'] = ExtraTreesClassifier(
        n_estimators=250, max_features=0.5, min_samples_leaf=5, n_jobs=1, random_state=SEED,
    )
    return result


def model_pipeline(estimator):
    return make_pipeline(
        SimpleImputer(strategy='median', keep_empty_features=True),
        StandardScaler(),
        clone(estimator),
    ).set_output(transform='pandas')


def plot_lasso(curve, path, names, penalty, output):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    x = np.log(curve.index.to_numpy())
    axes[0].errorbar(x, curve['mean'], yerr=curve['se'], fmt='o-', ms=3, capsize=2)
    axes[0].set(xlabel='log(λ)', ylabel='Mean binomial deviance', title='Five-fold training CV')
    path_x = np.log(path.columns.to_numpy())
    axes[1].plot(path_x, path.to_numpy().T, color='#d0d6dd', alpha=.65, linewidth=.8)
    axes[1].plot(path_x, path.loc[names].to_numpy().T, linewidth=1.1)
    axes[1].set(xlabel='log(λ)', ylabel='Standardized LASSO coefficient', title='Coefficient paths')
    for ax in axes:
        ax.axvline(np.log(penalty), color='#343434', ls='--', label=f'λ min = {penalty:.4g}')
        ax.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=250)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    root = args.root
    inputs, out = root / 'inputs', args.out or root / 'results'
    x = pd.read_csv(inputs / 'train_features.csv', index_col='case_id').sort_index()
    audit = pd.read_csv(inputs / 'endpoint_audit.csv').set_index('case_id', verify_integrity=True)
    prior = pd.read_csv(inputs / 'prior_cv_predictions.csv').query("model == 'Extra Trees'")
    prior = prior.set_index('case_id', verify_integrity=True).loc[x.index]
    if (x.shape != (77, 924) or not x.index.is_unique or
            set(x.index) != set(audit.query("split == 'train_cv'").index)):
        raise ValueError('Training features must match the original 77 patient IDs')
    y = audit.loc[x.index, 'culture_or_gas'].to_numpy(dtype=int)
    if not np.array_equal(y, prior.y.to_numpy(dtype=int)):
        raise ValueError('The original CV labels differ from the endpoint audit')

    raw, columns = x.to_numpy(dtype=float), x.columns.to_numpy()
    fold_scores, predictions, fold_details = [], [], []
    candidates = models()
    for fold in sorted(prior.fold.unique()):
        fit = np.flatnonzero(prior.fold.ne(fold))
        val = np.flatnonzero(prior.fold.eq(fold))
        penalty, _, _ = select_lambda(raw[fit], y[fit], SEED + int(fold))
        names, path, _ = signature(raw[fit], y[fit], penalty, columns)
        fold_details.append({
            'fold': int(fold), 'lambda_min': penalty, 'after_pearson': len(path),
            'n_final_features': len(names), 'feature_names': names,
        })
        for name, estimator in candidates.items():
            fitted = model_pipeline(estimator).fit(x.iloc[fit].loc[:, names], y[fit])
            scores = fitted.predict_proba(x.iloc[val].loc[:, names])[:, 1]
            fold_scores.append({'fold': fold, 'model': name, 'auc': roc_auc_score(y[val], scores)})
            predictions.append(pd.DataFrame({
                'fold': fold, 'model': name, 'case_id': x.index[val], 'y': y[val],
                'probability': scores,
            }))
        print(f'Outer fold {fold}: lambda {penalty:.6f}, {len(names)} features', flush=True)

    fold_scores = pd.DataFrame(fold_scores)
    cv_summary = fold_scores.groupby('model', as_index=False).agg(
        mean_cv_auc=('auc', 'mean'), sd_cv_auc=('auc', 'std'),
    ).sort_values(['mean_cv_auc', 'model'], ascending=[False, True])
    winner = cv_summary.iloc[0]['model']
    predictions = pd.concat(predictions, ignore_index=True)
    cutoff = select_cutoff(predictions.loc[predictions.model.eq(winner)])
    threshold = float(cutoff['threshold'])
    if not np.isfinite(threshold):
        raise ValueError('Training CV did not find a finite decision threshold')

    penalty, inner_curves, curve = select_lambda(raw, y, SEED)
    names, path, p_fallback = signature(raw, y, penalty, columns)
    pipeline = model_pipeline(candidates[winner]).fit(x.loc[:, names], y)
    print(f'Final: {winner}, lambda {penalty:.6f}, {len(names)} features', flush=True)

    test = pd.read_csv(inputs / 'test_features.csv', index_col='case_id').sort_index()
    if (len(test) != 34 or not test.index.is_unique or set(x.index) & set(test.index) or
            set(test.index) != set(audit.query("split == 'locked_test'").index)):
        raise ValueError('Held-out features must match the original 34 test IDs')
    truth = audit.loc[test.index, 'culture_or_gas'].to_numpy(dtype=int)
    scores = pipeline.predict_proba(test.loc[:, names])[:, 1]
    decisions = (scores >= threshold).astype(int)
    low, high = bootstrap_auc(truth, scores)
    result = {
        'model': winner, 'endpoint': 'culture_or_gas', 'n_train': len(y), 'n_test': len(truth),
        'test_positive': int(truth.sum()), 'test_negative': int((truth == 0).sum()),
        'n_features': len(names), 'lambda_min': penalty, 'log_lambda_min': float(np.log(penalty)),
        'threshold': threshold, 'test_auc_ci_low': low, 'test_auc_ci_high': high,
        **metrics(truth, scores, threshold),
    }

    out.mkdir(exist_ok=False)
    pd.DataFrame([result]).to_csv(out / 'test_metrics.csv', index=False)
    pd.DataFrame({
        'case_id': test.index, 'y': truth, 'probability': scores, 'prediction': decisions,
    }).to_csv(out / 'test_predictions.csv', index=False)
    cv_summary.to_csv(out / 'cv_model_comparison.csv', index=False)
    fold_scores.to_csv(out / 'cv_fold_metrics.csv', index=False)
    predictions.to_csv(out / 'cv_predictions.csv', index=False)
    inner_curves.to_csv(out / 'inner_cv_deviance.csv', index=False)
    curve.to_csv(out / 'lambda_cv_summary.csv')
    path.to_csv(out / 'coefficient_path.csv')
    path.loc[names, penalty].rename('coefficient').to_csv(out / 'selected_features.csv')
    (out / 'fold_signatures.json').write_text(json.dumps(fold_details, indent=2) + '\n')
    (out / 'model_and_cutoff.json').write_text(json.dumps({
        'model': winner, 'feature_names_in_order': names, 'lambda_min': penalty,
        'mean_inner_cv_binomial_deviance': float(curve.loc[penalty, 'mean']),
        'p_value_fallback': p_fallback, 'cutoff': cutoff,
    }, indent=2) + '\n')
    joblib.dump(pipeline, out / 'model.joblib')
    plot_lasso(curve, path, names, penalty, out / 'lasso_deviance_and_path.png')

    fig, ax = plt.subplots(figsize=(5.6, 5))
    ConfusionMatrixDisplay.from_predictions(
        truth, decisions, labels=[0, 1], display_labels=['Negative', 'Positive'],
        ax=ax, cmap='Blues', colorbar=False,
    )
    ax.set(title=f'{winner} after LASSO selection | Threshold {threshold:.3f}',
           ylabel='Culture or automated gas', xlabel='Model prediction')
    fig.tight_layout()
    fig.savefig(out / 'confusion_matrix.png', dpi=250)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    RocCurveDisplay.from_predictions(truth, scores, name=winner, ax=axes[0], plot_chance_level=True)
    PrecisionRecallDisplay.from_predictions(truth, scores, name=winner, ax=axes[1], plot_chance_level=True)
    fig.tight_layout()
    fig.savefig(out / 'roc_and_precision_recall.png', dpi=250)
    plt.close(fig)
    print(pd.DataFrame([result]).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
