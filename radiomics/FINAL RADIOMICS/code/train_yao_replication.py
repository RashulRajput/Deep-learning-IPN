#!/usr/bin/env python3
"""Paper-style radiomics on paired culture and provisional gas-or-culture labels."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SEED = 42
C_VALUES = (0.01, 0.05, 0.2, 1.0, 5.0)


def screen(train, validation, y, audit=None):
    if train.shape[1] < 1:
        raise ValueError('Expected at least one input feature')
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    x = imputer.fit_transform(train)
    v = imputer.transform(validation)
    candidates = np.flatnonzero(x.std(axis=0) > 0)
    if not len(candidates):
        raise ValueError('No nonconstant training features')
    x = x[:, candidates]
    v = v[:, candidates]
    p = mannwhitneyu(x[y == 1], x[y == 0], axis=0, alternative='two-sided', method='asymptotic').pvalue
    order = np.argsort(p, kind='stable')
    significant = order[p[order] < 0.05]
    fallback = not len(significant)
    kept = significant if len(significant) else order[:1]
    scale = StandardScaler()
    x = scale.fit_transform(x[:, kept])
    v = scale.transform(v[:, kept])
    corr = np.atleast_2d(np.corrcoef(x, rowvar=False))
    independent = []
    for j in range(len(kept)):
        if np.all(np.abs(corr[j, independent]) <= 0.90):
            independent.append(j)
    if audit is not None:
        audit.update(n_raw=train.shape[1], n_nonconstant=len(candidates),
                     n_mann_whitney=len(significant), n_pearson=len(independent))
    return x[:, independent], v[:, independent], candidates[kept[independent]], fallback


def lasso(c, x, y):
    return LogisticRegression(C=c, penalty='l1', solver='liblinear', max_iter=5000,
                              random_state=SEED).fit(x, y)


def classifiers(gpu_id):
    return {
        'SVM': SVC(C=1.0, kernel='rbf', probability=True, random_state=SEED),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=5, reg_lambda=1.0, device_type='gpu',
            gpu_device_id=gpu_id, random_state=SEED, n_jobs=1, verbosity=-1,
        ),
    }


def run_endpoint(x, y, strata, columns, case_ids, folds, endpoint, gpu_id):
    rows, results, features = [], [], []
    for fold, (tr, va) in enumerate(folds, 1):
        losses = {c: [] for c in C_VALUES}
        inner = StratifiedKFold(5, shuffle=True, random_state=SEED + fold)
        for a, b in inner.split(x[tr], strata[tr]):
            fit, val = tr[a], tr[b]
            xt, xv, _, _ = screen(x[fit], x[val], y[fit])
            for c in C_VALUES:
                predicted = lasso(c, xt, y[fit]).predict_proba(xv)[:, 1]
                losses[c].append(log_loss(y[val], predicted, labels=[0, 1]))
        best_c = min(C_VALUES, key=lambda c: np.mean(losses[c]))
        xt, xv, names, no_significance = screen(x[tr], x[va], y[tr])
        selected = np.flatnonzero(np.abs(lasso(best_c, xt, y[tr]).coef_[0]) > 1e-10)
        no_lasso = not len(selected)
        if no_lasso:
            selected = np.array([0])
        for name in np.asarray(columns)[names[selected]]:
            features.append(dict(endpoint=endpoint, fold=fold, feature=name))
        for name, model in classifiers(gpu_id).items():
            if name == 'LightGBM':
                train_input = pd.DataFrame(xt[:, selected])
                val_input = pd.DataFrame(xv[:, selected])
            else:
                train_input = xt[:, selected]
                val_input = xv[:, selected]
            model.fit(train_input, y[tr])
            probabilities = model.predict_proba(val_input)[:, 1]
            auc = roc_auc_score(y[va], probabilities)
            results.append(dict(endpoint=endpoint, model=name, fold=fold, auc=auc,
                                ap=average_precision_score(y[va], probabilities),
                                validation_positive=int(y[va].sum()), n_validation=len(va),
                                selected_features=len(selected), lasso_C=best_c,
                                p_value_fallback=no_significance, lasso_fallback=no_lasso))
            for case_id, label, p in zip(case_ids[va], y[va], probabilities):
                rows.append(dict(endpoint=endpoint, model=name, fold=fold, case_id=case_id,
                                 y=label, probability=p))
            print(endpoint, 'fold', fold, name, f'AUC={auc:.4f}', flush=True)
    return rows, results, features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--gas', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu-id', type=int, default=0)
    args = parser.parse_args()
    source = pd.read_csv(args.manifest, dtype={'case_id': str})
    manifest = source.loc[source.split.eq('train_cv'), ['case_id', 'y']].copy()
    xref = pd.read_csv(args.features, dtype={'case_id': str})
    gas = pd.read_csv(args.gas, usecols=['case_id', 'gas_present', 'flags'], dtype={'case_id': str})
    if set(xref.case_id) != set(manifest.case_id):
        raise ValueError('Feature table must cover the train_cv cohort exactly')
    cohort = manifest.merge(gas, on='case_id', validate='one_to_one').merge(
        xref, on='case_id', validate='one_to_one')
    if len(cohort) != len(manifest) or not cohort.gas_present.isin([0, 1]).all():
        raise ValueError('Missing or invalid gas flags in the training cohort')
    if cohort['flags'].fillna('').str.strip().ne('').any():
        raise ValueError('Resolve flagged gas rows before modeling')
    columns = [c for c in xref.columns if c.startswith(
        ('original_', 'exponential_', 'gradient_', 'log-', 'logarithm_',
         'square_', 'squareroot_', 'lbp-3D-'))]
    if len(columns) != len(xref.columns) - 1:
        raise ValueError('Unexpected feature columns')
    x = cohort[columns].replace(r'^\((.+)[+-]0j\)$', r'\1', regex=True)
    x = x.apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan).to_numpy()
    y = cohort.y.to_numpy(dtype=int)
    if set(y) != {0, 1}:
        raise ValueError('Culture must be binary')
    gas_present = cohort.gas_present.to_numpy(dtype=int)
    composite = np.maximum(y, gas_present)
    strata = y + composite
    case_ids = cohort.case_id.to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, strata))
    print(f'{len(y)} cases, {len(columns)} features, culture {y.sum()}/{len(y)}, '
          f'provisional culture-or-gas {composite.sum()}/{len(composite)}', flush=True)

    predictions, fold_results, selected_features = [], [], []
    for name, label in [('culture', y), ('culture_or_unreviewed_gas', composite)]:
        rows, results, features = run_endpoint(x, label, strata, columns, case_ids, folds,
                                              name, args.gpu_id)
        predictions.extend(rows)
        fold_results.extend(results)
        selected_features.extend(features)

    oof = pd.DataFrame(predictions)
    by_fold = pd.DataFrame(fold_results)
    summary = by_fold.groupby(['endpoint', 'model'], as_index=False).agg(
        mean_auc=('auc', 'mean'), sd_auc=('auc', 'std'), mean_ap=('ap', 'mean'))
    summary['pooled_oof_auc'] = [
        roc_auc_score(g.y, g.probability)
        for _, g in oof.groupby(['endpoint', 'model'])
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(args.out / 'oof_predictions.csv', index=False)
    by_fold.to_csv(args.out / 'fold_metrics.csv', index=False)
    summary.to_csv(args.out / 'cv_summary.csv', index=False)
    pd.DataFrame(selected_features).to_csv(args.out / 'features_selected_by_fold.csv', index=False)
    cohort[['case_id', 'y', 'gas_present']].assign(culture_or_unreviewed_gas=composite).to_csv(
        args.out / 'training_endpoint_audit.csv', index=False)
    metadata = dict(n_cases=len(y), features=len(columns), culture_positive=int(y.sum()),
                    composite_positive=int(composite.sum()), locked_test_used=False,
                    icc_screening=False, validated_patient_grouping=False,
                    composite_source='Automated gas on the input scan OR culture. Exploratory.')
    (args.out / 'method_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
