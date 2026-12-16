"""Evaluate nine classifiers on the saved Elastic Net and LASSO selections."""
import argparse
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from run_lasso import model_pipeline
from run_no_gas_culture_pipeline import bootstrap_auc, metrics
from train_final import ROOT, find_cutoff, load_inputs


sys.path.append(str(ROOT.parent / 'Radiomics 10' / 'code'))
from compare_radiomics_models import candidates

SOURCES = {
    'Elastic Net': ROOT / 'results' / 'elastic_net_culture_or_automated_gas',
    'LASSO': ROOT / 'reproductions' / '20261216T055905Z' / 'culture_or_automated_gas',
}
DESTINATION = ROOT / 'results' / 'elastic_net_classifier_comparison'
ENDPOINT = 'culture_or_automated_gas'
MODEL_NAMES = ('Extra Trees', 'Random Forest', 'LightGBM', 'KNN', 'SVM', 'AdaBoost',
               'Ridge logistic', 'XGBoost', 'Gradient Boosting')


def evaluate(selector, source, train, test, labels, models, out):
    old_oof = pd.read_csv(source / 'cv_predictions.csv').query("model == 'Extra Trees'").set_index(
        'case_id', verify_integrity=True).loc[train.index]
    assert labels.loc[train.index, ENDPOINT].eq(old_oof.y).all()
    y_train = labels.loc[train.index, ENDPOINT]
    y_test = labels.loc[test.index, ENDPOINT].to_numpy(dtype=int)
    details = json.loads((source / 'fold_signatures.json').read_text())
    final = json.loads((source / 'final_signature.json').read_text())
    fold_rows, oof = [], []
    for entry in details:
        fold, names = entry['fold'], entry['feature_names']
        fit, val = old_oof.fold.ne(fold), old_oof.fold.eq(fold)
        for name, estimator in models.items():
            fitted = model_pipeline(estimator).fit(train.loc[fit, names], y_train.loc[fit])
            scores = fitted.predict_proba(train.loc[val, names])[:, 1]
            fold_rows.append({'selector': selector, 'model': name, 'fold': fold,
                              'auc': roc_auc_score(y_train.loc[val], scores)})
            oof.append(pd.DataFrame({'selector': selector, 'model': name, 'fold': fold,
                                     'case_id': train.index[val], 'y': y_train.loc[val].to_numpy(),
                                     'probability': scores}))
    fold_metrics = pd.DataFrame(fold_rows)
    oof = pd.concat(oof, ignore_index=True)
    cv = fold_metrics.groupby('model', as_index=False).agg(cv_auc=('auc', 'mean'), cv_auc_sd=('auc', 'std'))
    cv = cv.sort_values(['cv_auc', 'model'], ascending=[False, True])
    winner = cv.iloc[0].model
    names = final['feature_names']
    held_out, test_rows, fitted_models = [], [], {}
    for row in cv.itertuples(index=False):
        cv_rows = oof.loc[oof.model.eq(row.model)]
        cutoff = find_cutoff(cv_rows.y.to_numpy(), cv_rows.probability.to_numpy())['cutoff']
        estimator = model_pipeline(models[row.model]).fit(train[names], y_train)
        scores = estimator.predict_proba(test[names])[:, 1]
        low, high = bootstrap_auc(y_test, scores)
        test_rows.append({'selector': selector, 'model': row.model, 'cv_winner': row.model == winner,
                          'cv_auc': row.cv_auc, 'cv_auc_sd': row.cv_auc_sd, 'n_features': len(names),
                          'threshold': cutoff, 'test_auc_ci_low': low, 'test_auc_ci_high': high,
                          **metrics(y_test, scores, cutoff)})
        held_out.append(pd.DataFrame({'selector': selector, 'model': row.model, 'case_id': test.index,
                                      'y': y_test, 'probability': scores, 'prediction': (scores >= cutoff).astype(int)}))
        fitted_models[row.model] = estimator
    result = pd.DataFrame(test_rows)
    predictions = pd.concat(held_out, ignore_index=True)
    old_test = pd.read_csv(source / 'test_predictions.csv', float_precision='round_trip')
    matching = predictions[predictions.model.isin(old_test.model)].drop(columns='selector')
    pd.testing.assert_frame_equal(old_test.sort_values(['model', 'case_id']).reset_index(drop=True),
                                  matching[old_test.columns].sort_values(['model', 'case_id']).reset_index(drop=True),
                                  check_exact=True)
    destination = out / selector.lower().replace(' ', '_')
    destination.mkdir(parents=True, exist_ok=False)
    result.to_csv(destination / 'test_metrics.csv', index=False)
    predictions.to_csv(destination / 'test_predictions.csv', index=False)
    fold_metrics.to_csv(destination / 'cv_fold_metrics.csv', index=False)
    oof.to_csv(destination / 'cv_predictions.csv', index=False)
    (destination / 'model_settings.json').write_text(json.dumps(
        {'cv_winner': winner, 'feature_names': names,
         'classifier_parameters': {name: estimator.get_params() for name, estimator in models.items()}},
        indent=2, default=str) + '\n')
    joblib.dump(fitted_models[winner], destination / 'cv_winner.joblib', compress=3)
    return result, old_oof.fold


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--elastic-source', type=Path, default=SOURCES['Elastic Net'])
    parser.add_argument('--out', type=Path, default=DESTINATION)
    args = parser.parse_args()
    sources = {**SOURCES, 'Elastic Net': args.elastic_source}
    train, test, audit = load_inputs(ROOT / 'features' / 'yao924_features.csv')
    available = candidates()
    models = {name: available[name] for name in MODEL_NAMES}
    results = []
    assignments = []
    for selector, source in sources.items():
        result, folds = evaluate(selector, source, train, test, audit, models, args.out)
        results.append(result)
        assignments.append(folds)
        print(result[['selector', 'model', 'cv_auc', 'auc', 'sensitivity', 'specificity', 'f1']]
              .round(4).to_string(index=False), flush=True)
    pd.testing.assert_series_equal(*assignments)
    pd.concat(results, ignore_index=True).to_csv(args.out / 'all_metrics.csv', index=False)
    print(f'Compared {len(MODEL_NAMES)} models in each selector using identical training folds and test IDs.')
