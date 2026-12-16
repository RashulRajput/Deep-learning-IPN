"""Compare classifiers using only the saved fold-specific radiomics signatures."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from run_lasso import models
from run_no_gas_culture_pipeline import bootstrap_auc, metrics

matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42


def candidates():
    result = models()
    result.update({
        'Ridge logistic': LogisticRegression(C=1.0, max_iter=2000, random_state=SEED),
        'Random Forest': RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, max_features='sqrt', n_jobs=1,
            random_state=SEED,
        ),
        'XGBoost': XGBClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.05, min_child_weight=3,
            reg_lambda=2, eval_metric='logloss', tree_method='hist', n_jobs=1,
            random_state=SEED,
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=2, min_samples_leaf=5,
            random_state=SEED,
        ),
        'AdaBoost': AdaBoostClassifier(n_estimators=100, learning_rate=0.20, random_state=SEED),
        'Gaussian Naive Bayes': GaussianNB(),
        'Linear SVM': SVC(kernel='linear', C=1.0, probability=True, random_state=SEED),
    })
    return result


def pipeline(model):
    return make_pipeline(
        SimpleImputer(strategy='median'), StandardScaler(), clone(model),
    ).set_output(transform='pandas')


def training_cutoff(y, probabilities):
    fpr, tpr, thresholds = roc_curve(y, probabilities, drop_intermediate=False)
    rows = pd.DataFrame({'threshold': thresholds, 'sensitivity': tpr, 'specificity': 1 - fpr})
    positive = probabilities >= .50
    rows.loc[len(rows)] = [.50, positive[y == 1].mean(), (~positive[y == 0]).mean()]
    rows = rows.loc[rows.threshold.between(.50, 1)].copy()
    rows['youden_j'] = (rows.sensitivity + rows.specificity - 1).round(12)
    return rows.sort_values(['youden_j', 'specificity', 'threshold'], ascending=False).iloc[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--models', nargs='+', choices=tuple(candidates()),
                        help='Run only the named classifiers. The default runs all available classifiers.')
    args = parser.parse_args()
    data = args.root / 'inputs'
    out = args.out or args.root / 'radiomics_only_models'
    if out.exists():
        raise FileExistsError(out)
    audit = pd.read_csv(data / 'endpoint_audit.csv').set_index('case_id', verify_integrity=True)
    train = pd.read_csv(data / 'train_features.csv', index_col='case_id').sort_index()
    test = pd.read_csv(data / 'test_features.csv', index_col='case_id').sort_index()
    if (train.shape != (77, 924) or test.shape != (34, 924) or
            not train.index.is_unique or not test.index.is_unique or
            not train.columns.equals(test.columns) or not train.index.intersection(test.index).empty or
            set(train.index) != set(audit.query("split == 'train_cv'").index) or
            set(test.index) != set(audit.query("split == 'locked_test'").index)):
        raise ValueError('Unexpected case split or feature table')
    y = audit.loc[train.index, 'culture_or_gas'].to_numpy(dtype=int)
    folds = pd.read_csv(data / 'prior_cv_predictions.csv').query("model == 'Extra Trees'")
    folds = folds.set_index('case_id', verify_integrity=True).loc[train.index]
    if not np.array_equal(folds.y.to_numpy(dtype=int), y):
        raise ValueError('Saved folds have different endpoint labels')
    signatures = {int(entry['fold']): entry['feature_names'] for entry in
                  json.loads((data / 'fold_signatures.json').read_text())}
    final_names = json.loads((data / 'model_and_cutoff.json').read_text())['feature_names_in_order']
    available = candidates()
    model_names = dict.fromkeys(args.models or available)
    models_by_name = {name: available[name] for name in model_names}

    fold_metrics, oof_predictions = [], []
    for fold, feature_names in sorted(signatures.items()):
        is_val = folds.fold.eq(fold).to_numpy()
        xt, xv = train.loc[~is_val, feature_names], train.loc[is_val, feature_names]
        for name, classifier in models_by_name.items():
            fitted = pipeline(classifier).fit(xt, y[~is_val])
            prob = fitted.predict_proba(xv)[:, 1]
            fold_metrics.append({'fold': fold, 'model': name, 'auc': roc_auc_score(y[is_val], prob)})
            oof_predictions.append(pd.DataFrame({
                'fold': fold, 'model': name, 'case_id': xv.index, 'y': y[is_val], 'probability': prob,
            }))

    folds_table = pd.DataFrame(fold_metrics)
    oof = pd.concat(oof_predictions, ignore_index=True)
    cv = folds_table.groupby('model', as_index=False).agg(cv_auc=('auc', 'mean'), cv_auc_sd=('auc', 'std'))
    cv = cv.sort_values(['cv_auc', 'model'], ascending=[False, True])
    winner = cv.model.iloc[0]
    cutoffs = {
        name: training_cutoff(d.y.to_numpy(), d.probability.to_numpy())
        for name, d in oof.groupby('model')
    }

    truth = audit.loc[test.index, 'culture_or_gas'].to_numpy(dtype=int)
    out.mkdir(parents=True)
    summary, tests = [], []
    for row in cv.itertuples(index=False):
        fitted = pipeline(models_by_name[row.model]).fit(train.loc[:, final_names], y)
        prob = fitted.predict_proba(test.loc[:, final_names])[:, 1]
        choice = cutoffs[row.model]
        threshold = float(choice.threshold)
        decisions = prob >= threshold
        low, high = bootstrap_auc(truth, prob)
        summary.append({
            'model': row.model, 'selected_by_cv': row.model == winner, 'cv_auc': row.cv_auc,
            'cv_auc_sd': row.cv_auc_sd, 'threshold': threshold, 'test_auc_ci_low': low,
            'test_auc_ci_high': high, **metrics(truth, prob, threshold),
        })
        tests.append(pd.DataFrame({
            'case_id': test.index, 'model': row.model, 'y': truth,
            'probability': prob, 'prediction': decisions.astype(int),
        }))
        if row.model == winner:
            joblib.dump(fitted, out / 'cv_winner.joblib')
            fig, ax = plt.subplots(figsize=(5.5, 4.8), layout='constrained')
            ConfusionMatrixDisplay.from_predictions(
                truth, decisions, labels=[0, 1], display_labels=['Negative', 'Positive'],
                ax=ax, cmap='Blues', colorbar=False,
            )
            ax.set(title=f'{winner} · Training CV cutoff {threshold:.3f}',
                   xlabel='Model prediction', ylabel='Culture or automated CT gas')
            fig.savefig(out / 'cv_winner_confusion_matrix.png', dpi=250)
            plt.close(fig)

    results = pd.DataFrame(summary)
    results.to_csv(out / 'model_comparison.csv', index=False)
    pd.concat(tests, ignore_index=True).to_csv(out / 'test_predictions.csv', index=False)
    folds_table.to_csv(out / 'cv_fold_metrics.csv', index=False)
    oof.to_csv(out / 'cv_predictions.csv', index=False)
    pd.DataFrame(cutoffs).T.rename_axis('model').to_csv(out / 'training_cutoffs.csv')
    (out / 'settings.json').write_text(json.dumps({
        'winner_by_training_cv_auc': winner, 'seed': SEED,
        'final_lasso_features': final_names, 'fold_lasso_features': signatures,
        'threshold_rule': 'Maximum Youden J on training CV probabilities at thresholds >= 0.50',
        'classifier_parameters': {name: model.get_params() for name, model in models_by_name.items()},
    }, default=str, indent=2) + '\n')
    fig, ax = plt.subplots(figsize=(8.4, 6.0), layout='constrained')
    index = np.arange(len(results))
    ax.scatter(results.cv_auc, index, label='Training 5-fold CV', color='#007f78', s=44)
    ax.scatter(results.auc, index, label='Internal holdout', color='#b56b21', marker='D', s=35)
    ax.axvline(.50, color='0.7', ls='--')
    ax.set(yticks=index, yticklabels=results.model, xlabel='ROC AUC',
           title='Radiomics-only models · same 77 training and 34 test cases', xlim=(.25, 1))
    ax.invert_yaxis()
    ax.legend(frameon=False)
    fig.savefig(out / 'auc_comparison.png', dpi=230)
    plt.close(fig)
    print(results[['model','cv_auc','auc','sensitivity','specificity','balanced_accuracy','f1']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
