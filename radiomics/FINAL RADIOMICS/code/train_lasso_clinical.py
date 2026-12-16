"""Add clinical measurements to the frozen LASSO radiomic feature selections."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from compare_elastic_net_classifiers import ENDPOINT, MODEL_NAMES, SOURCES, candidates
from run_no_gas_culture_pipeline import bootstrap_auc, metrics
from train_final import ROOT, find_cutoff, load_inputs


OUTPUT = ROOT / 'results' / 'lasso_clinical_culture_or_automated_gas'
BASELINE = ROOT / 'results' / 'elastic_net_classifier_comparison' / 'lasso'
PANELS = {
    'Clinical only': (False, ('crp_mg_l', 'pct_ng_ml', 'age', 'sex', 'etiology')),
    'Radiomics + CRP/PCT': (True, ('crp_mg_l', 'pct_ng_ml')),
    'Radiomics + all clinical': (True, ('crp_mg_l', 'pct_ng_ml', 'age', 'sex', 'etiology')),
}
COLUMN_NAMES = {
    'CODE': 'case_id', 'Culture': 'workbook_culture', 'AGE': 'age', 'SEX(male=0, female=1)': 'sex',
    'ETIOLOGY (1-GSD, 2-Alcohol, 3-others, 4-idiopathic)': 'etiology',
    'PCT (ng/ml)': 'pct_ng_ml', 'CRP (mg/l)': 'crp_mg_l',
}


def clinical_input(train, test, audit):
    sheet = pd.read_excel(ROOT / 'inputs' / 'culture_inp_no gas.xlsx', sheet_name='Sheet1',
                          usecols=list(COLUMN_NAMES)).rename(columns=COLUMN_NAMES)
    sheet['case_id'] = sheet.case_id.astype(str).str.strip().str.upper()
    ids = train.index.append(test.index)
    sheet = sheet.set_index('case_id', verify_integrity=True).loc[ids].apply(pd.to_numeric, errors='raise')
    if not sheet.pop('workbook_culture').eq(audit.loc[ids, 'culture']).all():
        raise ValueError('Joined culture records differ from the frozen case audit')
    if sheet[['age', 'crp_mg_l', 'pct_ng_ml']].lt(0).any().any() or np.isinf(sheet.to_numpy()).any():
        raise ValueError('Expected finite nonnegative ages and concentrations')
    if not sheet.sex.dropna().isin([0, 1]).all() or not sheet.etiology.dropna().isin([1, 2, 3, 4]).all():
        raise ValueError('Unexpected sex or etiology coding')
    return sheet


def pipeline(model, panel, signature):
    use_rad, columns = PANELS[panel]
    transforms = []
    numeric = (signature if use_rad else []) + [name for name in columns if name == 'age']
    labs = [name for name in columns if name in ('crp_mg_l', 'pct_ng_ml')]
    categorical = [name for name in columns if name in ('sex', 'etiology')]
    if numeric:
        transforms.append(('numeric', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                                     StandardScaler()), numeric))
    if labs:
        transforms.append(('labs', make_pipeline(FunctionTransformer(np.log1p, feature_names_out='one-to-one'),
                                                  SimpleImputer(strategy='median', keep_empty_features=True),
                                                  StandardScaler()), labs))
    if categorical:
        transforms.append(('categories', make_pipeline(SimpleImputer(strategy='most_frequent'),
                            OneHotEncoder(handle_unknown='ignore', sparse_output=False)), categorical))
    transform = ColumnTransformer(transforms).set_output(transform='pandas')
    return make_pipeline(transform, clone(model))


def paired_comparison(all_metrics, predictions):
    out = []
    rng = np.random.default_rng(42)
    truth = (predictions.loc[predictions.panel.eq('Radiomics only') & predictions.model.eq('Extra Trees')]
             .set_index('case_id', verify_integrity=True).sort_index().y.to_numpy(dtype=int))
    pos, neg = np.flatnonzero(truth == 1), np.flatnonzero(truth == 0)
    ps = rng.choice(len(pos), (4000, len(pos)), replace=True)
    ns = rng.choice(len(neg), (4000, len(neg)), replace=True)

    def bootstrap(score):
        comparison = score[pos, None] - score[None, neg]
        pairs = (comparison > 0) + 0.5 * (comparison == 0)
        return pairs[ps[:, :, None], ns[:, None, :]].mean(axis=(1, 2))

    for model, model_rows in all_metrics.groupby('model', sort=False):
        scores = predictions.loc[predictions.model.eq(model)]
        base_row = model_rows.loc[model_rows.panel.eq('Radiomics only')].iloc[0]
        base = scores.loc[scores.panel.eq('Radiomics only')].set_index('case_id', verify_integrity=True).sort_index()
        baseline = bootstrap(base.probability.to_numpy())
        for row in model_rows.loc[model_rows.panel.ne('Radiomics only')].itertuples():
            compared = scores.loc[scores.panel.eq(row.panel)].set_index('case_id', verify_integrity=True).loc[base.index]
            pd.testing.assert_series_equal(compared.y, base.y)
            low, high = np.percentile(bootstrap(compared.probability.to_numpy()) - baseline, [2.5, 97.5])
            out.append({'panel': row.panel, 'model': model, 'radiomics_auc': base_row.auc,
                        'test_auc': row.auc, 'delta_auc': row.auc - base_row.auc,
                        'delta_ci_low': low, 'delta_ci_high': high,
                        'delta_sensitivity': row.sensitivity - base_row.sensitivity,
                        'delta_specificity': row.specificity - base_row.specificity})
    return pd.DataFrame(out)


def run(out):
    train_rad, test_rad, audit = load_inputs(ROOT / 'features' / 'yao924_features.csv')
    clinical = clinical_input(train_rad, test_rad, audit)
    train = train_rad.join(clinical, validate='one_to_one')
    test = test_rad.join(clinical, validate='one_to_one')
    y = audit.loc[train.index, ENDPOINT]
    truth = audit.loc[test.index, ENDPOINT].to_numpy(dtype=int)
    old = pd.read_csv(BASELINE / 'cv_predictions.csv').query("model == 'Extra Trees'").set_index(
        'case_id', verify_integrity=True).loc[train.index]
    assert old.y.eq(y).all()
    details = json.loads((SOURCES['LASSO'] / 'fold_signatures.json').read_text())
    signature = json.loads((SOURCES['LASSO'] / 'final_signature.json').read_text())['feature_names']
    available = candidates()
    models = {name: available[name] for name in MODEL_NAMES}

    fold_rows, oof = [], []
    for entry in details:
        fold, names = entry['fold'], entry['feature_names']
        fit, val = old.fold.ne(fold), old.fold.eq(fold)
        for panel in PANELS:
            for name, model in models.items():
                estimator = pipeline(model, panel, names).fit(train.loc[fit], y.loc[fit])
                scores = estimator.predict_proba(train.loc[val])[:, 1]
                fold_rows.append({'panel': panel, 'model': name, 'fold': fold,
                                  'auc': roc_auc_score(y.loc[val], scores)})
                oof.append(pd.DataFrame({'panel': panel, 'model': name, 'fold': fold,
                                         'case_id': train.index[val], 'y': y.loc[val].to_numpy(),
                                         'probability': scores}))
        print(f'Completed training CV fold {fold}', flush=True)

    cv_folds = pd.DataFrame(fold_rows)
    oof = pd.concat(oof, ignore_index=True)
    cv = (cv_folds.groupby(['panel', 'model'], as_index=False)
          .agg(cv_auc=('auc', 'mean'), cv_auc_sd=('auc', 'std'))
          .sort_values(['panel', 'cv_auc', 'model'], ascending=[True, False, True]))
    winners = cv.groupby('panel').first().model.to_dict()
    test_rows, predictions, fitted = [], [], {}
    for row in cv.itertuples(index=False):
        oof_rows = oof.loc[oof.panel.eq(row.panel) & oof.model.eq(row.model)]
        cutoff = find_cutoff(oof_rows.y.to_numpy(), oof_rows.probability.to_numpy())['cutoff']
        estimator = pipeline(models[row.model], row.panel, signature).fit(train, y)
        score = estimator.predict_proba(test)[:, 1]
        low, high = bootstrap_auc(truth, score)
        winner = winners[row.panel] == row.model
        test_rows.append({'panel': row.panel, 'model': row.model, 'cv_winner': winner, 'cv_auc': row.cv_auc,
                          'cv_auc_sd': row.cv_auc_sd, 'n_radiomics_features': len(signature) if PANELS[row.panel][0] else 0,
                          'n_clinical_features': len(PANELS[row.panel][1]), 'threshold': cutoff,
                          'test_auc_ci_low': low, 'test_auc_ci_high': high, 'brier': brier_score_loss(truth, score),
                          **metrics(truth, score, cutoff)})
        predictions.append(pd.DataFrame({'panel': row.panel, 'model': row.model, 'case_id': test.index,
                                          'y': truth, 'probability': score, 'prediction': (score >= cutoff).astype(int)}))
        if winner:
            fitted[row.panel] = estimator

    baseline = pd.read_csv(BASELINE / 'test_metrics.csv').rename(columns={'n_features': 'n_radiomics_features'})
    baseline = baseline.assign(panel='Radiomics only', n_clinical_features=0)
    base_predictions = pd.read_csv(BASELINE / 'test_predictions.csv', float_precision='round_trip').assign(
        panel='Radiomics only')
    assert base_predictions.loc[base_predictions.model.eq('Extra Trees'), 'case_id'].tolist() == test.index.tolist()
    assert np.array_equal(base_predictions.loc[base_predictions.model.eq('Extra Trees'), 'y'], truth)
    all_metrics = pd.concat([baseline, pd.DataFrame(test_rows)], ignore_index=True)
    all_predictions = pd.concat([base_predictions, *predictions], ignore_index=True)
    cv_folds = pd.concat([pd.read_csv(BASELINE / 'cv_fold_metrics.csv').drop(columns='selector').assign(
        panel='Radiomics only'), cv_folds], ignore_index=True)
    oof = pd.concat([pd.read_csv(BASELINE / 'cv_predictions.csv').drop(columns='selector').assign(
        panel='Radiomics only'), oof], ignore_index=True)
    paired = paired_comparison(all_metrics, all_predictions)
    out.mkdir(parents=True, exist_ok=False)
    all_metrics.to_csv(out / 'all_metrics.csv', index=False)
    all_predictions.to_csv(out / 'test_predictions.csv', index=False)
    all_metrics.loc[all_metrics.cv_winner].to_csv(out / 'cv_winners.csv', index=False)
    cv_folds.to_csv(out / 'cv_fold_metrics.csv', index=False)
    oof.to_csv(out / 'cv_predictions.csv', index=False)
    paired.to_csv(out / 'paired_vs_radiomics.csv', index=False)
    clinical.join(audit.split).groupby('split').agg(lambda v: int(v.isna().sum())).to_csv(
        out / 'clinical_missing_by_split.csv')
    (out / 'run_settings.json').write_text(json.dumps({
        'endpoint': ENDPOINT, 'clinical_source': 'inputs/culture_inp_no gas.xlsx, Sheet1',
        'signature_source': str(SOURCES['LASSO'].relative_to(ROOT)), 'final_radiomic_features': signature,
        'panels': {panel: {'include_radiomics': use_rad, 'clinical': columns}
                   for panel, (use_rad, columns) in PANELS.items()},
        'threshold_rule': 'Maximum Youden J on training out-of-fold probabilities at threshold >= 0.50',
    }, indent=2) + '\n')
    joblib.dump(fitted, out / 'cv_winning_clinical_models.joblib', compress=3)
    print(all_metrics.loc[all_metrics.cv_winner, ['panel', 'model', 'cv_auc', 'auc',
                                                 'sensitivity', 'specificity', 'f1']].round(4).to_string(index=False))
    for panel, frame in all_metrics.groupby('panel'):
        lead = frame.sort_values('auc', ascending=False).iloc[0]
        print(f'{panel} highest observed test AUC {lead.auc:.4f} ({lead.model})', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.out)
