"""Replace LASSO with elastic net on the frozen culture-or-automated-gas cohort."""
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from run_lasso import LAMBDAS, SEED
from train_final import ROOT, load_inputs, run
from train_yao_replication import screen


ENDPOINT = 'culture_or_automated_gas'
RATIOS = (0.25, 0.50, 0.75)
DESTINATION = ROOT / 'results' / 'elastic_net_culture_or_automated_gas'


def elastic_path(x, y, ratio):
    model = LogisticRegression(
        solver='saga', l1_ratio=ratio, max_iter=20000, tol=1e-5,
        random_state=SEED, warm_start=True,
    )
    for penalty in LAMBDAS:
        model.set_params(C=1.0 / (len(y) * penalty), max_iter=20000).fit(x, y)
        if model.n_iter_[0] >= model.max_iter:
            model.set_params(max_iter=100000).fit(x, y)
        if model.n_iter_[0] >= model.max_iter:
            raise RuntimeError(f'Elastic Net did not converge at lambda {penalty:.6g}, ratio {ratio}')
        yield penalty, model


def evaluate_ratio(pieces, screened, y, ratio):
    rows = []
    for fold, (xt, xv, y_fit, y_val) in enumerate(pieces, 1):
        for penalty, model in elastic_path(xt, y_fit, ratio):
            score = model.predict_proba(xv)[:, 1]
            rows.append({'inner_fold': fold, 'lambda': penalty, 'l1_ratio': ratio,
                         'binomial_deviance': 2 * log_loss(y_val, score, labels=[0, 1])})
    coefficients = {penalty: model.coef_[0].copy() for penalty, model in elastic_path(screened, y, ratio)}
    return rows, ratio, coefficients


def fit_elastic_net(x, y, seed):
    raw = x.to_numpy(dtype=float)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pieces = []
    for fit, val in inner.split(raw, y):
        xt, xv, _, _ = screen(raw[fit], raw[val], y[fit])
        pieces.append((xt, xv, y[fit], y[val]))
    details = {}
    screened, _, indices, fallback = screen(raw, raw, y, audit=details)
    outcomes = Parallel(n_jobs=len(RATIOS))(
        delayed(evaluate_ratio)(pieces, screened, y, ratio) for ratio in RATIOS
    )
    deviations = pd.DataFrame([row for rows, _, _ in outcomes for row in rows])
    paths = {ratio: pd.DataFrame(coefs, index=x.columns[indices]).rename_axis('feature')
             for _, ratio, coefs in outcomes}
    grid = deviations.groupby(['l1_ratio', 'lambda']).binomial_deviance.agg(['mean', 'std', 'count'])
    grid['se'] = grid['std'] / np.sqrt(grid['count'])
    ranking = grid.reset_index().sort_values(['mean', 'lambda', 'l1_ratio'], ascending=[True, False, False])
    minimum = ranking.iloc[0]
    for candidate in ranking.to_dict('records'):
        ratio, penalty = candidate['l1_ratio'], candidate['lambda']
        path = paths[ratio]
        keep = path[penalty].abs().gt(1e-10)
        if keep.any():
            names = path.index[keep].tolist()
            selection = 'minimum_deviance' if (ratio, penalty) == (minimum.l1_ratio, minimum['lambda']) else (
                'minimum_deviance_with_nonzero_features')
            break
    else:
        ratio, penalty = float(minimum.l1_ratio), float(minimum['lambda'])
        path = paths[ratio]
        names = path.index[:1].tolist()
        selection = 'first_screened_feature'
    details.update({'lambda_min': float(minimum['lambda']), 'lambda_used': float(penalty),
                    'l1_ratio_min': float(minimum.l1_ratio), 'l1_ratio_used': float(ratio),
                    'p_value_fallback': bool(fallback), 'lambda_selection': selection,
                    'n_selected': len(names), 'feature_names': names})
    return names, path, grid.loc[ratio], deviations, details


def plot_elastic_net(curve, path, names, penalty, output):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    axes[0].errorbar(np.log(curve.index), curve['mean'], yerr=curve['se'], fmt='o-', ms=3, capsize=2)
    axes[0].set(title='Inner five-fold CV at selected L1 ratio', xlabel='log(λ)', ylabel='Mean binomial deviance')
    x = np.log(path.columns.to_numpy())
    axes[1].plot(x, path.to_numpy().T, color='#b6c5d5', alpha=.6)
    axes[1].plot(x, path.loc[names].to_numpy().T, linewidth=1.1)
    axes[1].set(title='Elastic Net coefficient paths', xlabel='log(λ)', ylabel='Standardized coefficient')
    for ax in axes:
        ax.axvline(np.log(penalty), color='#283748', linestyle='--', label=f'Selected λ {penalty:.4g}')
        ax.legend()
    figure.savefig(output, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DESTINATION)
    args = parser.parse_args()
    run(ENDPOINT, args.out, *load_inputs(ROOT / 'features' / 'yao924_features.csv'),
        fit_selector=fit_elastic_net, plot_signature=plot_elastic_net,
        plot_name='elastic_net_deviance_and_path.png')


if __name__ == '__main__':
    main()
