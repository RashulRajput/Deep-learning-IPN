"""Run the Radiomics 5 model pipeline on culture and gas composite labels."""

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train_yao_replication import SEED, screen

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def candidates():
    return {
        "Ridge logistic": (
            LogisticRegression(max_iter=2000, random_state=SEED),
            {"C": [0.025, 0.1, 0.5, 2.0], "class_weight": [None, "balanced"]},
            [1, 4, 12, 32],
        ),
        "RBF SVM": (
            SVC(probability=True, random_state=SEED),
            {"C": [0.25, 1.0, 4.0], "gamma": ["scale", 0.05]},
            [4, 12, 32],
        ),
        "Extra Trees": (
            ExtraTreesClassifier(n_estimators=250, n_jobs=1, random_state=SEED),
            {"min_samples_leaf": [2, 5], "max_features": [0.5, 1.0]},
            [4, 12, 32],
        ),
        "Tuned LightGBM": (
            lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.03,
                max_depth=3,
                num_leaves=7,
                n_jobs=1,
                verbosity=-1,
                random_state=SEED,
            ),
            {"min_child_samples": [5, 10, 15], "reg_lambda": [1.0, 5.0]},
            [4, 12, 32],
        ),
    }


def fit_scores(estimator, params, feature_count, x_fit, y_fit, x_eval):
    fit_x, eval_x = x_fit[:, :feature_count], x_eval[:, :feature_count]
    model = clone(estimator).set_params(**params)
    if isinstance(model, lgb.LGBMClassifier):
        fit_x, eval_x = pd.DataFrame(fit_x), pd.DataFrame(eval_x)
    model.fit(fit_x, y_fit)
    return model.predict_proba(eval_x)[:, 1]


def cross_validate(x, y, case_ids, feature_names):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y))
    predictions = []
    fold_rows = []
    selection_rows = []

    for fold_number, (train, val) in enumerate(folds, 1):
        inner = StratifiedKFold(4, shuffle=True, random_state=SEED + fold_number)
        inner_data = []
        for fit, eval in inner.split(x[train], y[train]):
            fit_ids, eval_ids = train[fit], train[eval]
            xt, xv, _, _ = screen(x[fit_ids], x[eval_ids], y[fit_ids])
            inner_data.append((xt, y[fit_ids], xv, y[eval_ids]))

        training, validation, indices, _ = screen(x[train], x[val], y[train])
        for name, (estimator, grid, feature_counts) in candidates().items():
            best_auc = -np.inf
            for count in feature_counts:
                for params in ParameterGrid(grid):
                    aucs = [
                        roc_auc_score(y_eval, fit_scores(estimator, params, count, xt, y_fit, xv))
                        for xt, y_fit, xv, y_eval in inner_data
                    ]
                    mean_auc = float(np.mean(aucs))
                    if mean_auc > best_auc:
                        best_auc = mean_auc
                        best_count = count
                        best_params = params

            probabilities = fit_scores(
                estimator, best_params, best_count, training, y[train], validation
            )
            predictions.extend(
                {
                    "case_id": case_ids[val_index],
                    "model": name,
                    "fold": fold_number,
                    "y": int(y[val_index]),
                    "probability": float(probability),
                }
                for val_index, probability in zip(val, probabilities)
            )
            auc = roc_auc_score(y[val], probabilities)
            fold_rows.append({"model": name, "fold": fold_number, "auc": auc})
            selection_rows.append(
                {
                    "model": name,
                    "fold": fold_number,
                    "inner_cv_auc": best_auc,
                    "params": json.dumps(best_params, sort_keys=True),
                    "features": json.dumps(feature_names[indices[:best_count]].tolist()),
                }
            )
            print(f"Fold {fold_number} | {name} | AUC {auc:.4f}", flush=True)

    predictions = pd.DataFrame(predictions)
    fold_rows = pd.DataFrame(fold_rows)
    summary = (
        fold_rows.groupby("model", as_index=False)
        .agg(mean_cv_auc=("auc", "mean"), sd_cv_auc=("auc", "std"))
        .sort_values("mean_cv_auc", ascending=False)
    )
    return predictions, fold_rows, summary, pd.DataFrame(selection_rows)


def select_cutoff(oof):
    fpr, sensitivity, cutoffs = roc_curve(oof.y, oof.probability, drop_intermediate=False)
    table = pd.DataFrame(
        {
            "threshold": cutoffs,
            "specificity": 1 - fpr,
            "sensitivity": sensitivity,
        }
    )
    table = table[table.threshold >= 0.50].copy()
    table["youden_j"] = (table.specificity + table.sensitivity - 1).round(12)
    ranking = table.sort_values(
        ["youden_j", "specificity", "threshold"], ascending=False
    )
    row = ranking.iloc[0]
    return row.to_dict()


def metrics(y, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    negative_predictive_value = tn / (tn + fn) if (tn + fn) else 0.0
    return {
        "auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(y, probabilities),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "negative_predictive_value": negative_predictive_value,
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def fit_final(features, y, winner):
    estimator, grid, feature_counts = candidates()[winner]
    x = features.to_numpy(dtype=float)
    inner = StratifiedKFold(4, shuffle=True, random_state=SEED)
    tuning = []

    for count in feature_counts:
        for params in ParameterGrid(grid):
            aucs = []
            for fit, val in inner.split(x, y):
                xt, xv, _, _ = screen(x[fit], x[val], y[fit])
                aucs.append(
                    roc_auc_score(
                        y[val],
                        fit_scores(estimator, params, count, xt, y[fit], xv),
                    )
                )
            tuning.append((float(np.mean(aucs)), count, params))

    inner_auc, count, params = max(tuning, key=lambda row: row[0])
    _, _, indices, fallback = screen(x, x, y)
    names = features.columns[indices[:count]].tolist()
    pipeline = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        clone(estimator).set_params(**params),
    ).fit(features.loc[:, names], y)
    return pipeline, {
        "model": winner,
        "selected_columns_in_order": names,
        "hyperparameters": params,
        "inner_cv_auc_at_selected_settings": inner_auc,
        "seed": SEED,
        "p_value_fallback": bool(fallback),
    }


def bootstrap_auc(y, scores):
    rng = np.random.default_rng(SEED)
    positive = scores[y == 1]
    negative = scores[y == 0]
    aucs = []
    for _ in range(5000):
        pos = rng.choice(positive, len(positive), replace=True)
        neg = rng.choice(negative, len(negative), replace=True)
        aucs.append(np.mean((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)))
    return np.quantile(aucs, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    labels = pd.read_csv(args.labels)
    required = {"case_id", "culture"}
    if not required.issubset(labels.columns):
        raise ValueError("No-gas labels require case_id and culture columns")
    labels["case_id"] = labels["case_id"].astype(str).str.strip().str.upper()
    labels["culture"] = pd.to_numeric(labels["culture"], errors="raise").astype(int)
    if set(labels["culture"]) != {0, 1}:
        raise ValueError("Culture must contain both 0 and 1")
    if labels["case_id"].duplicated().any():
        raise ValueError("Duplicate case_id in no-gas culture labels")

    train_features = pd.read_csv(args.root / "inputs" / "train_features.csv", index_col="case_id")
    test_features = pd.read_csv(args.root / "inputs" / "test_features.csv", index_col="case_id")
    audit = pd.read_csv(args.root / "inputs" / "endpoint_audit.csv")
    audit["case_id"] = audit["case_id"].astype(str).str.strip().str.upper()

    cohort_ids = set(labels["case_id"])
    train_ids = set(train_features.index) & cohort_ids
    test_ids = set(test_features.index) & cohort_ids
    if cohort_ids != train_ids | test_ids:
        missing = sorted(cohort_ids - train_ids - test_ids)
        raise ValueError(f"No-gas culture labels missing from radiomics features: {missing}")

    train_features = train_features.loc[
        sorted(train_ids, key=lambda value: audit.set_index("case_id").loc[value, "split"] if value in audit.set_index("case_id").index else "")
    ]
    test_features = test_features.loc[sorted(test_ids)]
    train_features = train_features.sort_index()
    test_features = test_features.sort_index()

    audit_map = audit.set_index("case_id")
    culture_map = labels.set_index("case_id")["culture"]
    cohort_feature_ids = set(train_features.index) | set(test_features.index)
    missing_audit = sorted(cohort_feature_ids - set(audit_map.index))
    if missing_audit:
        raise ValueError(f"No-gas cohort missing endpoint audit rows: {missing_audit}")

    target_map = pd.Series(
        np.maximum(
            culture_map.reindex(audit_map.index).fillna(0).to_numpy(dtype=int),
            audit_map["gas_present"].fillna(0).to_numpy(dtype=int),
        ),
        index=audit_map.index,
        name="target",
    )
    y_train = target_map.loc[train_features.index].to_numpy(dtype=int)
    y_test = target_map.loc[test_features.index].to_numpy(dtype=int)
    x_train = train_features.to_numpy(dtype=float)

    prediction_rows, fold_rows, summary, selection_rows = cross_validate(
        x_train, y_train, train_features.index.to_numpy(), train_features.columns
    )

    winner = summary.iloc[0]["model"]
    winner_oof = prediction_rows[prediction_rows.model.eq(winner)].set_index("case_id")
    winner_oof = pd.DataFrame(
        {"y": target_map.loc[winner_oof.index].to_numpy(dtype=int),
         "probability": winner_oof["probability"].to_numpy()}
    )
    cutoff = select_cutoff(winner_oof)

    model, metadata = fit_final(train_features, y_train, winner)
    scores = model.predict_proba(test_features.loc[:, metadata["selected_columns_in_order"]])[:, 1]
    test_result = metrics(y_test, scores, cutoff["threshold"])
    ci_low, ci_high = bootstrap_auc(y_test, scores)

    args.out.mkdir(parents=True, exist_ok=False)
    prediction_rows.to_csv(args.out / "cv_predictions.csv", index=False)
    fold_rows.to_csv(args.out / "cv_fold_metrics.csv", index=False)
    summary.to_csv(args.out / "cv_model_comparison.csv", index=False)
    selection_rows.to_csv(args.out / "inner_cv_selection.csv", index=False)

    test_predictions = pd.DataFrame(
        {
            "case_id": test_features.index,
            "y": y_test,
            "probability": scores,
            "prediction": (scores >= cutoff["threshold"]).astype(int),
        }
    )
    test_predictions.to_csv(args.out / "test_predictions.csv", index=False)
    pd.DataFrame([{
        "rule": "training_cv_youden",
        "model": winner,
        "endpoint": "culture_or_gas",
        "n_train": len(train_features),
        "n_test": len(test_features),
        "test_positive": int(y_test.sum()),
        "test_negative": int((y_test == 0).sum()),
        **test_result,
    }]).to_csv(
        args.out / "test_metrics.csv", index=False
    )
    pd.DataFrame([{
        "rule": "training_cv_youden",
        "model": winner,
        "endpoint": "culture_or_gas",
        "n_train": len(train_features),
        "n_test": len(test_features),
        "test_positive": int(y_test.sum()),
        "test_negative": int((y_test == 0).sum()),
        "threshold": cutoff["threshold"],
        "auc_ci_low": ci_low,
        "auc_ci_high": ci_high,
    }]).to_csv(args.out / "model_summary.csv", index=False)

    (args.out / "model_and_cutoff.json").write_text(
        json.dumps(
            {
                **metadata,
                "endpoint": "culture_or_gas",
                "gas_present": 0,
                "cutoff": cutoff,
                "cutoff_method": "Maximize Youden J on culture-or-gas training OOF scores at cutoffs of at least 0.50.",
                "n_train": len(train_features),
                "n_test": len(test_features),
                "test_auc_ci_method": "5000 draws of the stratified case bootstrap, percentile interval",
            },
            indent=2,
        )
        + "\n"
    )
    joblib.dump(model, args.out / "model.joblib")

    matrix = confusion_matrix(y_test, (scores >= cutoff["threshold"]).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.8, 5))
    ConfusionMatrixDisplay(matrix, display_labels=["Negative", "Positive"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set(
        title=f"{winner} · {len(test_features)} culture-or-gas cases",
        xlabel="Predicted culture or gas",
        ylabel="Actual culture or gas",
    )
    fig.tight_layout()
    fig.savefig(args.out / "confusion_matrix.png", dpi=250)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(y_test, scores, name=winner, ax=axes[0], plot_chance_level=True)
    axes[0].set_title("ROC · culture-or-gas holdout")
    PrecisionRecallDisplay.from_predictions(y_test, scores, name=winner, ax=axes[1], plot_chance_level=True)
    axes[1].set_title("Precision-recall · culture-or-gas holdout")
    fig.tight_layout()
    fig.savefig(args.out / "roc_and_precision_recall.png", dpi=250)
    plt.close(fig)

    print(json.dumps({"winner": winner, "cutoff": cutoff, "test_metrics": test_result}, indent=2))


if __name__ == "__main__":
    main()
