"""Notebook A1: five classical baselines, voting, and three-stage SVM search."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import SEED
from src.utils import Timer, classification_metrics, save_figure

PCA_COMPONENTS = 150
VALIDATION = ["Validation Accuracy", "Validation Macro-F1"]


def flatten(images):
    pixels = images.reshape(len(images), -1).astype(np.float32)
    pixels /= 255
    return pixels


def validation_scores(y, pred):
    scores = classification_metrics(y, pred)
    return dict(zip(VALIDATION, (scores["accuracy"], scores["macro_f1"])))


def plot_comparison(rows, path):
    ax = pd.DataFrame(rows).set_index("Model")[VALIDATION].plot.bar(figsize=(12, 5), ylim=(0, 1))
    ax.tick_params(axis="x", labelrotation=25)
    save_figure(ax.figure, path)


def pipeline(estimator, dim, name="model", memory=None):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=dim, random_state=SEED)),
        (name, estimator),
    ], memory=memory)


def search_spaces():
    return [
        ("lr", "Logistic Regression", LogisticRegression(max_iter=2000, solver="lbfgs", random_state=SEED),
         {"model__C": [0.001, 0.01, 0.1, 1, 10]}),
        ("knn", "KNN", KNeighborsClassifier(metric="euclidean", algorithm="brute", n_jobs=1),
         {"model__n_neighbors": [3, 5, 7, 11, 15, 21], "model__weights": ["uniform", "distance"]}),
        ("svm", "RBF-SVM", SVC(kernel="rbf", probability=False, cache_size=512, random_state=SEED),
         {"model__C": [1, 10, 100], "model__gamma": [0.0001, 0.0003, 0.001, 0.003]}),
        ("rf", "Random Forest", RandomForestClassifier(max_features="sqrt", bootstrap=True, random_state=SEED, n_jobs=1),
         {"model__n_estimators": [100, 200], "model__max_depth": [15, 30, None]}),
        ("gb", "Histogram Gradient Boosting", HistGradientBoostingClassifier(min_samples_leaf=20, early_stopping=False, random_state=SEED),
         {"model__max_iter": [50, 100], "model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [15, 31]}),
    ]


def tuning_subset(x, y, size):
    indices = np.arange(len(y))
    if size < len(y):
        indices, _ = train_test_split(indices, train_size=size, stratify=y, random_state=SEED)
    return x[indices], y[indices]


def fit_and_measure(model, x, y, xv, yv):
    with Timer() as fit:
        model.fit(x, y)
    with Timer() as inference:
        pred = model.predict(xv)
    return pred, fit.elapsed, inference.elapsed


def run_voting(models, x, y, xv, yv, cv, output):
    calibrated = CalibratedClassifierCV(clone(models["svm"]), method="sigmoid", cv=cv, ensemble=False, n_jobs=1)
    with Timer() as timer:
        calibrated.fit(x, y)
    pd.DataFrame([{"Calibration Time (s)": timer.elapsed}]).to_csv(output / "svm_calibration_time.csv", index=False)
    members = {
        "RBF-SVM (Calibrated)": calibrated,
        "Random Forest": models["rf"],
        "Gradient Boosting": models["gb"],
    }
    classes = calibrated.classes_
    probabilities = []
    rows = []
    for name, model in members.items():
        if not np.array_equal(model.classes_, classes):
            raise ValueError(f"Inconsistent class order: {name}")
        prob = model.predict_proba(xv)
        probabilities.append(prob)
        rows.append({"Model": name, **validation_scores(yv, classes[prob.argmax(axis=1)])})
    probabilities = np.stack(probabilities)
    votes = probabilities.argmax(axis=2)
    hard = np.apply_along_axis(lambda labels: np.bincount(labels, minlength=len(classes)).argmax(), 0, votes)
    predictions = {
        "RBF-SVM (Original)": models["svm"].predict(xv),
        "Hard Voting": classes[hard],
        "Soft Voting": classes[probabilities.mean(axis=0).argmax(axis=1)],
    }
    rows.extend({"Model": name, **validation_scores(yv, pred)} for name, pred in predictions.items())
    pd.DataFrame(rows).to_csv(output / "ensemble_results.csv", index=False)
    unique_counts = np.array([len(np.unique(pred)) for pred in votes.T])
    agreement = pd.DataFrame({"Agreement": ["All agree", "Two agree", "All disagree"],
                              "Count": np.bincount(unique_counts, minlength=4)[1:]})
    agreement["Percentage"] = agreement["Count"] / len(yv) * 100
    agreement.to_csv(output / "ensemble_agreement.csv", index=False)
    plot_comparison(rows, output / "ensemble_comparison.png")
    return rows


def optimize_svm(x, y, xv, yv, cv, output, smoke):
    out = output / "svm_optimization"
    out.mkdir()
    xt, yt = tuning_subset(x, y, 300 if smoke else 10000)
    dim = 12 if smoke else PCA_COMPONENTS
    stage1 = {"svm__C": [3] if smoke else [3, 10, 30], "svm__gamma": [0.0003] if smoke else [0.0003, 0.001, 0.003]}
    stage2 = [{"svm__C": [1], "svm__gamma": [0.0001]}] if smoke else [
        {"svm__C": [0.3, 1, 3, 10], "svm__gamma": [0.00003, 0.0001]},
        {"svm__C": [0.3, 1], "svm__gamma": [0.0003]},
    ]
    columns = ["param_svm__C", "param_svm__gamma", "mean_train_accuracy", "mean_test_accuracy",
               "std_test_accuracy", "mean_test_macro_f1", "mean_fit_time"]
    with TemporaryDirectory(prefix="part-a-svm-") as cache:
        model = pipeline(SVC(kernel="rbf", probability=False, cache_size=1024, random_state=SEED),
                         dim, name="svm", memory=cache)

        def run_grid(grid):
            search = GridSearchCV(model, grid, cv=cv, scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
                                  refit=False, n_jobs=1, return_train_score=True, error_score="raise")
            search.fit(xt, yt)
            return pd.DataFrame(search.cv_results_)

        first = run_grid(stage1)[[*columns, "rank_test_accuracy"]]
        first = first.sort_values("mean_test_accuracy", ascending=False, kind="stable")
        first.to_csv(out / "svm_tuning_results.csv", index=False)
        initial = pd.concat([first[columns], run_grid(stage2)[columns]], ignore_index=True)
        initial = initial.sort_values("mean_test_accuracy", ascending=False, kind="stable")
        initial.to_csv(out / "all_tuning_results.csv", index=False)
        heatmap = initial.pivot(index=columns[0], columns=columns[1], values="mean_test_accuracy")
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(heatmap, annot=True, fmt=".3f", cmap="Blues", ax=ax)
        ax.set(xlabel="Gamma", ylabel="C", title="RBF-SVM mean CV accuracy (PCA held fixed)")
        save_figure(fig, out / "svm_tuning_heatmap.png")
        c, gamma = initial.iloc[0][columns[:2]]
        pca_col = "param_pca__n_components"
        extra = run_grid({"pca__n_components": [8] if smoke else [100, 300], "svm__C": [float(c)],
                          "svm__gamma": [float(gamma) / 2, float(gamma), float(gamma) * 2]})
        combined = pd.concat([initial.assign(**{pca_col: dim}), extra], ignore_index=True)
        combined = combined[[pca_col, *columns[:-1]]].sort_values("mean_test_accuracy", ascending=False, kind="stable")
        combined.to_csv(out / "final_tuning_results.csv", index=False)
        best = combined.iloc[0]
        params = {"pca__n_components": int(best[pca_col]), "svm__C": float(best[columns[0]]),
                  "svm__gamma": float(best[columns[1]])}
    final_model = clone(model).set_params(memory=None, **params)
    pred, fit, inference = fit_and_measure(final_model, x, y, xv, yv)
    metrics = validation_scores(yv, pred)
    row = {"Model": "RBF-SVM (Further Optimized)", **metrics,
           "PCA Components": params["pca__n_components"], "C": params["svm__C"], "Gamma": params["svm__gamma"],
           "Training Time": fit, "Prediction Time": inference}
    pd.DataFrame([row]).to_csv(out / "final_svm_result.csv", index=False)
    return final_model, row, pred


def run_experiment(x, y, xv, yv, output: Path, smoke: bool):
    x, xv = flatten(x), flatten(xv)
    dim = 12 if smoke else PCA_COMPONENTS
    xt, yt = tuning_subset(x, y, 300 if smoke else 8000)
    cv = StratifiedKFold(n_splits=2 if smoke else 3, shuffle=True, random_state=SEED)
    rows, models, predictions = [], {}, {}
    for key, name, estimator, grid in search_spaces():
        print(f"[A1] {name}", flush=True)
        if smoke:
            grid = {param: values[:1] for param, values in grid.items()}
            if key in {"rf", "gb"}:
                grid["model__n_estimators" if key == "rf" else "model__max_iter"] = [5]
        model = pipeline(estimator, dim)
        search = GridSearchCV(model, grid, cv=cv, scoring="accuracy", n_jobs=1 if smoke else 2,
                              refit=False, return_train_score=True, error_score="raise")
        with Timer() as timer:
            search.fit(xt, yt)
        cv_results = pd.DataFrame(search.cv_results_)
        cv_results.to_csv(output / f"{key}_cv_results.csv", index=False)
        ax = cv_results["mean_test_score"].plot(marker="o", title=f"{name} Grid Search")
        ax.set(xlabel="Parameter candidate", ylabel="Mean CV accuracy")
        save_figure(ax.figure, output / f"{key}_grid_search.png")
        model.set_params(**search.best_params_)
        pred, fit, inference = fit_and_measure(model, x, y, xv, yv)
        metrics = validation_scores(yv, pred)
        predictions[name] = pred
        row = {"Model": name, "Best Parameters": str(search.best_params_), "CV Accuracy": search.best_score_, **metrics,
               "Grid Search Time (s)": timer.elapsed, "Training Time (s)": fit, "Inference Time (s)": inference}
        rows.append(row)
        pd.DataFrame([row]).to_csv(output / f"{key}_result.csv", index=False)
        if key in {"svm", "rf", "gb"}:
            models[key] = model
    pd.DataFrame(rows).to_csv(output / "classical_validation_results.csv", index=False)
    pca = models["svm"].named_steps["pca"]
    fig, ax = plt.subplots()
    ax.plot(np.arange(1, dim + 1), np.cumsum(pca.explained_variance_ratio_))
    ax.set(xlabel="PCA components", ylabel="Cumulative explained variance", ylim=(0, 1.02))
    save_figure(fig, output / "pca_explained_variance.png")
    print("[A1] Calibrated voting and SVM optimization", flush=True)
    voting_rows = run_voting(models, x, y, xv, yv, cv, output)
    del models, xt, yt
    svm, optimized, pred = optimize_svm(x, y, xv, yv, cv, output, smoke)
    predictions["RBF-SVM (Optimized)"] = pred
    comparison = pd.DataFrame([*voting_rows, optimized])[["Model", *VALIDATION]]
    comparison = comparison.sort_values("Validation Accuracy", ascending=False)
    comparison.to_csv(output / "svm_optimization" / "all_model_comparison.csv", index=False)
    plot_comparison(comparison, output / "svm_optimization" / "all_model_comparison.png")
    final_comparison = pd.DataFrame([*rows, optimized])[["Model", *VALIDATION]]
    final_comparison = final_comparison.sort_values("Validation Accuracy", ascending=False)
    final_comparison.to_csv(output / "svm_optimization" / "final_model_comparison.csv", index=False)
    plot_comparison(final_comparison, output / "svm_optimization" / "final_model_comparison.png")
    return svm, rows, optimized, predictions


def export_model(model, path):
    joblib.dump(model, path)
