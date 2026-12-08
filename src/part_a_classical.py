"""[組員 1 / Part A 負責人] Part A1: CIFAR-10 傳統機器學習模型與集成學習實驗。

任務內容（對應 Spec Part A1）：
1. 載入 cifar_train.npz，以分層抽樣 (stratified) 切分 train / val / held-out test。
2. 像素標準化（僅在 train 上 fit StandardScaler；可選 PCA 降維加速訓練）。
3. 訓練並以 K-fold CV + GridSearch 調參 5 種模型：
   - Logistic Regression (multiclass)
   - KNN (必調 k)
   - RBF-SVM (必調 C 與 gamma)
   - Random Forest
   - Boosting (AdaBoost 或 HistGradientBoosting / GradientBoosting)
4. 集成實驗（二選一，預設 Hard vs Soft Voting 比較，亦可改 Bagging OOB 比較）。
5. 將表現最好的單一傳統模型（或其集成若題目要求單一模型：注意 Spec p.6 註明
   "one of Logistic Regression, KNN, SVM, RF, Boosting"）與前處理器存至 models/cifar_classical.joblib，
   並將指標與 test 預測存至 outputs/part_a/ 供 Part A3 彙整。

執行方式：
    python -m src.part_a_classical
"""

from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    BaggingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (
    CIFAR_CLASSICAL_MODEL_PATH,
    PART_A_OUT_DIR,
    SEED,
)
from src.data_loader import load_cifar, split_cifar
from src.utils import (
    Timer,
    classification_metrics,
    ensure_dirs,
    save_json,
    set_seed,
)

# TODO (組員 A): 調整調參用的訓練子集大小與 PCA 維度，平衡執行時間與準確率
TUNE_SUBSET_SIZE = 8000  # GridSearchCV 子集大小（依 Spec 規則 3：可先在子集調參，再用完整訓練集訓練最終模型）
USE_PCA = True
PCA_COMPONENTS = 150     # TODO (組員 A): 可比較 100 / 150 / 200 或不使用 PCA 對各模型表現的影響
CV_FOLDS = 3


def preprocess_features(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    use_pca: bool = USE_PCA,
    n_components: int = PCA_COMPONENTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler, PCA | None]:
    """Flatten images, fit StandardScaler (and optional PCA) on train set only."""
    X_tr_flat = X_train.reshape(len(X_train), -1).astype(np.float32) / 255.0
    X_va_flat = X_val.reshape(len(X_val), -1).astype(np.float32) / 255.0
    X_te_flat = X_test.reshape(len(X_test), -1).astype(np.float32) / 255.0

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_flat)
    X_va_scaled = scaler.transform(X_va_flat)
    X_te_scaled = scaler.transform(X_te_flat)

    pca = None
    if use_pca:
        pca = PCA(n_components=n_components, random_state=SEED)
        X_tr_scaled = pca.fit_transform(X_tr_scaled)
        X_va_scaled = pca.transform(X_va_scaled)
        X_te_scaled = pca.transform(X_te_scaled)

    return X_tr_scaled, X_va_scaled, X_te_scaled, scaler, pca


def get_model_search_spaces() -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Define the 5 required models and their GridSearch hyperparameter spaces."""
    # TODO (組員 A): 擴充或微調各模型的搜尋範圍（務必將最終搜尋範圍與最佳參數寫入報告）
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, random_state=SEED),
            {"C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "KNN": (
            KNeighborsClassifier(n_jobs=-1),
            {"n_neighbors": [3, 5, 9, 15], "weights": ["uniform", "distance"]},
        ),
        "RBF_SVM": (
            SVC(kernel="rbf", probability=True, random_state=SEED),
            {"C": [1.0, 5.0, 10.0], "gamma": ["scale", 0.01, 0.001]},
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [15, 25, None]},
        ),
        "Boosting": (
            HistGradientBoostingClassifier(random_state=SEED),
            {"learning_rate": [0.05, 0.1], "max_iter": [100, 200]},
        ),
    }


def run_ensemble_experiment(
    trained_models: dict[str, Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
) -> dict[str, Any]:
    """Run Spec A1 step 4 ensemble experiment (Hard vs Soft Voting; optional Bagging)."""
    # TODO (組員 A): 可視需要挑選表現最佳的前 3 個模型做 Hard / Soft Voting，或改做 Bagging OOB 實驗
    top3_names = ["LogisticRegression", "RBF_SVM", "RandomForest"]
    estimators = [(name, trained_models[name]) for name in top3_names]

    voting_results: dict[str, Any] = {}
    for voting_type in ["hard", "soft"]:
        voter = VotingClassifier(estimators=estimators, voting=voting_type, n_jobs=-1)
        with Timer() as t_fit:
            voter.fit(X_tr, y_tr)
        val_pred = voter.predict(X_va)
        metrics = classification_metrics(y_va, val_pred)
        voting_results[f"voting_{voting_type}"] = {
            "estimators": top3_names,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "train_time_sec": t_fit.elapsed,
        }

    # 示範：若想改做 Bagging OOB vs Val 比較，可取消以下註解並調整 base estimator
    # bagger = BaggingClassifier(n_estimators=50, oob_score=True, random_state=SEED, n_jobs=-1)
    # bagger.fit(X_tr, y_tr)
    # voting_results["bagging_oob"] = {
    #     "oob_score": float(bagger.oob_score_),
    #     "val_accuracy": float(classification_metrics(y_va, bagger.predict(X_va))["accuracy"]),
    # }
    _ = BaggingClassifier  # avoid unused import warning when Bagging is commented out
    return voting_results


def main() -> None:
    set_seed(SEED)
    ensure_dirs()

    print("[Part A1] 載入並切分 CIFAR-10 資料...")
    X, y = load_cifar()
    X_train, y_train, X_val, y_val, X_test, y_test = split_cifar(X, y)

    X_tr, X_va, X_te, scaler, pca = preprocess_features(X_train, X_val, X_test)

    # 依規則 3：建立調參用子集（分層抽樣或取前 N 筆已打亂資料）
    rng = np.random.default_rng(SEED)
    subset_idx = rng.choice(len(X_tr), size=min(TUNE_SUBSET_SIZE, len(X_tr)), replace=False)
    X_tune, y_tune = X_tr[subset_idx], y_train[subset_idx]

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    search_spaces = get_model_search_spaces()

    results: dict[str, Any] = {}
    trained_models: dict[str, Any] = {}
    best_model_name = ""
    best_val_acc = -1.0

    for name, (estimator, param_grid) in search_spaces.items():
        print(f"[Part A1] GridSearch 調參中: {name} ...")
        gs = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            verbose=0,
        )
        gs.fit(X_tune, y_tune)
        best_params = gs.best_params_

        # 使用最佳超參數在完整訓練集上重新訓練
        final_clf = estimator.set_params(**best_params)
        with Timer() as t_train:
            final_clf.fit(X_tr, y_train)

        val_pred = final_clf.predict(X_va)
        val_metrics = classification_metrics(y_val, val_pred)

        with Timer() as t_infer:
            test_pred = final_clf.predict(X_te)
        test_metrics = classification_metrics(y_test, test_pred)

        trained_models[name] = final_clf
        results[name] = {
            "best_params": best_params,
            "cv_best_score_on_subset": float(gs.best_score_),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "test_accuracy": test_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "train_time_sec": t_train.elapsed,
            "infer_time_sec": t_infer.elapsed,
        }
        print(
            f"  -> {name}: best_params={best_params}, "
            f"val_acc={val_metrics['accuracy']:.4f}, test_acc={test_metrics['accuracy']:.4f}"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_model_name = name

    print("[Part A1] 執行集成實驗 (Hard vs Soft Voting)...")
    ensemble_res = run_ensemble_experiment(trained_models, X_tr, y_train, X_va, y_val)

    # 儲存最佳傳統模型與前處理器供 predict.py 使用
    best_model = trained_models[best_model_name]
    joblib.dump(
        {
            "scaler": scaler,
            "pca": pca,
            "model": best_model,
            "model_name": best_model_name,
        },
        CIFAR_CLASSICAL_MODEL_PATH,
    )
    print(f"[Part A1] 已儲存最佳傳統模型 ({best_model_name}) 至 {CIFAR_CLASSICAL_MODEL_PATH}")

    # 儲存測試集預測與實驗指標，供 Part A3 (part_a_eval.py) 使用
    best_test_pred = best_model.predict(X_te)
    np.savez(
        PART_A_OUT_DIR / "classical_test_outputs.npz",
        y_test=y_test,
        best_test_pred=best_test_pred,
        X_tr_pca=X_tr,
        y_train=y_train,
    )
    save_json(
        {
            "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
            "use_pca": USE_PCA,
            "pca_components": PCA_COMPONENTS if USE_PCA else None,
            "pca_explained_variance_ratio_sum": (
                float(np.sum(pca.explained_variance_ratio_)) if pca is not None else None
            ),
            "best_classical_model": best_model_name,
            "models": results,
            "ensemble": ensemble_res,
        },
        PART_A_OUT_DIR / "a1_classical_results.json",
    )


if __name__ == "__main__":
    main()
