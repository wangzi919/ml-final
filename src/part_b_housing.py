"""[組員 2 / Part B 負責人] Part B: California Housing 房價迴歸比較與殘差分析。

任務內容（對應 Spec Part B）：
1. 切分 train / val / held-out test，僅使用 train 統計量做 StandardScaler 標準化。
2. 訓練並比較 6 種模型（皆須回報 held-out test RMSE, MAE 與訓練時間）：
   - Linear Regression
   - Polynomial Regression（測試 degree = 1, 2, 3, ...，繪製 train/val 誤差曲線指出欠擬合/過擬合點）
   - Ridge（調整 alpha，繪製 val 誤差曲線）
   - Lasso（調整 alpha，繪製 val 誤差曲線，並與 Ridge 係數並列比較）
   - Regression Tree（調整 max_depth / min_samples_leaf）
   - Random Forest Regressor（調整 n_estimators / max_depth）
3. 對最佳模型進行殘差分析（predicted vs residual 散佈圖 + 依房價區間或經緯度區塊分組誤差）。
4. 將最佳模型與前處理器存至 models/housing_model.joblib（供 predict.py 載入）。

執行方式：
    python -m src.part_b_housing
"""

from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import HOUSING_MODEL_PATH, PART_B_OUT_DIR, SEED
from src.data_loader import load_housing, split_housing
from src.utils import (
    Timer,
    ensure_dirs,
    regression_metrics,
    save_figure,
    save_json,
    set_seed,
)

# TODO (組員 B): 調整超參數搜尋範圍，力拼 Spec Tier 3 (RMSE <= 0.52)
POLY_DEGREES = [1, 2, 3, 4]
ALPHAS = np.logspace(-4, 3, 15)
TREE_DEPTHS = [4, 6, 8, 10, 12, None]
RF_CONFIGS = [
    {"n_estimators": 100, "max_depth": 15},
    {"n_estimators": 200, "max_depth": None},
    {"n_estimators": 300, "max_depth": 20},
]


def main() -> None:
    set_seed(SEED)
    ensure_dirs()

    print("[Part B] 載入並切分 California Housing 資料...")
    X, y, feature_names = load_housing()
    X_train, y_train, X_val, y_val, X_test, y_test = split_housing(X, y)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_va = scaler.transform(X_val)
    X_te = scaler.transform(X_test)

    results: list[dict[str, Any]] = []
    trained_bundles: dict[str, dict[str, Any]] = {}

    # 1. Linear Regression
    lin = LinearRegression()
    with Timer() as t_lin:
        lin.fit(X_tr, y_train)
    val_m = regression_metrics(y_val, lin.predict(X_va))
    test_m = regression_metrics(y_test, lin.predict(X_te))
    results.append({"Model": "LinearRegression", "Val RMSE": val_m["rmse"], "Test RMSE": test_m["rmse"], "Test MAE": test_m["mae"], "Train Time (s)": t_lin.elapsed})
    trained_bundles["LinearRegression"] = {"preprocessor": scaler, "model": lin}

    # 2. Polynomial Regression (degree = 1, 2, 3, 4)
    poly_train_rmses, poly_val_rmses = [], []
    best_deg, best_poly_val = 1, float("inf")
    best_poly_pipe = None
    best_poly_time = 0.0

    for deg in POLY_DEGREES:
        pipe = Pipeline([
            ("poly", PolynomialFeatures(degree=deg, include_bias=False)),
            ("scaler", StandardScaler()),
            ("reg", LinearRegression()),
        ])
        with Timer() as t_poly:
            pipe.fit(X_train, y_train)
        tr_rmse = regression_metrics(y_train, pipe.predict(X_train))["rmse"]
        va_rmse = regression_metrics(y_val, pipe.predict(X_val))["rmse"]
        poly_train_rmses.append(tr_rmse)
        poly_val_rmses.append(va_rmse)
        print(f"  [Poly deg={deg}] train_rmse={tr_rmse:.4f}, val_rmse={va_rmse:.4f}")
        if va_rmse < best_poly_val:
            best_poly_val = va_rmse
            best_deg = deg
            best_poly_pipe = pipe
            best_poly_time = t_poly.elapsed

    fig_poly, ax_p = plt.subplots(figsize=(7, 4.5))
    ax_p.plot(POLY_DEGREES, poly_train_rmses, marker="o", label="Train RMSE")
    ax_p.plot(POLY_DEGREES, poly_val_rmses, marker="s", label="Validation RMSE")
    ax_p.set_title("Polynomial Regression: Train vs Validation RMSE by Degree")
    ax_p.set_xlabel("Polynomial Degree")
    ax_p.set_ylabel("RMSE (100k USD)")
    ax_p.set_xticks(POLY_DEGREES)
    ax_p.legend()
    ax_p.grid(True, alpha=0.3)
    save_figure(fig_poly, PART_B_OUT_DIR / "b_poly_degree_curve.png")

    assert best_poly_pipe is not None
    poly_test_m = regression_metrics(y_test, best_poly_pipe.predict(X_test))
    results.append({"Model": f"Polynomial(deg={best_deg})", "Val RMSE": best_poly_val, "Test RMSE": poly_test_m["rmse"], "Test MAE": poly_test_m["mae"], "Train Time (s)": best_poly_time})
    # Pipeline 內部已包含 Poly + Scaler，故 preprocessor 設為 None（predict.py 直接對原始 X 做 predict）
    trained_bundles[f"Polynomial(deg={best_deg})"] = {"preprocessor": None, "model": best_poly_pipe}

    # 3 & 4. Ridge & Lasso Alpha Tuning
    ridge_val_rmses, lasso_val_rmses = [], []
    best_ridge_alpha, best_ridge_val, best_ridge_model, best_ridge_time = None, float("inf"), None, 0.0
    best_lasso_alpha, best_lasso_val, best_lasso_model, best_lasso_time = None, float("inf"), None, 0.0

    for alpha in ALPHAS:
        r_mod = Ridge(alpha=float(alpha), random_state=SEED)
        with Timer() as t_r:
            r_mod.fit(X_tr, y_train)
        r_val = regression_metrics(y_val, r_mod.predict(X_va))["rmse"]
        ridge_val_rmses.append(r_val)
        if r_val < best_ridge_val:
            best_ridge_val, best_ridge_alpha, best_ridge_model, best_ridge_time = r_val, float(alpha), r_mod, t_r.elapsed

        l_mod = Lasso(alpha=float(alpha), max_iter=10000, random_state=SEED)
        with Timer() as t_l:
            l_mod.fit(X_tr, y_train)
        l_val = regression_metrics(y_val, l_mod.predict(X_va))["rmse"]
        lasso_val_rmses.append(l_val)
        if l_val < best_lasso_val:
            best_lasso_val, best_lasso_alpha, best_lasso_model, best_lasso_time = l_val, float(alpha), l_mod, t_l.elapsed

    fig_rl, ax_rl = plt.subplots(figsize=(7.5, 4.5))
    ax_rl.semilogx(ALPHAS, ridge_val_rmses, marker="o", label=f"Ridge (best={best_ridge_alpha:.4g})")
    ax_rl.semilogx(ALPHAS, lasso_val_rmses, marker="s", label=f"Lasso (best={best_lasso_alpha:.4g})")
    ax_rl.set_title("Validation RMSE vs Regularization Strength (Alpha)")
    ax_rl.set_xlabel("Alpha (log scale)")
    ax_rl.set_ylabel("Validation RMSE (100k USD)")
    ax_rl.legend()
    ax_rl.grid(True, alpha=0.3)
    save_figure(fig_rl, PART_B_OUT_DIR / "b_ridge_lasso_tuning.png")

    assert best_ridge_model is not None and best_lasso_model is not None
    ridge_test_m = regression_metrics(y_test, best_ridge_model.predict(X_te))
    lasso_test_m = regression_metrics(y_test, best_lasso_model.predict(X_te))
    results.append({"Model": f"Ridge(a={best_ridge_alpha:.3g})", "Val RMSE": best_ridge_val, "Test RMSE": ridge_test_m["rmse"], "Test MAE": ridge_test_m["mae"], "Train Time (s)": best_ridge_time})
    results.append({"Model": f"Lasso(a={best_lasso_alpha:.3g})", "Val RMSE": best_lasso_val, "Test RMSE": lasso_test_m["rmse"], "Test MAE": lasso_test_m["mae"], "Train Time (s)": best_lasso_time})
    trained_bundles[f"Ridge(a={best_ridge_alpha:.3g})"] = {"preprocessor": scaler, "model": best_ridge_model}
    trained_bundles[f"Lasso(a={best_lasso_alpha:.3g})"] = {"preprocessor": scaler, "model": best_lasso_model}

    # 比較 Ridge 與 Lasso 係數
    df_coefs = pd.DataFrame({
        "Feature": feature_names,
        "Ridge Coef": best_ridge_model.coef_,
        "Lasso Coef": best_lasso_model.coef_,
    })
    df_coefs.to_csv(PART_B_OUT_DIR / "b_ridge_lasso_coefs.csv", index=False)

    fig_coef, ax_c = plt.subplots(figsize=(9, 4.5))
    x_idx = np.arange(len(feature_names))
    width = 0.35
    ax_c.bar(x_idx - width / 2, best_ridge_model.coef_, width, label="Ridge")
    ax_c.bar(x_idx + width / 2, best_lasso_model.coef_, width, label="Lasso")
    ax_c.axhline(0, color="black", linewidth=0.8)
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels(feature_names, rotation=30, ha="right")
    ax_c.set_title("Ridge vs Lasso Standardized Feature Coefficients")
    ax_c.set_ylabel("Coefficient Value")
    ax_c.legend()
    ax_c.grid(True, axis="y", alpha=0.3)
    save_figure(fig_coef, PART_B_OUT_DIR / "b_ridge_lasso_coefs.png")

    # 5. Regression Tree
    best_tree, best_tree_val, best_tree_depth, best_tree_time = None, float("inf"), None, 0.0
    for depth in TREE_DEPTHS:
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=5, random_state=SEED)
        with Timer() as t_t:
            tree.fit(X_tr, y_train)
        v_rmse = regression_metrics(y_val, tree.predict(X_va))["rmse"]
        if v_rmse < best_tree_val:
            best_tree_val, best_tree, best_tree_depth, best_tree_time = v_rmse, tree, depth, t_t.elapsed

    assert best_tree is not None
    tree_test_m = regression_metrics(y_test, best_tree.predict(X_te))
    results.append({"Model": f"RegressionTree(d={best_tree_depth})", "Val RMSE": best_tree_val, "Test RMSE": tree_test_m["rmse"], "Test MAE": tree_test_m["mae"], "Train Time (s)": best_tree_time})
    trained_bundles[f"RegressionTree(d={best_tree_depth})"] = {"preprocessor": scaler, "model": best_tree}

    # 6. Random Forest Regressor
    best_rf, best_rf_val, best_rf_cfg, best_rf_time = None, float("inf"), None, 0.0
    for cfg in RF_CONFIGS:
        rf = RandomForestRegressor(**cfg, random_state=SEED, n_jobs=-1)
        with Timer() as t_rf:
            rf.fit(X_tr, y_train)
        v_rmse = regression_metrics(y_val, rf.predict(X_va))["rmse"]
        if v_rmse < best_rf_val:
            best_rf_val, best_rf, best_rf_cfg, best_rf_time = v_rmse, rf, cfg, t_rf.elapsed

    assert best_rf is not None
    rf_test_m = regression_metrics(y_test, best_rf.predict(X_te))
    rf_name = f"RandomForest(n={best_rf_cfg['n_estimators']})"
    results.append({"Model": rf_name, "Val RMSE": best_rf_val, "Test RMSE": rf_test_m["rmse"], "Test MAE": rf_test_m["mae"], "Train Time (s)": best_rf_time})
    trained_bundles[rf_name] = {"preprocessor": scaler, "model": best_rf}

    # 彙整 6 模型比較表（依驗證集 RMSE 挑選最佳模型，嚴守不以 test 選模原則）
    df_res = pd.DataFrame(results).sort_values(by="Val RMSE", ascending=True)
    df_res.to_csv(PART_B_OUT_DIR / "b_model_comparison.csv", index=False)
    print("\n[Part B] 6 個迴歸模型比較表：")
    print(df_res.to_string(index=False))

    best_model_name = str(df_res.iloc[0]["Model"])
    best_bundle = trained_bundles[best_model_name]

    # 儲存最佳模型與前處理器至 models/housing_model.joblib
    joblib.dump(
        {
            "preprocessor": best_bundle["preprocessor"],
            "model": best_bundle["model"],
            "model_name": best_model_name,
        },
        HOUSING_MODEL_PATH,
    )
    print(f"[Part B] 已儲存最佳房價模型 ({best_model_name}) 至 {HOUSING_MODEL_PATH}")

    # 殘差分析（使用最佳模型對測試集之預測）
    X_te_in = X_te if best_bundle["preprocessor"] is not None else X_test
    best_pred = best_bundle["model"].predict(X_te_in)
    residuals = y_test - best_pred

    fig_res, axes_r = plt.subplots(1, 2, figsize=(13, 5))
    axes_r[0].scatter(best_pred, residuals, s=8, alpha=0.4)
    axes_r[0].axhline(0, color="red", linestyle="--")
    axes_r[0].set_title(f"Residual Plot ({best_model_name})")
    axes_r[0].set_xlabel("Predicted House Price (100k USD)")
    axes_r[0].set_ylabel("Residual (True - Predicted)")
    axes_r[0].grid(True, alpha=0.3)

    # 依真實房價區間分組計算 RMSE
    bins = [0, 1, 2, 3, 4, 5.5]
    price_groups = pd.cut(y_test, bins=bins)
    df_err = pd.DataFrame({"price_bin": price_groups, "abs_err": np.abs(residuals)})
    grp_mae = df_err.groupby("price_bin", observed=False)["abs_err"].mean()
    grp_mae.plot(kind="bar", ax=axes_r[1], color="tab:teal")
    axes_r[1].set_title("Mean Absolute Error by True Price Range")
    axes_r[1].set_xlabel("True Price Range (100k USD)")
    axes_r[1].set_ylabel("MAE (100k USD)")
    axes_r[1].tick_params(axis="x", rotation=25)
    axes_r[1].grid(True, axis="y", alpha=0.3)
    save_figure(fig_res, PART_B_OUT_DIR / "b_residual_analysis.png")

    save_json(
        {
            "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
            "best_model_name": best_model_name,
            "best_poly_degree": best_deg,
            "best_ridge_alpha": best_ridge_alpha,
            "best_lasso_alpha": best_lasso_alpha,
            "best_tree_depth": best_tree_depth,
            "best_rf_config": best_rf_cfg,
        },
        PART_B_OUT_DIR / "b_housing_summary.json",
    )


if __name__ == "__main__":
    main()
