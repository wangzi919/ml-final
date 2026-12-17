"""[組員 2 / Part B 負責人] Part B: California Housing 房價迴歸比較與殘差分析。

任務內容（對應 Spec Part B）：
1. 切分 train / val / held-out test，僅使用 train 統計量做 StandardScaler 標準化。
2. 訓練並比較 6 種模型（皆須回報 held-out test RMSE, MAE 與訓練時間）：
   - Linear Regression
   - Polynomial Regression（測試 degree = 1, 2, 3, 4，繪製 train/val 誤差曲線指出欠擬合/過擬合點）
   - Ridge（調整 alpha，繪製 val 誤差曲線）
   - Lasso（調整 alpha，繪製 val 誤差曲線，並與 Ridge 係數並列比較）
   - Regression Tree（調整 max_depth / min_samples_leaf）
   - Random Forest Regressor（調整 n_estimators / max_depth / max_features / min_samples_leaf）
3. 對最佳模型進行殘差分析（predicted vs residual 散佈圖、依房價區間分組誤差、經緯度空間誤差分布）。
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

POLY_DEGREES = [1, 2, 3, 4]
ALPHAS = np.logspace(-4, 3, 15)
TREE_DEPTHS = [4, 6, 8, 10, 12, 14, None]
TREE_MIN_LEAVES = [5, 10, 20]
RF_CONFIGS = [
    {"n_estimators": 100, "max_depth": 15, "max_features": 1.0, "min_samples_leaf": 2},
    {"n_estimators": 200, "max_depth": 18, "max_features": 0.75, "min_samples_leaf": 2},
    {"n_estimators": 200, "max_depth": 20, "max_features": 0.75, "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": 18, "max_features": 0.75, "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": 20, "max_features": 0.75, "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": 20, "max_features": 0.6, "min_samples_leaf": 2},
]


def _record_result(
    model_name: str,
    model: Any,
    preprocessor: Any,
    X_val_in: np.ndarray,
    y_val: np.ndarray,
    X_test_in: np.ndarray,
    y_test: np.ndarray,
    train_time: float,
    val_rmse_override: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute validation/test metrics and package model bundle."""
    val_m = regression_metrics(y_val, model.predict(X_val_in))
    test_m = regression_metrics(y_test, model.predict(X_test_in))
    row = {
        "Model": model_name,
        "Val RMSE": val_rmse_override if val_rmse_override is not None else val_m["rmse"],
        "Test RMSE": test_m["rmse"],
        "Test MAE": test_m["mae"],
        "Train Time (s)": train_time,
    }
    bundle = {"preprocessor": preprocessor, "model": model}
    return row, bundle


def _plot_polynomial_curve(
    degrees: list[int], train_rmses: list[float], val_rmses: list[float]
) -> None:
    """Plot and save Polynomial Regression train vs validation RMSE curve."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(degrees, train_rmses, marker="o", linewidth=2, label="Train RMSE")
    ax.plot(degrees, val_rmses, marker="s", linewidth=2, label="Validation RMSE")
    best_idx = int(np.argmin(val_rmses))
    ax.axvline(
        degrees[best_idx],
        color="gray",
        linestyle="--",
        alpha=0.7,
        label=f"Best degree = {degrees[best_idx]}",
    )
    ax.set_title("Polynomial Regression: Train vs Validation RMSE by Degree")
    ax.set_xlabel("Polynomial Degree")
    ax.set_ylabel("RMSE (100k USD)")
    ax.set_xticks(degrees)
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, PART_B_OUT_DIR / "b_poly_degree_curve.png")


def _plot_ridge_lasso(
    alphas: np.ndarray,
    ridge_rmses: list[float],
    lasso_rmses: list[float],
    best_ridge_alpha: float,
    best_lasso_alpha: float,
    feature_names: list[str],
    ridge_coef: np.ndarray,
    lasso_coef: np.ndarray,
) -> None:
    """Save Ridge/Lasso alpha tuning curve and side-by-side coefficient comparison."""
    fig_rl, ax_rl = plt.subplots(figsize=(7.5, 4.5))
    ax_rl.semilogx(alphas, ridge_rmses, marker="o", label=f"Ridge (best={best_ridge_alpha:.4g})")
    ax_rl.semilogx(alphas, lasso_rmses, marker="s", label=f"Lasso (best={best_lasso_alpha:.4g})")
    ax_rl.set_title("Validation RMSE vs Regularization Strength (Alpha)")
    ax_rl.set_xlabel("Alpha (log scale)")
    ax_rl.set_ylabel("Validation RMSE (100k USD)")
    ax_rl.legend()
    ax_rl.grid(True, alpha=0.3)
    save_figure(fig_rl, PART_B_OUT_DIR / "b_ridge_lasso_tuning.png")

    fig_coef, ax_c = plt.subplots(figsize=(9, 4.5))
    x_idx = np.arange(len(feature_names))
    width = 0.35
    ax_c.bar(x_idx - width / 2, ridge_coef, width, label=f"Ridge (alpha={best_ridge_alpha:.4g})")
    ax_c.bar(x_idx + width / 2, lasso_coef, width, label=f"Lasso (alpha={best_lasso_alpha:.4g})")
    ax_c.axhline(0, color="black", linewidth=0.8)
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels(feature_names, rotation=30, ha="right")
    ax_c.set_title("Ridge vs Lasso Standardized Feature Coefficients")
    ax_c.set_ylabel("Coefficient Value")
    ax_c.legend()
    ax_c.grid(True, axis="y", alpha=0.3)
    save_figure(fig_coef, PART_B_OUT_DIR / "b_ridge_lasso_coefs.png")


def _analyze_residuals(
    best_model_name: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    best_pred: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    """Generate residual plots by price range and geographic coordinates."""
    residuals = y_test - best_pred
    abs_err = np.abs(residuals)

    # 1. Predicted vs Residual + Error by True Price Range
    fig_res, axes_r = plt.subplots(1, 2, figsize=(13, 5))
    axes_r[0].scatter(best_pred, residuals, s=8, alpha=0.35, color="#1f77b4")
    axes_r[0].axhline(0, color="red", linestyle="--", linewidth=1.2)
    axes_r[0].set_title(f"Residual Plot ({best_model_name})")
    axes_r[0].set_xlabel("Predicted House Price (100k USD)")
    axes_r[0].set_ylabel("Residual (True - Predicted)")
    axes_r[0].grid(True, alpha=0.3)

    bins = [0, 1, 2, 3, 4, 5.5]
    price_groups = pd.cut(y_test, bins=bins)
    df_err = pd.DataFrame(
        {"price_bin": price_groups, "sq_err": residuals**2, "abs_err": abs_err}
    )
    grp_stats = df_err.groupby("price_bin", observed=False).agg(
        count=("abs_err", "size"),
        rmse=("sq_err", lambda s: float(np.sqrt(np.mean(s)))),
        mae=("abs_err", "mean"),
    )
    bin_labels = [str(idx) for idx in grp_stats.index]
    x_pos = np.arange(len(bin_labels))
    axes_r[1].bar(x_pos, grp_stats["rmse"].to_numpy(), color="#008080", alpha=0.85, label="RMSE")
    axes_r[1].plot(
        x_pos, grp_stats["mae"].to_numpy(), color="#d62728", marker="o", linewidth=2, label="MAE"
    )
    axes_r[1].set_xticks(x_pos)
    axes_r[1].set_xticklabels(bin_labels, rotation=20)
    axes_r[1].set_title("Test RMSE & MAE by True Price Range")
    axes_r[1].set_xlabel("True Price Range (100k USD)")
    axes_r[1].set_ylabel("Error (100k USD)")
    axes_r[1].legend()
    axes_r[1].grid(True, axis="y", alpha=0.3)
    save_figure(fig_res, PART_B_OUT_DIR / "b_residual_analysis.png")

    # 2. Spatial error distribution (Longitude vs Latitude)
    lon_idx = feature_names.index("longitude") if "longitude" in feature_names else 0
    lat_idx = feature_names.index("latitude") if "latitude" in feature_names else 1
    lon = X_test[:, lon_idx]
    lat = X_test[:, lat_idx]

    fig_geo, axes_g = plt.subplots(1, 2, figsize=(13, 5))
    sc1 = axes_g[0].scatter(
        lon, lat, c=np.clip(abs_err, 0, 2.0), cmap="YlOrRd", s=10, alpha=0.6
    )
    fig_geo.colorbar(sc1, ax=axes_g[0], label="Absolute Error |y - y_hat| (clipped at 2.0)")
    axes_g[0].set_title(f"Spatial Distribution of Absolute Error ({best_model_name})")
    axes_g[0].set_xlabel("Longitude")
    axes_g[0].set_ylabel("Latitude")
    axes_g[0].grid(True, alpha=0.25)

    sc2 = axes_g[1].scatter(lon, lat, c=y_test, cmap="viridis", s=10, alpha=0.6)
    fig_geo.colorbar(sc2, ax=axes_g[1], label="True Median House Price (100k USD)")
    axes_g[1].set_title("Spatial Distribution of True House Price (Test Set)")
    axes_g[1].set_xlabel("Longitude")
    axes_g[1].set_ylabel("Latitude")
    axes_g[1].grid(True, alpha=0.25)
    save_figure(fig_geo, PART_B_OUT_DIR / "b_residual_spatial.png")

    grp_out = grp_stats.reset_index()
    grp_out["price_bin"] = grp_out["price_bin"].astype(str)
    grp_out.to_csv(PART_B_OUT_DIR / "b_residual_by_price.csv", index=False)

    # Top-10 worst errors for detailed inspection
    worst_idx = np.argsort(abs_err)[::-1][:10]
    df_worst = pd.DataFrame(X_test[worst_idx], columns=feature_names)
    df_worst["y_true"] = y_test[worst_idx]
    df_worst["y_pred"] = best_pred[worst_idx]
    df_worst["residual"] = residuals[worst_idx]
    df_worst["abs_err"] = abs_err[worst_idx]
    df_worst.to_csv(PART_B_OUT_DIR / "b_worst_residuals_top10.csv", index=False)

    return {
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals)),
        "capped_price_count_test": int(np.sum(y_test >= 5.0)),
        "capped_price_rmse": float(np.sqrt(np.mean(residuals[y_test >= 5.0] ** 2)))
        if np.any(y_test >= 5.0)
        else None,
    }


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
    row, bundle = _record_result(
        "LinearRegression", lin, scaler, X_va, y_val, X_te, y_test, t_lin.elapsed
    )
    results.append(row)
    trained_bundles["LinearRegression"] = bundle

    # 2. Polynomial Regression (degree = 1, 2, 3, 4)
    poly_rows: list[dict[str, Any]] = []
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
        tr_m = regression_metrics(y_train, pipe.predict(X_train))
        va_m = regression_metrics(y_val, pipe.predict(X_val))
        te_m = regression_metrics(y_test, pipe.predict(X_test))
        poly_train_rmses.append(tr_m["rmse"])
        poly_val_rmses.append(va_m["rmse"])
        poly_rows.append({
            "Degree": deg,
            "Train RMSE": tr_m["rmse"],
            "Val RMSE": va_m["rmse"],
            "Test RMSE": te_m["rmse"],
            "Test MAE": te_m["mae"],
            "Train Time (s)": t_poly.elapsed,
        })
        print(f"  [Poly deg={deg}] train_rmse={tr_m['rmse']:.4f}, val_rmse={va_m['rmse']:.4f}")
        if va_m["rmse"] < best_poly_val:
            best_poly_val = va_m["rmse"]
            best_deg = deg
            best_poly_pipe = pipe
            best_poly_time = t_poly.elapsed

    pd.DataFrame(poly_rows).to_csv(PART_B_OUT_DIR / "b_poly_results.csv", index=False)
    _plot_polynomial_curve(POLY_DEGREES, poly_train_rmses, poly_val_rmses)

    assert best_poly_pipe is not None
    # Pipeline 內部已包含 Poly + Scaler，故 preprocessor 設為 None
    row, bundle = _record_result(
        f"Polynomial(deg={best_deg})",
        best_poly_pipe,
        None,
        X_val,
        y_val,
        X_test,
        y_test,
        best_poly_time,
        val_rmse_override=best_poly_val,
    )
    results.append(row)
    trained_bundles[row["Model"]] = bundle

    # 3 & 4. Ridge & Lasso Alpha Tuning
    ridge_val_rmses, lasso_val_rmses = [], []
    best_ridge_alpha, best_ridge_val, best_ridge_model, best_ridge_time = 1.0, float("inf"), None, 0.0
    best_lasso_alpha, best_lasso_val, best_lasso_model, best_lasso_time = 1.0, float("inf"), None, 0.0
    rl_rows: list[dict[str, Any]] = []

    for alpha in ALPHAS:
        alpha_f = float(alpha)
        r_mod = Ridge(alpha=alpha_f, random_state=SEED)
        with Timer() as t_r:
            r_mod.fit(X_tr, y_train)
        r_val = regression_metrics(y_val, r_mod.predict(X_va))["rmse"]
        ridge_val_rmses.append(r_val)
        if r_val < best_ridge_val:
            best_ridge_val, best_ridge_alpha, best_ridge_model, best_ridge_time = (
                r_val, alpha_f, r_mod, t_r.elapsed
            )

        l_mod = Lasso(alpha=alpha_f, max_iter=10000, random_state=SEED)
        with Timer() as t_l:
            l_mod.fit(X_tr, y_train)
        l_val = regression_metrics(y_val, l_mod.predict(X_va))["rmse"]
        lasso_val_rmses.append(l_val)
        if l_val < best_lasso_val:
            best_lasso_val, best_lasso_alpha, best_lasso_model, best_lasso_time = (
                l_val, alpha_f, l_mod, t_l.elapsed
            )
        rl_rows.append({"alpha": alpha_f, "ridge_val_rmse": r_val, "lasso_val_rmse": l_val})

    pd.DataFrame(rl_rows).to_csv(PART_B_OUT_DIR / "b_ridge_lasso_tuning.csv", index=False)

    assert best_ridge_model is not None and best_lasso_model is not None
    for name, mod, v_rmse, t_el in [
        (f"Ridge(a={best_ridge_alpha:.3g})", best_ridge_model, best_ridge_val, best_ridge_time),
        (f"Lasso(a={best_lasso_alpha:.3g})", best_lasso_model, best_lasso_val, best_lasso_time),
    ]:
        row, bundle = _record_result(
            name, mod, scaler, X_va, y_val, X_te, y_test, t_el, val_rmse_override=v_rmse
        )
        results.append(row)
        trained_bundles[name] = bundle

    df_coefs = pd.DataFrame({
        "Feature": feature_names,
        "Ridge Coef": best_ridge_model.coef_,
        "Lasso Coef": best_lasso_model.coef_,
    })
    df_coefs.to_csv(PART_B_OUT_DIR / "b_ridge_lasso_coefs.csv", index=False)
    _plot_ridge_lasso(
        ALPHAS,
        ridge_val_rmses,
        lasso_val_rmses,
        best_ridge_alpha,
        best_lasso_alpha,
        feature_names,
        best_ridge_model.coef_,
        best_lasso_model.coef_,
    )

    # 5. Regression Tree
    tree_rows: list[dict[str, Any]] = []
    best_tree, best_tree_val, best_tree_cfg, best_tree_time = None, float("inf"), None, 0.0
    for depth in TREE_DEPTHS:
        for min_leaf in TREE_MIN_LEAVES:
            tree = DecisionTreeRegressor(
                max_depth=depth, min_samples_leaf=min_leaf, random_state=SEED
            )
            with Timer() as t_t:
                tree.fit(X_tr, y_train)
            v_rmse = regression_metrics(y_val, tree.predict(X_va))["rmse"]
            tree_rows.append({
                "max_depth": str(depth),
                "min_samples_leaf": min_leaf,
                "val_rmse": v_rmse,
                "train_time_s": t_t.elapsed,
            })
            if v_rmse < best_tree_val:
                best_tree_val = v_rmse
                best_tree = tree
                best_tree_cfg = {"max_depth": depth, "min_samples_leaf": min_leaf}
                best_tree_time = t_t.elapsed

    pd.DataFrame(tree_rows).to_csv(PART_B_OUT_DIR / "b_tree_tuning.csv", index=False)
    assert best_tree is not None and best_tree_cfg is not None
    tree_name = f"RegressionTree(d={best_tree_cfg['max_depth']},leaf={best_tree_cfg['min_samples_leaf']})"
    row, bundle = _record_result(
        tree_name, best_tree, scaler, X_va, y_val, X_te, y_test, best_tree_time,
        val_rmse_override=best_tree_val,
    )
    results.append(row)
    trained_bundles[tree_name] = bundle

    # 6. Random Forest Regressor
    rf_rows: list[dict[str, Any]] = []
    best_rf, best_rf_val, best_rf_cfg, best_rf_time = None, float("inf"), None, 0.0
    for cfg in RF_CONFIGS:
        rf = RandomForestRegressor(**cfg, random_state=SEED, n_jobs=-1)
        with Timer() as t_rf:
            rf.fit(X_tr, y_train)
        v_rmse = regression_metrics(y_val, rf.predict(X_va))["rmse"]
        rf_rows.append({**cfg, "val_rmse": v_rmse, "train_time_s": t_rf.elapsed})
        print(f"  [RF {cfg}] val_rmse={v_rmse:.4f} ({t_rf.elapsed:.2f}s)")
        if v_rmse < best_rf_val:
            best_rf_val, best_rf, best_rf_cfg, best_rf_time = v_rmse, rf, cfg, t_rf.elapsed

    pd.DataFrame(rf_rows).to_csv(PART_B_OUT_DIR / "b_rf_tuning.csv", index=False)
    assert best_rf is not None and best_rf_cfg is not None
    rf_name = (
        f"RandomForest(n={best_rf_cfg['n_estimators']},"
        f"mf={best_rf_cfg['max_features']})"
    )
    row, bundle = _record_result(
        rf_name, best_rf, scaler, X_va, y_val, X_te, y_test, best_rf_time,
        val_rmse_override=best_rf_val,
    )
    results.append(row)
    trained_bundles[rf_name] = bundle

    # 彙整 6 模型比較表（依驗證集 RMSE 挑選最佳模型，嚴守不以 test 選模原則）
    df_res = pd.DataFrame(results).sort_values(by="Val RMSE", ascending=True)
    df_res.to_csv(PART_B_OUT_DIR / "b_model_comparison.csv", index=False)
    print("\n[Part B] 6 個迴歸模型比較表：")
    print(df_res.to_string(index=False))

    best_model_name = str(df_res.iloc[0]["Model"])
    best_bundle = trained_bundles[best_model_name]

    joblib.dump(
        {
            "preprocessor": best_bundle["preprocessor"],
            "model": best_bundle["model"],
            "model_name": best_model_name,
        },
        HOUSING_MODEL_PATH,
        compress=3,
    )
    print(f"[Part B] 已儲存最佳房價模型 ({best_model_name}) 至 {HOUSING_MODEL_PATH}")

    # 殘差分析（使用最佳模型對測試集之預測）
    X_te_in = X_te if best_bundle["preprocessor"] is not None else X_test
    best_pred = best_bundle["model"].predict(X_te_in)
    res_summary = _analyze_residuals(best_model_name, X_test, y_test, best_pred, feature_names)

    save_json(
        {
            "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
            "feature_names": feature_names,
            "best_model_name": best_model_name,
            "best_poly_degree": best_deg,
            "best_ridge_alpha": best_ridge_alpha,
            "best_lasso_alpha": best_lasso_alpha,
            "best_tree_config": best_tree_cfg,
            "best_rf_config": best_rf_cfg,
            "residual_summary": res_summary,
        },
        PART_B_OUT_DIR / "b_housing_summary.json",
    )


if __name__ == "__main__":
    main()
