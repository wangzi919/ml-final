"""[組員 4 / 最終整合與報告負責人] 自動彙整各組員輸出結果，產出報告所需的關鍵數據摘要。

功能（對應 Spec 報告第 1 節、第 5 節 Conclusion 與 Appendix）：
1. 彙整環境套件版本與 SEED、各資料集樣本切分數量。
2. 計算 Part A（傳統模型最佳 vs CNN）與 Part C（Linear Regression vs 最佳 RNN/LSTM/GRU）
   的具體進步幅度，供報告 Section 5 Conclusion 引用。
3. 讀取 models/ 內的 4 個最終模型與超參數摘要，寫入 outputs/report_summary.md 供 Appendix 使用。

前置條件：
    組員 A、B、C 皆已完成各自實驗並將結果放入 outputs/ 與 models/。

執行方式：
    python scripts/collect_report_summary.py
"""

import importlib.metadata
import platform
from pathlib import Path

import joblib
import pandas as pd
import torch

from src.config import (
    CIFAR_CLASSICAL_MODEL_PATH,
    CIFAR_CNN_MODEL_PATH,
    CLIMATE_BUNDLE_PATH,
    CLIMATE_RNN_MODEL_PATH,
    HOUSING_MODEL_PATH,
    OUTPUTS_DIR,
    PART_A_OUT_DIR,
    PART_B_OUT_DIR,
    PART_C_OUT_DIR,
    SEED,
)
from src.utils import load_json

PACKAGES = ["numpy", "pandas", "scikit-learn", "scipy", "torch", "matplotlib", "seaborn", "joblib"]


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def main() -> None:
    lines: list[str] = ["# 報告數據與模型摘要 (由 collect_report_summary.py 自動產生)\n"]

    # Section 1: 環境與資料切分
    lines.append("## 1. Data & Methods（環境與切分設定）\n")
    lines.append(f"- Python: `{platform.python_version()}`")
    lines.append(f"- Global Random Seed: `{SEED}`")
    pkg_str = ", ".join(f"{p}=={_pkg_version(p)}" for p in PACKAGES)
    lines.append(f"- Packages: {pkg_str}\n")

    a1_json = PART_A_OUT_DIR / "a1_classical_results.json"
    a2_json = PART_A_OUT_DIR / "a2_nn_results.json"
    a3_csv = PART_A_OUT_DIR / "a3_model_comparison.csv"
    b_json = PART_B_OUT_DIR / "b_housing_summary.json"
    b_csv = PART_B_OUT_DIR / "b_model_comparison.csv"
    c_json = PART_C_OUT_DIR / "c_climate_summary.json"
    c_csv = PART_C_OUT_DIR / "c_model_comparison.csv"

    if a1_json.exists():
        a1 = load_json(a1_json)
        lines.append(f"- Part A (CIFAR-10) 切分: {a1.get('split_sizes')}")
    if b_json.exists():
        b = load_json(b_json)
        lines.append(f"- Part B (Housing) 切分: {b.get('split_sizes')}")
    if c_json.exists():
        c = load_json(c_json)
        lines.append(f"- Part C (Climate) 時間序切分: {c.get('split_info')}")
    lines.append("")

    # Section 5: Conclusion（深度學習 vs 傳統方法差距）
    lines.append("## 2. Conclusion 關鍵數字（傳統方法 vs 深度學習差距）\n")
    if a1_json.exists() and a2_json.exists():
        a1 = load_json(a1_json)
        a2 = load_json(a2_json)
        best_cls_name = a1["best_classical_model"]
        best_cls_acc = a1["models"][best_cls_name]["test_accuracy"]
        cnn_acc = a2["cnn"]["test_accuracy"]
        diff_pct = (cnn_acc - best_cls_acc) * 100.0
        lines.append(
            f"- **Part A (CIFAR-10)**: 最佳傳統模型 `{best_cls_name}` Test Accuracy = `{best_cls_acc:.4f}`；"
            f"`CNN` Test Accuracy = `{cnn_acc:.4f}`；深度學習高出 `{diff_pct:+.2f}` 個百分點。"
        )
    else:
        lines.append("- **Part A**: 尚未找到 `a1_classical_results.json` 或 `a2_nn_results.json`。")

    if c_csv.exists():
        df_c = pd.read_csv(c_csv)
        lin_row = df_c[df_c["Model"] == "LinearRegression"].iloc[0]
        rnn_rows = df_c[df_c["Model"] != "LinearRegression"].sort_values("Test RMSE")
        best_rnn = rnn_rows.iloc[0]
        rmse_diff = float(lin_row["Test RMSE"] - best_rnn["Test RMSE"])
        rel_imp = (rmse_diff / float(lin_row["Test RMSE"])) * 100.0
        lines.append(
            f"- **Part C (Jena Climate)**: `LinearRegression` Test RMSE = `{lin_row['Test RMSE']:.4f}°C`；"
            f"最佳序列模型 `{best_rnn['Model']}` Test RMSE = `{best_rnn['Test RMSE']:.4f}°C`；"
            f"誤差變化 `{-rmse_diff:+.4f}°C`（相對改善 `{rel_imp:+.2f}%`）。"
        )
    else:
        lines.append("- **Part C**: 尚未找到 `c_model_comparison.csv`。")
    lines.append("")

    # Appendix: 四個最終模型與超參數
    lines.append("## 3. Appendix：四個最終模型摘要\n")
    if CIFAR_CLASSICAL_MODEL_PATH.exists():
        b_cls = joblib.load(CIFAR_CLASSICAL_MODEL_PATH)
        lines.append(f"- **CIFAR-10 Classical**: `{b_cls.get('model_name')}` -> params={b_cls['model'].get_params()}")
    if CIFAR_CNN_MODEL_PATH.exists():
        ckpt = torch.load(CIFAR_CNN_MODEL_PATH, map_location="cpu", weights_only=False)
        lines.append(f"- **CIFAR-10 CNN**: `CIFARCNN` -> kwargs={ckpt.get('model_kwargs')}")
    if HOUSING_MODEL_PATH.exists():
        b_h = joblib.load(HOUSING_MODEL_PATH)
        lines.append(f"- **Housing Best Model**: `{b_h.get('model_name')}` -> params={b_h['model'].get_params()}")
    if CLIMATE_BUNDLE_PATH.exists():
        b_cl = joblib.load(CLIMATE_BUNDLE_PATH)
        extra = ""
        if b_cl.get("model_type") == "pytorch" and CLIMATE_RNN_MODEL_PATH.exists():
            ckpt_c = torch.load(CLIMATE_RNN_MODEL_PATH, map_location="cpu", weights_only=False)
            extra = f" -> kwargs={ckpt_c.get('model_kwargs')}"
        lines.append(f"- **Climate Best Model**: `{b_cl.get('model_name')}` ({b_cl.get('model_type')}){extra}")

    # 附上各表預覽
    for title, path in [("Part A3 總表", a3_csv), ("Part B 總表", b_csv), ("Part C 總表", c_csv)]:
        if path.exists():
            lines.append(f"\n### {title}\n")
            lines.append("```text")
            lines.append(pd.read_csv(path).to_string(index=False))
            lines.append("```")

    out_path = Path(OUTPUTS_DIR) / "report_summary.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[collect_report_summary] 已產生報告摘要：{out_path}")


if __name__ == "__main__":
    main()
