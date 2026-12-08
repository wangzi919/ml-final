"""[組員 1 / Part A 負責人] Part A3: CIFAR-10 全模型總評估與錯誤分析。

任務內容（對應 Spec Part A3）：
1. 彙整 A1 (5 種傳統模型) 與 A2 (MLP + CNN) 共 7 個模型的 Accuracy、Macro-F1、
   訓練時間與推論時間成一張總表 (outputs/part_a/a3_model_comparison.csv)。
2. 繪製表現最佳模型（通常為 CNN）的 Confusion Matrix，找出最常混淆的類別組合。
3. 僅取「cat (3)」與「dog (5)」樣本進行二元分類，繪製 Precision-Recall 與 ROC 曲線，
   供報告中分析為何貓狗容易混淆。

前置條件：
    須先執行 python -m src.part_a_classical 與 python -m src.part_a_nn。

執行方式：
    python -m src.part_a_eval
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

from src.config import CIFAR_CLASSES, PART_A_OUT_DIR, SEED
from src.data_loader import load_cifar, split_cifar
from src.utils import ensure_dirs, load_json, save_figure, save_json, set_seed

CAT_IDX = 3
DOG_IDX = 5


def main() -> None:
    set_seed(SEED)
    ensure_dirs()

    a1_path = PART_A_OUT_DIR / "a1_classical_results.json"
    a2_path = PART_A_OUT_DIR / "a2_nn_results.json"
    nn_out_path = PART_A_OUT_DIR / "nn_test_outputs.npz"

    if not (a1_path.exists() and a2_path.exists() and nn_out_path.exists()):
        raise FileNotFoundError(
            "找不到 Part A1 / A2 的輸出結果。請先執行：\n"
            "  python -m src.part_a_classical\n"
            "  python -m src.part_a_nn"
        )

    a1 = load_json(a1_path)
    a2 = load_json(a2_path)
    nn_npz = np.load(nn_out_path)
    y_test = nn_npz["y_test"]
    cnn_probs = nn_npz["cnn_probs"]
    cnn_pred = nn_npz["cnn_pred"]

    # 1. 彙整 7 個模型的總比較表
    rows: list[dict] = []
    for name, m in a1["models"].items():
        rows.append(
            {
                "Model": name,
                "Category": "Traditional",
                "Test Accuracy": m["test_accuracy"],
                "Test Macro-F1": m["test_macro_f1"],
                "Train Time (s)": m["train_time_sec"],
                "Infer Time (s)": m["infer_time_sec"],
            }
        )

    mlp_base = a2["mlp"]["MLP_ReLU_Adam"]
    rows.append(
        {
            "Model": "MLP (ReLU+Adam)",
            "Category": "Neural Network",
            "Test Accuracy": mlp_base["test_accuracy"],
            "Test Macro-F1": mlp_base["test_macro_f1"],
            "Train Time (s)": mlp_base["train_time_sec"],
            "Infer Time (s)": mlp_base["infer_time_sec"],
        }
    )
    cnn_res = a2["cnn"]
    rows.append(
        {
            "Model": "CNN",
            "Category": "Neural Network",
            "Test Accuracy": cnn_res["test_accuracy"],
            "Test Macro-F1": cnn_res["test_macro_f1"],
            "Train Time (s)": cnn_res["train_time_sec"],
            "Infer Time (s)": cnn_res["infer_time_sec"],
        }
    )

    df_comp = pd.DataFrame(rows).sort_values(by="Test Accuracy", ascending=False)
    df_comp.to_csv(PART_A_OUT_DIR / "a3_model_comparison.csv", index=False)
    print("\n[Part A3] 所有模型測試集比較表：")
    print(df_comp.to_string(index=False))

    # 2. 繪製最佳模型（CNN）Confusion Matrix
    cm = confusion_matrix(y_test, cnn_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CIFAR_CLASSES,
        yticklabels=CIFAR_CLASSES,
        ax=ax_cm,
    )
    ax_cm.set_title("Confusion Matrix of Best Model (CNN on CIFAR-10 Test Set)")
    ax_cm.set_xlabel("Predicted Class")
    ax_cm.set_ylabel("True Class")
    save_figure(fig_cm, PART_A_OUT_DIR / "a3_confusion_matrix.png")

    # 找出非對角線最常混淆的類別對
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    top_pairs = []
    flat_order = np.argsort(cm_no_diag.ravel())[::-1][:5]
    for flat_idx in flat_order:
        r, c = divmod(int(flat_idx), len(CIFAR_CLASSES))
        top_pairs.append(
            {
                "true_class": CIFAR_CLASSES[r],
                "predicted_class": CIFAR_CLASSES[c],
                "count": int(cm_no_diag[r, c]),
            }
        )

    # 3. Cat (3) vs Dog (5) 二元分類 PR 與 ROC 曲線
    # 同時比較「二元 Logistic Regression 基線」與「CNN 相對機率 P(dog)/(P(cat)+P(dog))」
    X, y = load_cifar()
    X_train, y_train, _, _, X_test, y_test_full = split_cifar(X, y)

    tr_mask = (y_train == CAT_IDX) | (y_train == DOG_IDX)
    te_mask = (y_test_full == CAT_IDX) | (y_test_full == DOG_IDX)

    X_tr_bin = X_train[tr_mask].reshape(int(tr_mask.sum()), -1).astype(np.float32) / 255.0
    y_tr_bin = (y_train[tr_mask] == DOG_IDX).astype(int)  # 1 = dog, 0 = cat

    X_te_bin = X_test[te_mask].reshape(int(te_mask.sum()), -1).astype(np.float32) / 255.0
    y_te_bin = (y_test_full[te_mask] == DOG_IDX).astype(int)

    scaler_bin = StandardScaler()
    X_tr_bin_s = scaler_bin.fit_transform(X_tr_bin)
    X_te_bin_s = scaler_bin.transform(X_te_bin)

    bin_clf = LogisticRegression(max_iter=1000, C=0.1, random_state=SEED)
    bin_clf.fit(X_tr_bin_s, y_tr_bin)
    lr_scores = bin_clf.predict_proba(X_te_bin_s)[:, 1]

    cnn_cat_dog = cnn_probs[te_mask]
    cnn_scores = cnn_cat_dog[:, DOG_IDX] / (
        cnn_cat_dog[:, CAT_IDX] + cnn_cat_dog[:, DOG_IDX] + 1e-12
    )

    fig_cd, axes_cd = plt.subplots(1, 2, figsize=(12, 5))
    for label, scores in [("CNN (Cat vs Dog)", cnn_scores), ("Binary LogisticReg", lr_scores)]:
        prec, rec, _ = precision_recall_curve(y_te_bin, scores)
        ap = average_precision_score(y_te_bin, scores)
        axes_cd[0].plot(rec, prec, label=f"{label} (AP={ap:.3f})")

        fpr, tpr, _ = roc_curve(y_te_bin, scores)
        roc_auc = auc(fpr, tpr)
        axes_cd[1].plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.3f})")

    axes_cd[0].set_title("Cat vs Dog Precision-Recall Curve (Positive=Dog)")
    axes_cd[0].set_xlabel("Recall")
    axes_cd[0].set_ylabel("Precision")
    axes_cd[0].legend()
    axes_cd[0].grid(True, alpha=0.3)

    axes_cd[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    axes_cd[1].set_title("Cat vs Dog ROC Curve (Positive=Dog)")
    axes_cd[1].set_xlabel("False Positive Rate")
    axes_cd[1].set_ylabel("True Positive Rate")
    axes_cd[1].legend()
    axes_cd[1].grid(True, alpha=0.3)
    save_figure(fig_cd, PART_A_OUT_DIR / "a3_cat_vs_dog_pr_roc.png")

    save_json(
        {
            "top_confused_pairs": top_pairs,
            "cat_vs_dog_test_samples": int(te_mask.sum()),
        },
        PART_A_OUT_DIR / "a3_error_analysis.json",
    )
    print("[Part A3] 完成！總表、混淆矩陣與 Cat-vs-Dog PR/ROC 圖表已儲存至 outputs/part_a/。")


if __name__ == "__main__":
    main()
