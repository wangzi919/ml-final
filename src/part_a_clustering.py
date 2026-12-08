"""[組員 1 / Part A 負責人] Part A4: CIFAR-10 無監督分群與視覺化 (PCA + K-Means + t-SNE)。

任務內容（對應 Spec Part A4）：
1. 從訓練資料取 10,000 筆樣本，標準化後以 PCA 降至 50 維（記錄保留的變異比例）。
2. 不使用標籤執行 K-Means (k = 2..15)，繪製 Elbow curve 與 Silhouette curve。
3. 選定最佳 k 並比較分群結果與真實 10 類標籤的對應關係（例如混淆分佈表 / ARI / NMI）。
4. 對降維後的 10,000 筆資料執行 t-SNE 降至 2D，分別依「真實標籤」與「K-Means 群聚結果」上色繪圖
   （注意：t-SNE 僅供視覺化，不可作為 K-Means 輸入）。

執行方式：
    python -m src.part_a_clustering
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import CIFAR_CLASSES, PART_A_OUT_DIR, SEED
from src.data_loader import load_cifar, split_cifar
from src.utils import ensure_dirs, save_figure, save_json, set_seed

NUM_SAMPLES = 10000
PCA_DIM = 50
K_RANGE = range(2, 16)
# TODO (組員 A): 根據 Elbow 與 Silhouette 曲線選定最終 k 值（不一定要等於 10）
CHOSEN_K = 10


def main() -> None:
    set_seed(SEED)
    ensure_dirs()

    print("[Part A4] 載入訓練資料並抽樣 10,000 筆...")
    X, y = load_cifar()
    X_train, y_train, _, _, _, _ = split_cifar(X, y)

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_train), size=min(NUM_SAMPLES, len(X_train)), replace=False)
    X_sub = X_train[idx].reshape(len(idx), -1).astype(np.float32) / 255.0
    y_sub = y_train[idx]

    # 標準化 + PCA 50 維
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)

    pca = PCA(n_components=PCA_DIM, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)
    explained_var = float(np.sum(pca.explained_variance_ratio_))
    print(f"[Part A4] PCA 50 維保留變異比例: {explained_var:.4f}")

    # K-Means k = 2..15
    inertias: list[float] = []
    silhouettes: list[float] = []
    kmeans_models: dict[int, KMeans] = {}

    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = km.fit_predict(X_pca)
        inertias.append(float(km.inertia_))
        sil = float(silhouette_score(X_pca, labels, sample_size=5000, random_state=SEED))
        silhouettes.append(sil)
        kmeans_models[k] = km
        print(f"  k={k:2d} | inertia={km.inertia_:.1f} | silhouette={sil:.4f}")

    # 繪製 Elbow & Silhouette 曲線
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ks = list(K_RANGE)
    axes[0].plot(ks, inertias, marker="o")
    axes[0].set_title("K-Means Elbow Curve (PCA 50D)")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (SSE)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ks, silhouettes, marker="s", color="tab:orange")
    axes[1].set_title("K-Means Silhouette Score (PCA 50D)")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, alpha=0.3)
    save_figure(fig, PART_A_OUT_DIR / "a4_elbow_silhouette.png")

    # 比較選定 k 之群聚與真實類別
    chosen_labels = kmeans_models[CHOSEN_K].labels_
    ari = float(adjusted_rand_score(y_sub, chosen_labels))
    nmi = float(normalized_mutual_info_score(y_sub, chosen_labels))

    ct = pd.crosstab(
        pd.Series(y_sub, name="True Class").map(lambda i: CIFAR_CLASSES[i]),
        pd.Series(chosen_labels, name="Cluster"),
    )
    ct.to_csv(PART_A_OUT_DIR / "a4_cluster_vs_true_crosstab.csv")

    fig_ct, ax_ct = plt.subplots(figsize=(10, 6))
    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", ax=ax_ct)
    ax_ct.set_title(f"K-Means Clusters (k={CHOSEN_K}) vs True CIFAR-10 Classes")
    save_figure(fig_ct, PART_A_OUT_DIR / "a4_cluster_vs_true_heatmap.png")

    # t-SNE 2D 視覺化（僅供視覺化，絕不作為 K-Means 輸入）
    print("[Part A4] 執行 t-SNE 2D 降維（可能需要 1-2 分鐘）...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca", learning_rate="auto")
    X_tsne = tsne.fit_transform(X_pca)

    fig_tsne, axes_t = plt.subplots(1, 2, figsize=(14, 6))
    scatter1 = axes_t[0].scatter(
        X_tsne[:, 0], X_tsne[:, 1], c=y_sub, cmap="tab10", s=4, alpha=0.7
    )
    axes_t[0].set_title("t-SNE of CIFAR-10 (Colored by True Label)")
    axes_t[0].set_xlabel("t-SNE dim 1")
    axes_t[0].set_ylabel("t-SNE dim 2")
    handles1, _ = scatter1.legend_elements()
    axes_t[0].legend(handles1, CIFAR_CLASSES, title="Class", fontsize=7, loc="best")

    scatter2 = axes_t[1].scatter(
        X_tsne[:, 0], X_tsne[:, 1], c=chosen_labels, cmap="tab20", s=4, alpha=0.7
    )
    axes_t[1].set_title(f"t-SNE of CIFAR-10 (Colored by K-Means k={CHOSEN_K})")
    axes_t[1].set_xlabel("t-SNE dim 1")
    axes_t[1].set_ylabel("t-SNE dim 2")
    handles2, _ = scatter2.legend_elements()
    axes_t[1].legend(handles2, [f"C{i}" for i in range(CHOSEN_K)], title="Cluster", fontsize=7, loc="best")
    save_figure(fig_tsne, PART_A_OUT_DIR / "a4_tsne_comparison.png")

    save_json(
        {
            "num_samples": len(idx),
            "pca_dim": PCA_DIM,
            "pca_explained_variance_ratio_sum": explained_var,
            "k_range": ks,
            "inertias": inertias,
            "silhouettes": silhouettes,
            "chosen_k": CHOSEN_K,
            "ari": ari,
            "nmi": nmi,
        },
        PART_A_OUT_DIR / "a4_clustering_results.json",
    )
    print("[Part A4] 完成！結果與圖表已儲存至 outputs/part_a/。")


if __name__ == "__main__":
    main()
