"""Notebook A4: unsupervised fitting in PCA space; t-SNE only for display."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import CIFAR_CLASSES, SEED
from src.part_a_classical import flatten
from src.utils import Timer, save_figure

NUM_SAMPLES = 10000
PCA_DIM = 50
K_RANGE = range(2, 16)
# The notebook chose k=4 after inspecting its elbow and silhouette curves.
# This predeclared reproduction setting does not inspect any true labels.
CHOSEN_K = 4


def run_experiment(x, y, output: Path, smoke: bool):
    out = output / "clustering"
    out.mkdir()
    print("[A4] K-Means and t-SNE", flush=True)
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(x), size=min(len(x), 200 if smoke else NUM_SAMPLES), replace=False)
    pixels = flatten(x[sample])
    dim = 10 if smoke else PCA_DIM
    pca = PCA(n_components=dim, random_state=SEED)
    features = pca.fit_transform(StandardScaler(copy=False).fit_transform(pixels))
    variance = float(pca.explained_variance_ratio_.sum())
    info = {"Samples": len(sample), "Original Dimensions": pixels.shape[1],
            "PCA Components": dim, "Explained Variance": variance}
    del pixels
    pd.DataFrame([info]).to_csv(out / "pca_result.csv", index=False)

    rows, assignments = [], {}
    for k in (range(2, 5) if smoke else K_RANGE):
        with Timer() as timer:
            model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
            labels = model.fit_predict(features)
        rows.append({"k": k, "Inertia": model.inertia_, "Silhouette Score": silhouette_score(features, labels),
                     "Training Time": timer.elapsed})
        assignments[k] = labels
    results = pd.DataFrame(rows)
    results.to_csv(out / "kmeans_results.csv", index=False)
    suggested = results.loc[results["Silhouette Score"].idxmax(), "k"]
    fig, (elbow, silhouette) = plt.subplots(1, 2, figsize=(13, 5))
    elbow.plot(results["k"], results["Inertia"], marker="o")
    elbow.set(xlabel="k", ylabel="Inertia", title="Elbow")
    silhouette.plot(results["k"], results["Silhouette Score"], marker="o")
    silhouette.axvline(suggested, linestyle="--", label=f"Highest silhouette: k={suggested}")
    silhouette.set(xlabel="k", ylabel="Silhouette score", title="Silhouette")
    silhouette.legend()
    save_figure(fig, out / "elbow_silhouette.png")

    labels = assignments[CHOSEN_K]
    truth = y[sample]  # First use of class labels: post-fit evaluation and plotting.
    ari = adjusted_rand_score(truth, labels)
    nmi = normalized_mutual_info_score(truth, labels)
    table = pd.crosstab([CIFAR_CLASSES[i] for i in truth], labels, rownames=["True Label"], colnames=["Cluster"])
    table = table.reindex(index=CIFAR_CLASSES, columns=range(CHOSEN_K), fill_value=0)
    table.to_csv(out / "cluster_label_comparison.csv")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"K-Means clusters (k={CHOSEN_K}) vs true labels")
    save_figure(fig, out / "cluster_label_heatmap.png")

    with Timer() as timer:
        xy = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=SEED).fit_transform(features)
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    for ax, values, names, title in (
        (axes[0], truth, CIFAR_CLASSES, "True classes"),
        (axes[1], labels, [f"Cluster {k}" for k in range(CHOSEN_K)], "K-Means clusters"),
    ):
        for i, name in enumerate(names):
            mask = values == i
            ax.scatter(xy[mask, 0], xy[mask, 1], s=5, alpha=0.65, label=name)
        ax.set(title=title, xlabel="t-SNE 1", ylabel="t-SNE 2")
        ax.legend(markerscale=2, fontsize=7)
    save_figure(fig, out / "tsne_comparison.png")
    summary = {"Samples": len(sample), "PCA Components": dim, "Explained Variance": variance, "Best k": CHOSEN_K,
               "Silhouette Score": results.set_index("k").loc[CHOSEN_K, "Silhouette Score"],
               "ARI": ari, "NMI": nmi, "t-SNE Time": timer.elapsed}
    pd.DataFrame([summary]).to_csv(out / "clustering_summary.csv", index=False)
