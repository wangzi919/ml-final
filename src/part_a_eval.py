"""Notebook A3: validation comparison, error analysis, and final test evaluation."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    precision_recall_curve, roc_auc_score, roc_curve,
)

from src.config import CIFAR_CLASSES, SEED
from src.part_a_classical import flatten, plot_comparison
from src.part_a_nn import predict_checkpoint
from src.utils import Timer, classification_metrics, save_figure


def plot_confusion(y, pred, classes, path):
    labels = np.arange(len(classes))
    matrix = confusion_matrix(y, pred, labels=labels)
    normalized = confusion_matrix(y, pred, labels=labels, normalize="true")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, values, fmt, title in zip(axes, (matrix, normalized), ("d", ".2f"), ("Counts", "Normalized by true class")):
        sns.heatmap(values, annot=True, fmt=fmt, cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set(xlabel="Predicted class", ylabel="True class", title=title)
    save_figure(fig, path)
    return matrix


def plot_errors(x, y, pred, classes, path, probabilities=None):
    indices = np.flatnonzero(y != pred)
    rng = np.random.default_rng(SEED)
    selected = rng.choice(indices, size=min(len(indices), 12), replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, selected):
        ax.imshow(x[index])
        caption = f"True: {classes[y[index]]}\nPred: {classes[pred[index]]}"
        if probabilities is not None:
            caption += f" ({probabilities[index, pred[index]]:.1%})"
        ax.set_title(caption)
    fig.suptitle("Misclassified validation images" if len(selected) else "No validation misclassifications")
    save_figure(fig, path)


def evaluate_validation(classical, svm_row, mlp, cnn, predictions, x, y, output):
    out = output / "evaluation"
    out.mkdir()
    rows = [
        {**row, "Training Time": row["Training Time (s)"], "Prediction Time": row["Inference Time (s)"]}
        for row in classical if row["Model"] != "RBF-SVM"
    ]
    best_mlp = max(mlp, key=lambda row: row["Validation Accuracy"])
    activation = {"relu": "ReLU", "sigmoid": "Sigmoid"}[best_mlp["Activation"]]
    optimizer = {"adam": "Adam", "sgd": "SGD"}[best_mlp["Optimizer"]]
    mlp_name = f"MLP ({activation} + {optimizer})"
    rows.extend([{**svm_row, "Model": "RBF-SVM (Optimized)"}, {**best_mlp, "Model": mlp_name}, cnn])
    columns = ["Model", "Validation Accuracy", "Validation Macro-F1", "Training Time", "Prediction Time"]
    table = pd.DataFrame(rows)[columns].sort_values("Validation Accuracy", ascending=False, kind="stable")
    table.to_csv(out / "overall_model_comparison.csv", index=False)
    plot_comparison(table, out / "overall_model_comparison.png")
    pred = predictions["CNN"]
    matrix = plot_confusion(y, pred, CIFAR_CLASSES, out / "cnn_confusion_matrix.png")
    best_model = table.iloc[0]["Model"]
    if best_model != "CNN":
        best_key = best_mlp["Model"] if best_model == mlp_name else best_model
        plot_confusion(y, predictions[best_key], CIFAR_CLASSES, out / "best_validation_confusion_matrix.png")
    report = classification_report(y, pred, labels=np.arange(len(CIFAR_CLASSES)),
                                   target_names=CIFAR_CLASSES, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out / "cnn_classification_report.csv")
    pairs = [
        {"Class 1": CIFAR_CLASSES[i], "Class 2": CIFAR_CLASSES[j], "Class 1 -> Class 2": matrix[i, j],
         "Class 2 -> Class 1": matrix[j, i], "Total Errors": matrix[i, j] + matrix[j, i]}
        for i, j in combinations(range(len(CIFAR_CLASSES)), 2)
    ]
    pd.DataFrame(pairs).sort_values("Total Errors", ascending=False).to_csv(out / "confused_class_pairs.csv", index=False)
    plot_errors(x, y, pred, CIFAR_CLASSES, out / "misclassified_images.png")


def evaluate_binary(row, x, y, probabilities, output):
    out = output / "cat_vs_dog"
    dog_scores = probabilities[:, 1]
    ap = average_precision_score(y, dog_scores)
    auc = roc_auc_score(y, dog_scores)
    row = {**row, "ROC-AUC": auc, "Average Precision": ap}
    fields = ["Model", "Best Epoch", "Validation Accuracy", "Validation Macro-F1", "ROC-AUC",
              "Average Precision", "Training Time", "Prediction Time"]
    pd.DataFrame([row])[fields].to_csv(out / "binary_result.csv", index=False)

    precision, recall, _ = precision_recall_curve(y, dog_scores)
    fpr, tpr, _ = roc_curve(y, dog_scores)
    fig, (pr, roc) = plt.subplots(1, 2, figsize=(13, 5))
    pr.plot(recall, precision, label=f"CNN (AP = {ap:.4f})")
    pr.set(title="Precision–recall (dog positive)", xlabel="Recall", ylabel="Precision")
    roc.plot(fpr, tpr, label=f"CNN (AUC = {auc:.4f})")
    roc.plot([0, 1], [0, 1], "k--")
    roc.set(title="ROC (dog positive)", xlabel="False positive rate", ylabel="True positive rate")
    pr.legend()
    roc.legend()
    save_figure(fig, out / "pr_roc_curves.png")
    pred = probabilities.argmax(1)
    plot_confusion(y, pred, ["Cat", "Dog"], out / "binary_confusion_matrix.png")
    plot_errors(x, y, pred, ["Cat", "Dog"], out / "misclassified_images.png", probabilities)


def evaluate_test(svm, checkpoint_path, x, y, device, output):
    """Score the already selected SVM and CNN; do not tune on held-out data."""
    out = output / "final"
    out.mkdir()
    features = flatten(x)
    with Timer() as timer:
        svm_pred = svm.predict(features)
    del features
    cnn_pred, cnn_time = predict_checkpoint(checkpoint_path, x, y, device)
    rows = []
    for name, tag, pred, seconds in (
        ("RBF-SVM (Optimized)", "svm", svm_pred, timer.elapsed), ("CNN", "cnn", cnn_pred, cnn_time),
    ):
        metrics = classification_metrics(y, pred)
        rows.append({"Model": name, "Test Accuracy": metrics["accuracy"], "Test Macro-F1": metrics["macro_f1"],
                     "Inference Time": seconds})
        np.save(out / f"{tag}_test_predictions.npy", pred)
    result = pd.DataFrame(rows)
    result.to_csv(out / "final_test_results.csv", index=False)
    print(result.to_string(index=False))
