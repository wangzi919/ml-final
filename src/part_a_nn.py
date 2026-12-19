"""Notebook A2: MLP ablations, CIFAR-10 CNN and a separate Cat vs Dog CNN."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms

from src.config import SEED
from src.part_a_classical import flatten, validation_scores
from src.utils import Timer, count_parameters, save_figure, set_seed

BATCH_SIZE = 128
MLP_EPOCHS = 30
CNN_EPOCHS = 50
BINARY_EPOCHS = 30
LEARNING_RATE = 1e-3


class CIFARMLP(nn.Module):
    def __init__(self, activation):
        super().__init__()
        act = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid}[activation]
        self.network = nn.Sequential(
            nn.Linear(3072, 512), act(), nn.Linear(512, 256), act(),
            nn.Linear(256, 128), act(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.network(x)


class CIFARCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(),
                nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(conv_block(3, 64), conv_block(64, 128), conv_block(128, 256))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CIFARDataset(Dataset):
    """Keep uint8 images in memory and convert one sample at a time."""

    def __init__(self, images, labels, mean, std, augment=False):
        self.images = images
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(p=0.5)] if augment else []
        self.transform = transforms.Compose([*ops, transforms.Normalize(mean, std)])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = torch.from_numpy(self.images[idx]).permute(2, 0, 1).float().div_(255)
        return self.transform(image), self.labels[idx]


def loader(dataset, device, shuffle=False):
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0,
                      pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(SEED))


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def epoch_metrics(model, batches, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in batches:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            count += len(labels)
    return loss_sum / count, correct / count


@torch.inference_mode()
def predict(model, batches, device, *, probabilities=False):
    model.eval()
    scores = []
    sync_device(device)
    with Timer() as timer:
        for images, _ in batches:
            logits = model(images.to(device))
            values = logits.softmax(1) if probabilities else logits.argmax(1)
            scores.append(values.cpu().numpy())
        sync_device(device)
    return np.concatenate(scores), timer.elapsed


def train(model, training, validation, optimizer, epochs, device, scheduler=None):
    best_accuracy, best_epoch = -1.0, 0
    history = []
    sync_device(device)
    with Timer() as timer:
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = epoch_metrics(model, training, device, optimizer)
            val_loss, val_acc = epoch_metrics(model, validation, device)
            history.append({
                "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                "val_loss": val_loss, "val_accuracy": val_acc,
                "learning_rate": optimizer.param_groups[0]["lr"],
            })
            if val_acc > best_accuracy:
                best_accuracy, best_epoch = val_acc, epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if scheduler is not None:
                scheduler.step()
            print(f"  epoch {epoch}/{epochs}: val accuracy={val_acc:.4f}", flush=True)
        sync_device(device)
    model.load_state_dict(best_state)
    checkpoint = {"state_dict": best_state, "epoch": best_epoch, "val_accuracy": best_accuracy}
    return checkpoint, pd.DataFrame(history), timer.elapsed


def plot_curves(histories, path, title, comparison=False):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9)) if comparison else plt.subplots(1, 2, figsize=(13, 5))
    panels = [("train_loss",), ("val_loss",), ("train_accuracy",), ("val_accuracy",)] if comparison else [
        ("train_loss", "val_loss"), ("train_accuracy", "val_accuracy"),
    ]
    for ax, metrics in zip(axes.flat, panels):
        for name, history in histories.items():
            for metric in metrics:
                label = name if comparison else metric
                ax.plot(history["epoch"], history[metric], marker="." if len(history) == 1 else None, label=label)
        ax.set(xlabel="Epoch", ylabel=metrics[0].split("_")[-1].capitalize())
        ax.legend()
    fig.suptitle(title)
    save_figure(fig, path)


def run_mlp(x, y, xv, yv, output: Path, smoke, device):
    out = output / "mlp"
    out.mkdir()
    scaler = StandardScaler(copy=False)
    training = TensorDataset(torch.from_numpy(scaler.fit_transform(flatten(x))), torch.as_tensor(y, dtype=torch.long))
    validation = loader(TensorDataset(torch.from_numpy(scaler.transform(flatten(xv))), torch.as_tensor(yv, dtype=torch.long)), device)
    epochs = 1 if smoke else MLP_EPOCHS
    rows, histories, predictions = [], {}, {}
    for name, activation, optimizer_name, optimizer_class in (
        ("MLP_ReLU_Adam", "relu", "adam", torch.optim.Adam),
        ("MLP_Sigmoid_Adam", "sigmoid", "adam", torch.optim.Adam),
        ("MLP_ReLU_SGD", "relu", "sgd", torch.optim.SGD),
    ):
        print(f"[A2] {name}", flush=True)
        set_seed(SEED)
        model = CIFARMLP(activation).to(device)
        optimizer = optimizer_class(model.parameters(), lr=LEARNING_RATE)
        checkpoint, history, seconds = train(model, loader(training, device, shuffle=True), validation, optimizer, epochs, device)
        pred, inference = predict(model, validation, device)
        row = {"Model": name, "Activation": activation, "Optimizer": optimizer_name, "Learning Rate": LEARNING_RATE,
               "Epochs": epochs, "Best Epoch": checkpoint["epoch"], **validation_scores(yv, pred),
               "Training Time": seconds, "Prediction Time": inference}
        history.drop(columns="learning_rate").to_csv(out / f"{name}_history.csv", index=False)
        pd.DataFrame([row]).to_csv(out / f"{name}_result.csv", index=False)
        rows.append(row)
        histories[name] = history
        predictions[name] = pred
    pd.DataFrame(rows).sort_values("Validation Accuracy", ascending=False).to_csv(out / "mlp_comparison.csv", index=False)
    for key, other, title in (
        ("activation", "MLP_Sigmoid_Adam", "Activation Function Comparison"),
        ("optimizer", "MLP_ReLU_SGD", "Optimizer Comparison"),
    ):
        plot_curves({name: histories[name] for name in ("MLP_ReLU_Adam", other)},
                    out / f"{key}_comparison.png", title, comparison=True)
    return rows, predictions


def run_cnn(x, y, xv, yv, output: Path, smoke, device, *, binary=False):
    name = "Cat vs Dog CNN" if binary else "CNN"
    out = output / ("cat_vs_dog" if binary else "cnn")
    out.mkdir()
    tag = "binary" if binary else "cnn"
    epochs = 1 if smoke else (BINARY_EPOCHS if binary else CNN_EPOCHS)
    # Same channel statistics as the notebook's tensor mean and sample std.
    mean = [float(x[..., c].mean() / 255) for c in range(3)]
    std = [max(float(x[..., c].std(ddof=1) / 255), 1e-6) for c in range(3)]
    training = loader(CIFARDataset(x, y, mean, std, augment=True), device, shuffle=True)
    validation = loader(CIFARDataset(xv, yv, mean, std), device)
    set_seed(SEED)
    model = CIFARCNN(2 if binary else 10).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    print(f"[A2] {name}", flush=True)
    checkpoint, history, seconds = train(model, training, validation, optimizer, epochs, device, scheduler)
    checkpoint.update(mean=mean, std=std)
    values, inference = predict(model, validation, device, probabilities=binary)
    pred = values.argmax(1) if binary else values
    row = {"Model": name, "Best Epoch": checkpoint["epoch"], **validation_scores(yv, pred),
           "Training Time": seconds, "Prediction Time": inference}
    if not binary:
        row = {"Model": name, "Parameters": count_parameters(model), "Optimizer": "AdamW",
               "Learning Rate": LEARNING_RATE, "Epochs": epochs, **row}
        pd.DataFrame([row]).to_csv(out / "cnn_result.csv", index=False)
    history.to_csv(out / f"{tag}_history.csv", index=False)
    pd.DataFrame([{"Training Time": seconds}]).to_csv(out / f"{tag}_training_time.csv", index=False)
    plot_curves({name: history}, out / f"{tag}_learning_curves.png", name)
    torch.save(checkpoint, out / ("best_binary_cnn.pth" if binary else "best_cnn.pth"))
    return checkpoint, row, values


def predict_checkpoint(path, x, y, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = CIFARCNN().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    batches = loader(CIFARDataset(x, y, checkpoint["mean"], checkpoint["std"]), device)
    return predict(model, batches, device)
