"""Run all Part A experiments from the TA's labeled training archive."""

import argparse
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from shutil import copyfile

from src.config import (
    CIFAR_TRAIN_FILE, DATA_DIR, MODELS_DIR, PART_A_OUT_DIR, PART_A_REPRODUCED_OUT_DIR,
    PART_B_OUT_DIR, PART_C_OUT_DIR, ROOT_DIR, SEED,
)


def output_path(requested, smoke):
    base = (requested if requested.is_absolute() else ROOT_DIR / requested).resolve()
    protected = (DATA_DIR, MODELS_DIR, ROOT_DIR / "src", ROOT_DIR / "scripts",
                 PART_A_OUT_DIR, PART_B_OUT_DIR, PART_C_OUT_DIR)
    for path in protected:
        if base.is_relative_to(path.resolve()) or path.resolve().is_relative_to(base):
            raise ValueError(f"輸出目錄不可與受保護目錄重疊：{path}")
    if smoke:
        base = base.with_name(f"{base.name}_smoke")
    out = base.resolve()
    for path in protected:
        if out.is_relative_to(path.resolve()) or path.resolve().is_relative_to(out):
            raise ValueError(f"輸出目錄不可與受保護目錄重疊：{path}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"輸出目錄須為新目錄或空目錄：{out}。請用 --output-dir 指定新位置。")
    return out


def explore(x, y, output):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from src.config import CIFAR_CLASSES
    from src.utils import save_figure

    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for label, ax in enumerate(axes.flat):
        ax.imshow(x[rng.choice(np.flatnonzero(y == label))])
        ax.set_title(CIFAR_CLASSES[label])
        ax.axis("off")
    save_figure(fig, output / "sample_images.png")
    counts = np.bincount(y, minlength=len(CIFAR_CLASSES))
    table = pd.DataFrame({"Class": CIFAR_CLASSES, "Count": counts, "Percentage": counts / len(y) * 100})
    table.to_csv(output / "class_distribution.csv", index=False)
    ax = table.plot.bar(x="Class", y="Count", figsize=(12, 4), legend=False)
    save_figure(ax.figure, output / "class_distribution.png")


def smoke_subset(x, y, size):
    import numpy as np
    from sklearn.model_selection import train_test_split

    if len(y) <= size:
        return x, y
    selected, _ = train_test_split(np.arange(len(y)), train_size=size, stratify=y, random_state=SEED)
    return x[selected], y[selected]


def run(args, output):
    import matplotlib

    matplotlib.use("Agg")
    import torch
    from threadpoolctl import threadpool_limits

    from src import part_a_classical, part_a_clustering, part_a_eval, part_a_nn
    from src.data_loader import load_cifar, split_cifar
    from src.utils import get_device, save_json, set_seed

    x, y = load_cifar()
    y = y.reshape(-1)
    if x.ndim != 4 or x.shape[1:] != (32, 32, 3) or len(x) != len(y):
        raise ValueError("CIFAR 資料形狀錯誤：需要 X=(N,32,32,3)、y=(N,)。")
    splits = split_cifar(x, y, seed=SEED)
    device = get_device()
    output.mkdir(parents=True, exist_ok=True)
    # Exclusive run marker prevents simultaneous runs from sharing an output tree.
    with (output / "RUN_MODE.txt").open("x", encoding="utf-8") as marker:
        marker.write("SMOKE TEST — 僅供流程驗證\n" if args.smoke_test else "FULL REPRODUCTION\n")
    explore(x, y, output)
    del x, y
    if args.smoke_test:
        splits = tuple(
            item for index, size in zip((0, 2, 4), (600, 200, 200))
            for item in smoke_subset(splits[index], splits[index + 1], size)
        )
    x, y, xv, yv, xt, yt = splits
    packages = ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "torch", "torchvision",
                "matplotlib", "seaborn")
    save_json({"mode": "smoke_test" if args.smoke_test else "full", "seed": SEED, "device": str(device),
               "train": len(y), "validation": len(yv), "test": len(yt), "python": python_version(),
               "packages": {name: version(name) for name in packages}}, output / "run_info.json")
    print(f"[Part A] {device} | {output}", flush=True)
    set_seed(SEED)
    with ExitStack() as cleanup:
        cleanup.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(min(4, torch.get_num_threads()))
        cleanup.enter_context(threadpool_limits(limits=2))
        svm, classical, optimized, predictions = part_a_classical.run_experiment(x, y, xv, yv, output, args.smoke_test)
        mlp, mlp_predictions = part_a_nn.run_mlp(x, y, xv, yv, output, args.smoke_test, device)
        _, cnn, cnn_pred = part_a_nn.run_cnn(x, y, xv, yv, output, args.smoke_test, device)
        predictions.update(mlp_predictions, CNN=cnn_pred)
        part_a_eval.evaluate_validation(classical, optimized, mlp, cnn, predictions, xv, yv, output)

        binary_train, binary_val = (y == 3) | (y == 5), (yv == 3) | (yv == 5)
        _, binary, probabilities = part_a_nn.run_cnn(
            x[binary_train], y[binary_train] == 5, xv[binary_val], yv[binary_val] == 5,
            output, args.smoke_test, device, binary=True,
        )
        part_a_eval.evaluate_binary(binary, xv[binary_val], (yv[binary_val] == 5).astype(int), probabilities, output)
        part_a_clustering.run_experiment(x, y, output, args.smoke_test)
        checkpoint = output / "cnn" / "best_cnn.pth"
        part_a_eval.evaluate_test(svm, checkpoint, xt, yt, device, output)
        models = output / "models"
        models.mkdir()
        part_a_classical.export_model(svm, models / "cifar_classical.joblib")
        copyfile(checkpoint, models / "cifar_cnn.pth")
    print(f"[Part A] 完成：{output}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="使用助教提供的 CIFAR-10 訓練資料重現 Part A")
    parser.add_argument("--output-dir", type=Path, default=PART_A_REPRODUCED_OUT_DIR,
                        help="結果目錄（Smoke Test 自動使用同層、加上 _smoke 的獨立目錄）")
    parser.add_argument("--smoke-test", action="store_true", help="縮小資料、搜尋範圍及 epoch，僅驗證流程")
    args = parser.parse_args(argv)
    try:
        output = output_path(args.output_dir, args.smoke_test)
        if not CIFAR_TRAIN_FILE.is_file():
            raise FileNotFoundError(f"找不到資料檔：{CIFAR_TRAIN_FILE}。請放入助教提供的 cifar_train.npz。")
        run(args, output)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"[Part A] {error}\n")


if __name__ == "__main__":
    main()
