"""[組員 4 負責驗收] 依 Spec 第 7 頁第 3 點進行乾淨環境自我檢查 (Self-Check)。

步驟：
1. 從 data/*.npz 各切出 50 筆樣本，存為 cifar_hidden_X.npz、housing_hidden_X.npz、
   climate_hidden_X.npz（含 id 與 X 欄位）。
2. 在暫存的「乾淨資料夾」中僅複製 predict.py、models/ 與 requirements.txt，
   執行 `python predict.py --data-dir ... --out-dir ...`。
3. 驗證 4 份 CSV 是否皆正確產生，欄位為 id,pred、無缺漏或重複 id、型別與數值皆合法。

執行方式：
    python scripts/self_check.py
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUT_CHECK_DIR = ROOT_DIR / "outputs" / "hidden_check"

REQUIRED_MODELS = [
    "cifar_classical.joblib",
    "cifar_cnn.pth",
    "housing_model.joblib",
    "climate_bundle.joblib",
    "climate_rnn.pt",
]

EXPECTED_OUTPUTS = {
    "pred_cifar_classical.csv": "int",
    "pred_cifar_cnn.csv": "int",
    "pred_housing.csv": "float",
    "pred_climate.csv": "float",
}


def main() -> None:
    # 確認模型檔案已存在
    missing_models = [m for m in REQUIRED_MODELS if not (MODELS_DIR / m).exists()]
    if missing_models:
        raise FileNotFoundError(
            f"models/ 缺少必要模型檔：{missing_models}\n"
            "請先完成各 Part 訓練並產生對應模型後再執行 self_check.py。"
        )

    n_slice = 50
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        clean_repo = tmp_dir / "clean_submit"
        fake_hidden_dir = tmp_dir / "hidden_data"
        clean_repo.mkdir()
        fake_hidden_dir.mkdir()

        # 複製僅有的交付物：predict.py, models/, requirements.txt
        shutil.copy2(ROOT_DIR / "predict.py", clean_repo / "predict.py")
        shutil.copy2(ROOT_DIR / "requirements.txt", clean_repo / "requirements.txt")
        shutil.copytree(MODELS_DIR, clean_repo / "models")

        # 切出與 *_hidden_X.npz 相同格式的測試切片
        for src_name, dst_name in [
            ("cifar_train.npz", "cifar_hidden_X.npz"),
            ("housing_train.npz", "housing_hidden_X.npz"),
            ("climate_train.npz", "climate_hidden_X.npz"),
        ]:
            npz = np.load(DATA_DIR / src_name)
            X_slice = npz["X"][:n_slice]
            ids = np.arange(n_slice)
            np.savez(fake_hidden_dir / dst_name, id=ids, X=X_slice)

        OUT_CHECK_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(clean_repo / "predict.py"),
            "--data-dir",
            str(fake_hidden_dir),
            "--out-dir",
            str(OUT_CHECK_DIR),
        ]
        print("[Self-Check] 在乾淨資料夾執行:", " ".join(cmd))
        subprocess.run(cmd, cwd=str(clean_repo), check=True)

    # 驗證輸出 CSV 格式
    for csv_name, dtype_kind in EXPECTED_OUTPUTS.items():
        csv_path = OUT_CHECK_DIR / csv_name
        assert csv_path.exists(), f"缺少輸出檔: {csv_path}"
        df = pd.read_csv(csv_path)
        assert list(df.columns) == ["id", "pred"], f"{csv_name} 欄位錯誤: {df.columns}"
        assert len(df) == n_slice, f"{csv_name} 筆數錯誤: {len(df)} != {n_slice}"
        assert df["id"].nunique() == n_slice, f"{csv_name} 存在重複 id"
        assert not df["pred"].isna().any(), f"{csv_name} 含有 NaN"
        if dtype_kind == "int":
            assert np.issubdtype(df["pred"].dtype, np.integer), f"{csv_name} pred 非整數"
            assert df["pred"].between(0, 9).all(), f"{csv_name} 類別超出 0..9"
        else:
            assert np.isfinite(df["pred"]).all(), f"{csv_name} 含有非有限浮點數"
        print(f"  [PASS] {csv_name} ({len(df)} rows, sample pred={df['pred'].iloc[:3].tolist()})")

    print("[Self-Check] 全部驗證通過！")


if __name__ == "__main__":
    main()
