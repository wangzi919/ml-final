# Machine Learning Final Project: Comparing Models on Three Tasks

本專案為機器學習期末分組作業程式碼架構，涵蓋三個任務：
- **Part A (45%)**: CIFAR-10 影像分類（傳統模型 + 集成、MLP/CNN、評估與錯誤分析、PCA + K-Means + t-SNE）
- **Part B (25%)**: California Housing 房價迴歸（6 種迴歸模型比較、Polynomial 階數、Ridge/Lasso 調參與殘差分析）
- **Part C (25%)**: Jena Climate 氣溫預測（時間序切分、Linear Regression vs Simple RNN / LSTM / GRU、誤差分析）
- **Report Conclusion (5%)**: 比較 Part A 與 Part C 深度學習相對於傳統方法的優勢差距

---

## 1. 環境安裝與資料準備

```bash
pip install -r requirements.txt
```

請將助教提供的三個訓練資料檔放入 `data/` 資料夾：
- `data/cifar_train.npz`
- `data/housing_train.npz`
- `data/climate_train.npz`

---

## 2. 專案結構與 4 位組員分工

```text
ml_final/
├── README.md
├── requirements.txt
├── predict.py                  # [組員 4 主導驗證] 助教評分用獨立推論腳本
├── run_all.py                  # 一鍵依序執行所有實驗
├── data/                       # 放置助教提供的 *_train.npz
├── models/                     # 存放 4 個最終模型與前處理器
├── outputs/                    # 存放各 Part 輸出的圖表 (.png)、表格 (.csv)、指標 (.json)
│   ├── part_a/
│   ├── part_b/
│   ├── part_c/
│   └── hidden_check/
├── scripts/
│   └── self_check.py           # [組員 4] 依 Spec 第 7 頁做乾淨資料夾驗證
└── src/
    ├── config.py               # 全域 SEED=42、路徑與切分比例常數
    ├── utils.py                # 固定隨機種子、計時器、指標、存圖/JSON 工具
    ├── data_loader.py          # 三份資料集的載入與無洩漏切分函式
    ├── nn_architectures.py     # Part A (MLP/CNN) 與 Part C (RNN/LSTM/GRU) 模型架構
    ├── part_a_classical.py     # [組員 1] Part A1
    ├── part_a_clustering.py    # [組員 1] Part A4
    ├── part_a_nn.py            # [組員 2] Part A2
    ├── part_a_eval.py          # [組員 2] Part A3
    ├── part_b_housing.py       # [組員 3] Part B
    └── part_c_climate.py       # [組員 4] Part C
```

---

## 3. 各組員負責檔案與執行指令

- **組員 1（Part A1 + A4）**
  - 負責修改：`src/part_a_classical.py`、`src/part_a_clustering.py`
  - 執行：`python -m src.part_a_classical` 與 `python -m src.part_a_clustering`
  - 產出：`models/cifar_classical.joblib`、`outputs/part_a/a1_*`、`outputs/part_a/a4_*`、`outputs/part_a/classical_test_outputs.npz`

- **組員 2（Part A2 + A3）**
  - 負責修改：`src/nn_architectures.py`（Part A 網路架構）、`src/part_a_nn.py`、`src/part_a_eval.py`
  - 執行：`python -m src.part_a_nn`，確認組員 1 也跑完後執行 `python -m src.part_a_eval`
  - 產出：`models/cifar_cnn.pt`、`outputs/part_a/a2_*`、`outputs/part_a/a3_*`、`outputs/part_a/nn_test_outputs.npz`

- **組員 3（Part B）**
  - 負責修改：`src/part_b_housing.py`
  - 執行：`python -m src.part_b_housing`
  - 產出：`models/housing_model.joblib`、`outputs/part_b/b_*`

- **組員 4（Part C + 整合驗證）**
  - 負責修改：`src/nn_architectures.py`（Part C 序列架構）、`src/part_c_climate.py`、`predict.py`
  - 執行：`python -m src.part_c_climate`
  - 產出：`models/climate_bundle.joblib`（及 `models/climate_rnn.pt`）、`outputs/part_c/c_*`
  - 最後確認全員模型都存入 `models/` 後執行：`python scripts/self_check.py`

---

## 4. 助教統一推論指令 (Hidden Test Set)

```bash
python predict.py --data-dir <folder> --out-dir <output folder>
```

將讀取 `cifar_hidden_X.npz`、`housing_hidden_X.npz`、`climate_hidden_X.npz`，並在 `<output folder>` 產生：
- `pred_cifar_classical.csv`
- `pred_cifar_cnn.csv`
- `pred_housing.csv`
- `pred_climate.csv`
