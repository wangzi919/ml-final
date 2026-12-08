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

## 2. 專案結構與 4 位組員分工（ABC 各一人 ＋ 最終整合與報告一人）

```text
ml_final/
├── README.md
├── requirements.txt
├── predict.py                      # [組員 4] 助教評分用獨立推論腳本
├── run_all.py                      # [組員 4] 一鍵依序執行所有實驗
├── data/                           # 放置助教提供的 *_train.npz（不進 Git）
├── models/                         # 存放 4 個最終模型與前處理器
├── outputs/                        # 存放各 Part 輸出的圖表 (.png)、表格 (.csv)、指標 (.json)
│   ├── part_a/                     #   Part A 輸出
│   ├── part_b/                     #   Part B 輸出
│   ├── part_c/                     #   Part C 輸出
│   ├── hidden_check/               #   self_check.py 驗證輸出
│   └── report_summary.md           #   collect_report_summary.py 彙整之報告數字摘要
├── scripts/
│   ├── self_check.py               # [組員 4] 依 Spec 第 7 頁做乾淨資料夾驗證
│   └── collect_report_summary.py   # [組員 4] 彙整 Part A/B/C 數據與 4 模型參數產出報告摘要
└── src/
    ├── config.py                   # 全域 SEED=42、路徑與切分比例常數
    ├── utils.py                    # 固定隨機種子、計時器、指標、存圖/JSON 工具
    ├── data_loader.py              # 三份資料集的載入與無洩漏切分函式
    ├── part_a_classical.py         # [組員 1] Part A1
    ├── part_a_nn.py                # [組員 1] Part A2（內含 MLP / CNN 定義）
    ├── part_a_eval.py              # [組員 1] Part A3
    ├── part_a_clustering.py        # [組員 1] Part A4
    ├── part_a_run.py               # [組員 1] 一鍵執行 Part A (A1->A2->A3->A4)
    ├── part_b_housing.py           # [組員 2] Part B
    └── part_c_climate.py           # [組員 3] Part C（內含 RNN/LSTM/GRU 定義）
```

> **設計原則**：Part A、Part B、Part C 的模型定義與訓練腳本**完全隔離**，三位負責訓練的組員各自跑自己的指令、修改自己的檔案、產出各自資料夾下的結果，不會互相干擾或產生 Git 衝突。

---

## 3. 各組員負責檔案與執行指令

- **組員 1（Part A 負責人：影像分類 + 分群）**
  - 負責修改：`src/part_a_classical.py`、`src/part_a_nn.py`、`src/part_a_eval.py`、`src/part_a_clustering.py`
  - 執行：`python -m src.part_a_run`（或依序跑 `part_a_classical` → `part_a_nn` → `part_a_eval` → `part_a_clustering`）
  - 產出模型：`models/cifar_classical.joblib`、`models/cifar_cnn.pt`
  - 產出結果：`outputs/part_a/`（所有 A1–A4 圖表、比較表與 JSON）
  - 補充：負責撰寫或提供報告 **Section 2 (Part A)** 的圖表解讀；若改動 `CIFARCNN` 層數結構（非僅調參數），需通知組員 4 同步 `predict.py`。

- **組員 2（Part B 負責人：房價迴歸）**
  - 負責修改：`src/part_b_housing.py`
  - 執行：`python -m src.part_b_housing`
  - 產出模型：`models/housing_model.joblib`
  - 產出結果：`outputs/part_b/`（6 模型比較表、Poly 曲線、Ridge/Lasso 調參與係數、殘差分析圖）
  - 補充：負責撰寫或提供報告 **Section 3 (Part B)** 的圖表解讀。

- **組員 3（Part C 負責人：氣溫時間序列預測）**
  - 負責修改：`src/part_c_climate.py`
  - 執行：`python -m src.part_c_climate`
  - 產出模型：`models/climate_bundle.joblib`（若 RNN/LSTM/GRU 勝出則另存 `models/climate_rnn.pt`）
  - 產出結果：`outputs/part_c/`（時間序切分資訊、4 模型比較表、RNN 訓練曲線、Top-20 最大誤差與預測圖）
  - 補充：負責撰寫或提供報告 **Section 4 (Part C)** 的圖表解讀；若改動 `ClimateRNNModel` 層數結構（非僅調參數），需通知組員 4 同步 `predict.py`。

- **組員 4（最終整合程式碼 ＋ 報告負責人）**
  - 負責維護與執行：`predict.py`、`run_all.py`、`requirements.txt`、`scripts/self_check.py`、`scripts/collect_report_summary.py`
  - 待組員 1–3 將最終模型（`models/`）與結果（`outputs/`）push 後，依序執行：
    1. `python scripts/collect_report_summary.py` → 產出 `outputs/report_summary.md`（自動整理環境版本、切分資訊、Part A vs Part C 深度學習進步幅度與 4 模型超參數）。
    2. `python scripts/self_check.py` → 在乾淨資料夾實測 `predict.py`，確認 4 份 CSV 輸出格式完全符合助教規定。
  - 負責主導撰寫報告 **Cover page、Section 1 (Data & Methods)、Section 5 (Conclusion)、Appendix**，並整合組員 1–3 的 Section 2–4 輸出最終 PDF 報告與檢查所有繳交物。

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
