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

## Part A：在本機重現 CIFAR-10 實驗

原始 [Notebook](src/part_a.ipynb) 保留 Colab 程式、輸出與歷史結果，供查閱；正式重現使用 [Part A 入口](src/part_a_run.py)，不需要 Colab、Google Drive、歷史 CSV 或 checkpoint。

### 環境與資料

建議使用 Python 3.10–3.13 的虛擬環境，並選用平台上有輪件的套件配對：

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt "scikit-learn==1.6.1"
```

scikit-learn 1.6.1 是原始 CIFAR joblib 的匯出版本；載入既有模型時優先使用同一版本，新模型也應在相同版本下匯出與載入。CPU 可執行；偵測到 CUDA 時 CNN 自動使用 GPU。請從 [PyTorch 官方安裝頁](https://pytorch.org/get-started/locally/) 選擇同一來源的 torch／torchvision 相容組合，例如 torch 2.9.1 搭配 torchvision 0.24.1（官方有 CPU 與 CUDA 輪件）。DataLoader 使用單處理程序，以支援 Windows、macOS 與 Linux。

請將助教提供的 `cifar_train.npz` 放在 [data/](data/) 下。程式以 seed 42 分層切成 70% 訓練、15% 驗證、15% 保留測試；隱藏資料只用於推論。

### 執行與輸出

在專案根目錄執行：

```bash
python -m src.part_a_run --help
python -m src.part_a_run --smoke-test
python -m src.part_a_run
python -m src.part_a_run --output-dir outputs/part_a_reproduced
```

- 完整重現預設寫入 `outputs/part_a_reproduced/`，模型位於其 `models/` 子目錄。不改寫正式成果。
- Smoke Test 預設寫入 `outputs/part_a_reproduced_smoke/`；自訂路徑也會加上 `_smoke`。目錄內有模式標記，數值不可用於正式報告。
- 每次請使用新的或空的輸出目錄，避免把不同次實驗的 CSV、圖表或模型混在一起。預設重現目錄已排除於 Git；自訂目錄也請勿將大型產物加入版控。
- 完整 Grid Search、SVM 校準、CNN 50 epochs 與 t-SNE 可能耗時很長，尤其是 CPU。歷史最佳參數和 epoch 只是參照；匯出模型使用當次 CV／驗證結果。
- 評估比較以驗證集計算；`final/final_test_results.csv` 才是兩個匯出模型對保留測試集的最終評估。

### 使用既有或重現模型推論

```bash
python predict.py --data-dir path/to/hidden-data --out-dir predictions
python predict.py --part-a-only --models-dir outputs/part_a_reproduced/models --data-dir path/to/hidden-data --out-dir predictions_a
```

第一條使用正式模型並產生 A/B/C 四份 CSV；第二條只需要 `cifar_hidden_X.npz`，輸出兩份 CIFAR CSV。助教自檢腳本仍採正式繳交路徑。舊報告彙整腳本預期早期 Part A JSON 與模型字典格式，未連到目前的 Notebook 成果；整理 Part A 報告請使用本次輸出的 `evaluation/overall_model_comparison.csv` 及 `final/final_test_results.csv`。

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
│   ├── part_a/                     #   Part A 正式歷史輸出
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
    ├── part_a.ipynb                # Part A 原始 Colab 實驗紀錄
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
  - 執行：`python -m src.part_a_run`（先用 `--smoke-test` 檢查環境）。
  - 產出模型：`outputs/part_a_reproduced/models/` 下的 `cifar_classical.joblib` 與 `cifar_cnn.pth`。
  - 產出結果：`outputs/part_a_reproduced/`，正式歷史結果保留在 `outputs/part_a/`。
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
