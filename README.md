# Machine Learning Final Project

已訓練好的模型放在 `models/`，實驗結果放在 `outputs/`。

## 1. 取得專案與建立環境

安裝套件：

```bash
python -m pip install -r requirements.txt "scikit-learn==1.6.1"
python -m pip check
```

## 2. 使用最終Models

### 2.1 Models存放位置

```text
models/
├── cifar_classical.joblib
├── cifar_cnn.pth
├── housing_model.joblib
├── climate_bundle.joblib
└── climate_rnn.pt
```

### 2.2 Predict.py

在專案根目錄執行：

```bash
python predict.py --data-dir "放測試資料的資料夾" --out-dir predictions
```

也可用 `--models-dir` 指定模型資料夾。

## 3. 預測輸出

執行完成後，`predictions/` 應該會包含：

```text
predictions/
├── pred_cifar_classical.csv
├── pred_cifar_cnn.csv
├── pred_housing.csv
└──  pred_climate.csv
```

## 4. 實驗重現

記得把資料放進`data/` ：

```text
data/
├── cifar_train.npz
├── housing_train.npz
└── climate_train.npz
```

### 全部實驗

```bash
python run_all.py
```

依序執行 Part A、B、C 的完整實驗。

## 5. 專案結構

```text
ml-final/
├── README.md
├── requirements.txt
├── predict.py
├── run_all.py
├── final_project_spec_student_en.pdf
├── data/                         # 放資料
├── models/                       # 放訓練好的模型
├── outputs/
│   ├── part_a/                   # Part A 結果
│   ├── part_b/                   # Part B 結果
│   └── part_c/                   # Part C 結果
├── scripts/                      # 開發及繳交前自檢工具
└── src/
    ├── config.py
    ├── data_loader.py
    ├── utils.py
    ├── part_a.ipynb              # Part A Colab 實驗紀錄
    ├── part_a_classical.py
    ├── part_a_nn.py
    ├── part_a_eval.py
    ├── part_a_clustering.py
    ├── part_a_run.py
    ├── part_b_housing.py
    └── part_c_climate.py
```
