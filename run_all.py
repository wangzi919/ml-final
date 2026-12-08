"""一鍵依序執行全專案實驗的主腳本。

執行順序：
1. Part A1 (傳統模型)
2. Part A2 (MLP + CNN)
3. Part A3 (Part A 總評估與錯誤分析)
4. Part A4 (PCA + K-Means + t-SNE)
5. Part B  (California Housing 房價迴歸)
6. Part C  (Jena Climate 氣溫預測)
"""

from src import (
    part_a_classical,
    part_a_clustering,
    part_a_eval,
    part_a_nn,
    part_b_housing,
    part_c_climate,
)


def main() -> None:
    part_a_classical.main()
    part_a_nn.main()
    part_a_eval.main()
    part_a_clustering.main()
    part_b_housing.main()
    part_c_climate.main()
    print("\n=== 所有實驗執行完成！請檢查 models/ 與 outputs/，接著執行 python scripts/self_check.py ===")


if __name__ == "__main__":
    main()
