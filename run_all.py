"""一鍵依序執行全專案實驗的主腳本。

執行順序：
1. Part A (重現實驗，輸出至獨立目錄)
2. Part B (California Housing 房價迴歸)
3. Part C (Jena Climate 氣溫預測)
"""

from src import part_a_run, part_b_housing, part_c_climate


def main() -> None:
    part_a_run.main([])
    part_b_housing.main()
    part_c_climate.main()
    print("\n=== 所有實驗執行完成！請檢查 models/ 與 outputs/，接著執行 python scripts/self_check.py ===")


if __name__ == "__main__":
    main()
