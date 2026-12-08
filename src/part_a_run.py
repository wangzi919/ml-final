"""[組員 1 / Part A 負責人] 一鍵依序執行 Part A 全部實驗 (A1 -> A2 -> A3 -> A4)。

執行方式：
    python -m src.part_a_run
"""

from src import part_a_classical, part_a_clustering, part_a_eval, part_a_nn


def main() -> None:
    part_a_classical.main()
    part_a_nn.main()
    part_a_eval.main()
    part_a_clustering.main()
    print("\n=== Part A 全部實驗完成！結果位於 outputs/part_a/，模型位於 models/ ===")


if __name__ == "__main__":
    main()
