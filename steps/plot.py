import argparse
import json
import logging

from matplotlib import pyplot as plt

from steps.helpers import get_results_dir, get_data_dir

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="plot",
        description="Draw plots from multiple experiments."
    )
    args = parser.parse_args()

    ####################################################################################################################
    # accuracy for different numbers of rows
    ####################################################################################################################

    results_dir_3_rows = get_results_dir("3_rows")
    results_dir_10_rows = get_results_dir("10_rows")

    with open(results_dir_3_rows / "accuracy.json", "r", encoding="utf-8") as file:
        accuracy_3_rows = json.load(file)

    with open(results_dir_10_rows / "accuracy.json", "r", encoding="utf-8") as file:
        accuracy_10_rows = json.load(file)

    x = [0, 1]
    y = [accuracy_3_rows, accuracy_10_rows]
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.figsize"] = (4, 2)
    plt.bar(x, y, color="#E9503E")
    plt.xticks((0, 1), labels=("3 rows", "10 rows"))
    plt.ylim((0, 1))
    plt.ylabel("accuracy")
    plt.savefig(get_data_dir() / "accuracy_for_num_rows.pdf", bbox_inches="tight")
