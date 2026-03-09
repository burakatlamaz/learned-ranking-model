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

    results_dir_with_context = get_results_dir("nameguess_with_context")
    results_dir_no_context = get_results_dir("nameguess_no_context")

    with open(results_dir_with_context / "accuracy.json", "r", encoding="utf-8") as file:
        results_with_context = json.load(file)

    with open(results_dir_no_context / "accuracy.json", "r", encoding="utf-8") as file:
        results_no_context = json.load(file)

    em_scores = [results_no_context["exact_match"], results_with_context["exact_match"]]
    f1_scores = [results_no_context["f1"], results_with_context["f1"]]

    x = [0, 1]
    width = 0.35
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.figsize"] = (5, 3)
    plt.bar([i - width / 2 for i in x], em_scores, width, color="#E9503E", label="Exact Match")
    plt.bar([i + width / 2 for i in x], f1_scores, width, color="#4C72B0", label="F1")
    plt.xticks((0, 1), labels=("q only", "t' + q"))
    plt.ylim((0, 1))
    plt.ylabel("score")
    plt.ylabel("Exact match")
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig(get_data_dir() / "nameguess_context_comparison.pdf", bbox_inches="tight")