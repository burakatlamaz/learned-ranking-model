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

    experiments = {
        "q only": "nameguess_no_context",
        "t' + q": "nameguess_with_context",
        "q only + candidates": "nameguess_no_context_candidates",
        "t' + q + candidates": "nameguess_with_context_candidates",
        "q only + refine": "nameguess_no_context_refine",
        "t' + q + refine": "nameguess_with_context_refine",
    }

    em_scores, f1_scores, labels = [], [], []
    for label, exp_name in experiments.items():
        with open(get_results_dir(exp_name) / "accuracy.json", "r", encoding="utf-8") as file:
            results = json.load(file)
        labels.append(label)
        em_scores.append(results["exact_match"])
        f1_scores.append(results["f1"])

    x = list(range(len(labels)))
    width = 0.35
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.figsize"] = (7, 3)
    plt.bar([i - width / 2 for i in x], em_scores, width, color="#E9503E", label="Exact Match")
    plt.bar([i + width / 2 for i in x], f1_scores, width, color="#4C72B0", label="F1")
    plt.xticks(x, labels=labels)
    plt.ylim((0, 1))
    plt.ylabel("score")
    plt.title("NameGuess: Baseline, Failed Upgrade, and Selective Refinement")
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig(get_data_dir() / "nameguess_results.pdf", bbox_inches="tight")
