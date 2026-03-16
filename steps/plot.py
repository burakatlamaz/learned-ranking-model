import argparse
import json
import logging
from pathlib import Path

from matplotlib import pyplot as plt

from steps.helpers import get_data_dir, get_results_dir

logger = logging.getLogger(__name__)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def pct(value: float) -> str:
    return f"{value * 100:.1f}"


def title_case_difficulty(difficulty: str) -> str:
    if difficulty == "extra_hard":
        return "Extra-hard"
    return difficulty.replace("_", " ").title()


def draw_table_image(
        output_path: Path,
        headers: list[str],
        rows: list[list[str]],
        title: str,
        figure_size: tuple[float, float]
) -> None:
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=figure_size)
    fig.patch.set_facecolor("white")
    ax.axis("off")

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center",
        bbox=[0, 0, 1, 0.88],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.5)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#C8C8C8")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor("#E9ECEF")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("white")

    ax.set_title(title, fontsize=15, weight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def draw_reproducibility_overall_plot(
        output_path: Path,
        paper_overall: dict[str, float],
        reproduced_q: dict[str, float],
        reproduced_tq: dict[str, float]
) -> None:
    labels = ["q", "t'+q"]
    paper_em = [paper_overall["q_em"] / 100, paper_overall["tq_em"] / 100]
    reproduced_em = [reproduced_q["exact_match"], reproduced_tq["exact_match"]]
    paper_f1 = [paper_overall["q_f1"] / 100, paper_overall["tq_f1"] / 100]
    reproduced_f1 = [reproduced_q["f1"], reproduced_tq["f1"]]

    x = list(range(len(labels)))
    width = 0.32

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True)
    fig.subplots_adjust(wspace=0.18)

    for ax, title, paper_scores, reproduced_scores in [
        (axes[0], "Exact Match (%)", paper_em, reproduced_em),
        (axes[1], "F1 (%)", paper_f1, reproduced_f1),
    ]:
        ax.bar(
            [i - width / 2 for i in x],
            paper_scores,
            width,
            color="#4C72B0",
            label="Paper (GPT-4)"
        )
        ax.bar(
            [i + width / 2 for i in x],
            reproduced_scores,
            width,
            color="#E9503E",
            label="Reproduced (GPT-5-mini)"
        )
        ax.set_title(title, fontsize=13, weight="bold")
        ax.set_xticks(x, labels)
        ax.set_ylim((0, 1))
        ax.set_ylabel("Score", fontsize=12, weight="bold")
        ax.tick_params(axis="both", labelsize=11)

        for bar_x, value in zip([i - width / 2 for i in x], paper_scores):
            ax.text(bar_x, value + 0.008, f"{value * 100:.1f}", ha="center", va="bottom", fontsize=10, weight="bold")
        for bar_x, value in zip([i + width / 2 for i in x], reproduced_scores):
            ax.text(bar_x, value + 0.008, f"{value * 100:.1f}", ha="center", va="bottom", fontsize=10, weight="bold")

    axes[0].legend(loc="upper left", fontsize=9, frameon=True)
    fig.suptitle("Overall Results", fontsize=15, weight="bold")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def draw_candidate_difficulty_plot(
        output_path: Path,
        baseline_q_difficulty: dict[str, dict[str, float]],
        baseline_tq_difficulty: dict[str, dict[str, float]],
        candidate_q_difficulty: dict[str, dict[str, float]],
        candidate_tq_difficulty: dict[str, dict[str, float]],
        metric_key: str,
        plot_title: str,
        y_label: str,
) -> None:
    difficulty_order = ["easy", "medium", "hard", "extra_hard"]
    labels = [title_case_difficulty(difficulty) for difficulty in difficulty_order]

    baseline_q_scores = [baseline_q_difficulty[difficulty][metric_key] for difficulty in difficulty_order]
    candidate_q_scores = [candidate_q_difficulty[difficulty][metric_key] for difficulty in difficulty_order]
    baseline_tq_scores = [baseline_tq_difficulty[difficulty][metric_key] for difficulty in difficulty_order]
    candidate_tq_scores = [candidate_tq_difficulty[difficulty][metric_key] for difficulty in difficulty_order]

    x = list(range(len(labels)))
    width = 0.34

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    fig.subplots_adjust(wspace=0.18, top=0.86)

    for ax, panel_title, baseline_scores, candidate_scores in [
        (axes[0], "q", baseline_q_scores, candidate_q_scores),
        (axes[1], "t'+q", baseline_tq_scores, candidate_tq_scores),
    ]:
        ax.bar(
            [i - width / 2 for i in x],
            baseline_scores,
            width,
            color="#4C72B0",
            label="Baseline"
        )
        ax.bar(
            [i + width / 2 for i in x],
            candidate_scores,
            width,
            color="#E9503E",
            label="Candidate"
        )
        ax.set_title(panel_title, fontsize=13, weight="bold")
        ax.set_xticks(x, labels)
        ax.set_ylim((0, 1))
        ax.set_ylabel(y_label, fontsize=12, weight="bold")
        ax.tick_params(axis="x", labelsize=10, rotation=0)
        ax.tick_params(axis="y", labelsize=11)

        for bar_x, baseline_value, candidate_value in zip([i - width / 2 for i in x], baseline_scores, candidate_scores):
            ax.text(
                bar_x,
                baseline_value + 0.008,
                f"{baseline_value * 100:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                weight="bold",
            )
            ax.text(
                bar_x + width,
                candidate_value + 0.008,
                f"{candidate_value * 100:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                weight="bold",
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(plot_title, fontsize=15, weight="bold", y=0.97)
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.93))
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(output_path, bbox_inches="tight", dpi=220)
    plt.close()


if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="plot",
        description="Draw plots and create result tables."
    )
    args = parser.parse_args()

    data_dir = get_data_dir()
    paper_results = load_json(data_dir / "paper_results.json")
    paper_overall = paper_results["overall"]
    paper_difficulty = paper_results["difficulty"]

    baseline_q = load_json(get_results_dir("nameguess_no_context_promptfix") / "accuracy.json")
    baseline_tq = load_json(get_results_dir("nameguess_with_context_promptfix") / "accuracy.json")
    candidate_q = load_json(get_results_dir("nameguess_no_context_candidates_promptfix") / "accuracy.json")
    candidate_tq = load_json(get_results_dir("nameguess_with_context_candidates_promptfix") / "accuracy.json")

    baseline_q_dataset = load_json(get_results_dir("nameguess_no_context_promptfix") / "dataset.json")
    baseline_tq_dataset = load_json(get_results_dir("nameguess_with_context_promptfix") / "dataset.json")

    baseline_q_difficulty = load_json(get_results_dir("nameguess_no_context_promptfix") / "difficulty.json")
    baseline_tq_difficulty = load_json(get_results_dir("nameguess_with_context_promptfix") / "difficulty.json")
    candidate_q_difficulty = load_json(get_results_dir("nameguess_no_context_candidates_promptfix") / "difficulty.json")
    candidate_tq_difficulty = load_json(get_results_dir("nameguess_with_context_candidates_promptfix") / "difficulty.json")

    reproducibility_overall_headers = [
        "Setting",
        "Paper EM",
        "Reprod. EM",
        "Paper F1",
        "Reprod. F1",
    ]
    reproducibility_overall_rows = [
        ["q", f"{paper_overall['q_em']:.1f}", pct(baseline_q["exact_match"]), f"{paper_overall['q_f1']:.1f}", pct(baseline_q["f1"])],
        ["t'+q", f"{paper_overall['tq_em']:.1f}", pct(baseline_tq["exact_match"]), f"{paper_overall['tq_f1']:.1f}", pct(baseline_tq["f1"])],
    ]
    draw_table_image(
        data_dir / "reproducibility_overall_table.png",
        reproducibility_overall_headers,
        reproducibility_overall_rows,
        "Overall Results",
        (8.8, 2.8),
    )

    reproducibility_difficulty_headers = [
        "Difficulty",
        "Paper EM",
        "Reprod. EM",
        "Paper F1",
        "Reprod. F1",
    ]
    reproducibility_difficulty_rows = []
    for difficulty in ["easy", "medium", "hard", "extra_hard"]:
        reproducibility_difficulty_rows.append([
            title_case_difficulty(difficulty),
            f"{paper_difficulty[difficulty]['q_em']:.1f} → {paper_difficulty[difficulty]['tq_em']:.1f}",
            f"{pct(baseline_q_difficulty[difficulty]['exact_match'])} → {pct(baseline_tq_difficulty[difficulty]['exact_match'])}",
            f"{paper_difficulty[difficulty]['q_f1']:.1f} → {paper_difficulty[difficulty]['tq_f1']:.1f}",
            f"{pct(baseline_q_difficulty[difficulty]['f1'])} → {pct(baseline_tq_difficulty[difficulty]['f1'])}",
        ])
    draw_table_image(
        data_dir / "reproducibility_difficulty_table.png",
        reproducibility_difficulty_headers,
        reproducibility_difficulty_rows,
        "Difficulty Trend: q -> t'+q",
        (10.8, 3.4),
    )

    reproduction_dataset_headers = [
        "Dataset",
        "Baseline q EM",
        "Baseline t'+q EM",
        "Baseline q F1",
        "Baseline t'+q F1",
    ]
    reproduction_dataset_rows = []
    for dataset in ["sf", "chicago", "la"]:
        reproduction_dataset_rows.append([
            dataset.upper() if dataset != "chicago" else "CHI",
            pct(baseline_q_dataset[dataset]["exact_match"]),
            pct(baseline_tq_dataset[dataset]["exact_match"]),
            pct(baseline_q_dataset[dataset]["f1"]),
            pct(baseline_tq_dataset[dataset]["f1"]),
        ])
    draw_table_image(
        data_dir / "reproduction_per_dataset_table.png",
        reproduction_dataset_headers,
        reproduction_dataset_rows,
        "Per Dataset",
        (8.8, 3.0),
    )

    candidate_overall_headers = [
        "Metric",
        "Baseline q",
        "Candidate q",
        "Baseline t'+q",
        "Candidate t'+q",
    ]
    candidate_overall_rows = [
        ["EM", pct(baseline_q["exact_match"]), pct(candidate_q["exact_match"]), pct(baseline_tq["exact_match"]), pct(candidate_tq["exact_match"])],
        ["F1", pct(baseline_q["f1"]), pct(candidate_q["f1"]), pct(baseline_tq["f1"]), pct(candidate_tq["f1"])],
    ]
    draw_table_image(
        data_dir / "candidate_overall_table.png",
        candidate_overall_headers,
        candidate_overall_rows,
        "Candidate Results",
        (8.6, 2.8),
    )
    draw_reproducibility_overall_plot(
        data_dir / "reproducibility_overall.pdf",
        paper_overall,
        baseline_q,
        baseline_tq,
    )
    draw_candidate_difficulty_plot(
        data_dir / "candidate_difficulty_em_plot.png",
        baseline_q_difficulty,
        baseline_tq_difficulty,
        candidate_q_difficulty,
        candidate_tq_difficulty,
        "exact_match",
        "Candidate by Difficulty: EM",
        "Exact Match",
    )
    draw_candidate_difficulty_plot(
        data_dir / "candidate_difficulty_f1_plot.png",
        baseline_q_difficulty,
        baseline_tq_difficulty,
        candidate_q_difficulty,
        candidate_tq_difficulty,
        "f1",
        "Candidate by Difficulty: F1 Score",
        "F1 Score",
    )
    logger.info(f"Wrote final report and presentation visuals to {data_dir}")
