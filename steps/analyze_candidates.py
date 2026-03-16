import argparse
import json
import logging

import tqdm

from steps.candidate_utils import use_candidate_generation
from steps.helpers import get_instances_dir, get_responses_dir, get_results_dir
from steps.metric import normalize_answer

logger = logging.getLogger(__name__)


def split_predictions(text: str) -> list[str]:
    return [part.strip() for part in text.split("|")]


def is_correct(prediction: str, ground_truth: str) -> bool:
    pred_variants = normalize_answer(prediction)
    true_variants = normalize_answer(ground_truth)
    return any(pred == true for pred in pred_variants for true in true_variants)


if __name__ == "__main__":
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="analyze_candidates",
        description="Analyze how candidate augmentation changes predictions."
    )
    parser.add_argument(
        "exp_name",
        help="name of the analysis output directory"
    )
    parser.add_argument(
        "--baseline_exp",
        required=True,
        help="baseline experiment name"
    )
    parser.add_argument(
        "--candidate_exp",
        required=True,
        help="candidate-augmented experiment name"
    )
    args = parser.parse_args()

    instances_dir = get_instances_dir(args.baseline_exp)
    baseline_responses_dir = get_responses_dir(args.baseline_exp)
    candidate_responses_dir = get_responses_dir(args.candidate_exp)
    results_dir = get_results_dir(args.exp_name, clear=True)

    analysis = {
        "instances_total": 0,
        "instances_with_candidate_columns": 0,
        "candidate_columns_total": 0,
        "candidate_columns_baseline_correct": 0,
        "candidate_columns_baseline_incorrect": 0,
        "candidate_columns_changed": 0,
        "candidate_columns_improved": 0,
        "candidate_columns_worsened": 0,
        "candidate_columns_unchanged_correct": 0,
        "candidate_columns_unchanged_incorrect": 0,
    }

    instance_paths = sorted(instances_dir.glob("*/instance.json"))
    for instance_path in tqdm.tqdm(instance_paths, desc=f"{args.exp_name} - analyze"):
        analysis["instances_total"] += 1

        with open(instance_path, "r", encoding="utf-8") as file:
            instance = json.load(file)

        response_name = f"{instance_path.parent.name}.json"
        baseline_path = baseline_responses_dir / response_name
        candidate_path = candidate_responses_dir / response_name

        if not baseline_path.exists() or not candidate_path.exists():
            logger.warning(f"Skipping {response_name}: missing baseline or candidate response")
            continue

        with open(baseline_path, "r", encoding="utf-8") as file:
            baseline_response = json.load(file)
        with open(candidate_path, "r", encoding="utf-8") as file:
            candidate_response = json.load(file)

        try:
            baseline_predictions = split_predictions(baseline_response["choices"][0]["message"]["content"])
            candidate_predictions = split_predictions(candidate_response["choices"][0]["message"]["content"])
        except (TypeError, KeyError, IndexError) as exc:
            logger.warning(f"Skipping {response_name}: malformed response ({exc})")
            continue

        num_columns = len(instance["technical_name"])
        if len(baseline_predictions) < num_columns:
            baseline_predictions += ["not-predicted"] * (num_columns - len(baseline_predictions))
        else:
            baseline_predictions = baseline_predictions[:num_columns]

        if len(candidate_predictions) < num_columns:
            candidate_predictions += ["not-predicted"] * (num_columns - len(candidate_predictions))
        else:
            candidate_predictions = candidate_predictions[:num_columns]

        has_candidate_column = False
        for column_name, ground_truth, baseline_pred, candidate_pred in zip(
            instance["technical_name"],
            instance["gt_label"],
            baseline_predictions,
            candidate_predictions,
        ):
            if ground_truth is None:
                continue
            if not use_candidate_generation(column_name):
                continue

            has_candidate_column = True
            analysis["candidate_columns_total"] += 1

            baseline_ok = is_correct(baseline_pred, ground_truth)
            candidate_ok = is_correct(candidate_pred, ground_truth)

            if baseline_ok:
                analysis["candidate_columns_baseline_correct"] += 1
            else:
                analysis["candidate_columns_baseline_incorrect"] += 1

            if baseline_pred != candidate_pred:
                analysis["candidate_columns_changed"] += 1
                if not baseline_ok and candidate_ok:
                    analysis["candidate_columns_improved"] += 1
                elif baseline_ok and not candidate_ok:
                    analysis["candidate_columns_worsened"] += 1
            else:
                if baseline_ok:
                    analysis["candidate_columns_unchanged_correct"] += 1
                else:
                    analysis["candidate_columns_unchanged_incorrect"] += 1

        if has_candidate_column:
            analysis["instances_with_candidate_columns"] += 1

    total_candidate_columns = analysis["candidate_columns_total"]
    baseline_correct = analysis["candidate_columns_baseline_correct"]
    baseline_incorrect = analysis["candidate_columns_baseline_incorrect"]
    changed = analysis["candidate_columns_changed"]

    summary = {
        **analysis,
        "candidate_columns_baseline_accuracy": (
            baseline_correct / total_candidate_columns if total_candidate_columns else 0.0
        ),
        "candidate_columns_baseline_error_rate": (
            baseline_incorrect / total_candidate_columns if total_candidate_columns else 0.0
        ),
        "candidate_columns_change_rate": (
            changed / total_candidate_columns if total_candidate_columns else 0.0
        ),
        "change_precision": (
            analysis["candidate_columns_improved"] / changed if changed else 0.0
        ),
        "change_harm_rate": (
            analysis["candidate_columns_worsened"] / changed if changed else 0.0
        ),
        "net_gain": analysis["candidate_columns_improved"] - analysis["candidate_columns_worsened"],
    }

    with open(results_dir / "candidate_analysis.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    logger.info(f"Candidate-selected columns: {summary['candidate_columns_total']}")
    logger.info(
        "Baseline on candidate columns - correct: %s incorrect: %s accuracy: %.4f",
        summary["candidate_columns_baseline_correct"],
        summary["candidate_columns_baseline_incorrect"],
        summary["candidate_columns_baseline_accuracy"],
    )
    logger.info(
        "Candidate run changed %s columns (rate %.4f)",
        summary["candidate_columns_changed"],
        summary["candidate_columns_change_rate"],
    )
    logger.info(
        "Improved: %s Worsened: %s Net gain: %s",
        summary["candidate_columns_improved"],
        summary["candidate_columns_worsened"],
        summary["net_gain"],
    )
