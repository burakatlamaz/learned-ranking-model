import argparse
import collections
import json
import logging
from json import JSONDecodeError

import tqdm

from steps.helpers import get_responses_dir, get_results_dir, get_instances_dir
from steps.metric import normalize_answer, f1_score

logger = logging.getLogger(__name__)

DIFFICULTY_NAMES = {
    0: "easy",
    1: "medium",
    2: "hard",
    3: "extra_hard",
}


def init_bucket():
    return {"correct": 0, "incorrect": 0, "f1": []}


def update_bucket(bucket, is_correct, f1_value=None):
    if is_correct:
        bucket["correct"] += 1
    else:
        bucket["incorrect"] += 1
    if f1_value is not None:
        bucket["f1"].append(f1_value)


def finalize_bucket(bucket):
    total = bucket["correct"] + bucket["incorrect"]
    return {
        "exact_match": bucket["correct"] / total if total else 0.0,
        "f1": sum(bucket["f1"]) / len(bucket["f1"]) if bucket["f1"] else 0.0,
        "count": total,
    }


def dataset_name_from_partition(table_partition: str) -> str:
    table_partition = table_partition.lower()
    if table_partition.startswith("sf"):
        return "sf"
    if table_partition.startswith("chicago"):
        return "chicago"
    if table_partition.startswith("la"):
        return "la"
    return table_partition

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="evaluate",
        description="Evaluate the API responses."
    )
    parser.add_argument(
        "exp_name",
        help="name of the experiment"
    )
    args = parser.parse_args()

    instances_dir = get_instances_dir(args.exp_name)
    responses_dir = get_responses_dir(args.exp_name)
    results_dir = get_results_dir(args.exp_name, clear=True)

    errors = collections.Counter()
    count_acc = collections.Counter()
    count_f1 = []

    dataset_buckets = {
        "sf": init_bucket(),
        "chicago": init_bucket(),
        "la": init_bucket(),
    }

    difficulty_buckets = {
        "easy": init_bucket(),
        "medium": init_bucket(),
        "hard": init_bucket(),
        "extra_hard": init_bucket(),
    }

    response_paths = list(sorted(responses_dir.glob("*.json")))
    for response_path in tqdm.tqdm(response_paths, desc=f"{args.exp_name} - evaluate"):
        with open(response_path, "r", encoding="utf-8") as file:
            response = json.load(file)

        instance_dir = instances_dir / response_path.name[:-5]
        with open(instance_dir / "instance.json", "r", encoding="utf-8") as file:
            instance = json.load(file)

        # extract response text
        try:
            response_text = response["choices"][0]["message"]["content"]
            if not response_text or response_text.strip() == "":
                raise ValueError("Empty response content")
        except (TypeError, KeyError, IndexError, ValueError) as e:
            logger.error(f"count failed request as incorrect: {e}")
            errors["request_failed"] += 1
            # consider all columns that have a ground truth as predicted incorrectly
            dataset_name = dataset_name_from_partition(instance["table_partition"])
            for true_type, difficulty in zip(instance["gt_label"], instance["difficulty"]):
                if true_type is not None:
                    count_acc["incorrect"] += 1
                    update_bucket(dataset_buckets[dataset_name], False)
                    update_bucket(difficulty_buckets[DIFFICULTY_NAMES[difficulty]], False)
                    continue

        ground_truth = instance["gt_label"]
        column_types = [p.strip() for p in response_text.split("|")]
        """# parse response text
        ground_truth = column_types
        try:
            if response_text.startswith("```json"):
                response_text = response_text[len("```json"):]
            if response_text.endswith("```"):
                response_text = response_text[:-len("```")]
            response_text = response_text.strip()
            column_types = json.loads(response_text)
            assert column_types is not None
            assert isinstance(column_types, list)
        except JSONDecodeError:
            logger.error(f"parsing failed: {response_text}")
            errors["parsing_failed"] += 1

            # consider all columns that have a ground truth as predicted incorrectly
            for column_type in ground_truth:
                if column_type is not None:
                    count_acc["incorrect"] += 1
            continue"""

        if len(column_types) != len(ground_truth):
            # logger.error(f"incorrect number of columns (true: {len(column_types)}, pred: {len(column_types)})")
            errors["incorrect_num_columns"] += 1

            # insert dummy column types or trim
            if len(column_types) < len(ground_truth):
                column_types += ["not-predicted"] * (len(ground_truth) - len(column_types))
            else:
                column_types = column_types[:len(ground_truth)]

        # compare predicted with true column types
        dataset_name = dataset_name_from_partition(instance["table_partition"])

        for true_type, pred_type, difficulty in zip(ground_truth, column_types, instance["difficulty"]):
            if true_type is not None:
                pred_variants = normalize_answer(pred_type)
                true_variants = normalize_answer(true_type)

                is_correct = any(p == t for p in pred_variants for t in true_variants)
                current_f1 = max(f1_score(p, t) for p in pred_variants for t in true_variants)

                if is_correct:
                    count_acc["correct"] += 1
                else:
                    count_acc["incorrect"] += 1

                count_f1.append(current_f1)
                update_bucket(dataset_buckets[dataset_name], is_correct, current_f1)
                update_bucket(difficulty_buckets[DIFFICULTY_NAMES[difficulty]], is_correct, current_f1)
    # aggregate scores
    with open(results_dir / "errors.json", "w", encoding="utf-8") as file:
        json.dump(dict(errors), file)

    exact_match = count_acc["correct"] / count_acc.total()
    f1 = sum(count_f1) / len(count_f1) if count_f1 else 0.0

    with open(results_dir / "accuracy.json", "w", encoding="utf-8") as file:
        json.dump({"exact_match": exact_match, "f1": f1}, file)

    breakdown = {
        "overall": {
            "exact_match": exact_match,
            "f1": f1,
            "count": count_acc.total(),
        },
        "per_dataset": {
            name: finalize_bucket(bucket)
            for name, bucket in dataset_buckets.items()
        },
        "per_difficulty": {
            name: finalize_bucket(bucket)
            for name, bucket in difficulty_buckets.items()
        },
    }

    with open(results_dir / "dataset.json", "w", encoding="utf-8") as file:
        json.dump(breakdown["per_dataset"], file, indent=2)

    with open(results_dir / "difficulty.json", "w", encoding="utf-8") as file:
        json.dump(breakdown["per_difficulty"], file, indent=2)

    logger.info(f"Exact Match: {exact_match:.4f}")
    logger.info(f"F1 Score: {f1:.4f}")
    logger.info(f"Per dataset: {json.dumps(breakdown['per_dataset'])}")
    logger.info(f"Per difficulty: {json.dumps(breakdown['per_difficulty'])}")
