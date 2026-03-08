import argparse
import collections
import json
import logging
from json import JSONDecodeError

import tqdm

from steps.helpers import get_responses_dir, get_results_dir, get_instances_dir

logger = logging.getLogger(__name__)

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

    response_paths = list(sorted(responses_dir.glob("*.json")))
    for response_path in tqdm.tqdm(response_paths, desc=f"{args.exp_name} - evaluate"):
        with open(response_path, "r", encoding="utf-8") as file:
            response = json.load(file)

        instance_dir = instances_dir / response_path.name[:-5]
        with open(instance_dir / "column_types.json", "r", encoding="utf-8") as file:
            column_types = json.load(file)

        # extract response text
        try:
            response_text = response["choices"][0]["message"]["content"]
            if not response_text or response_text.strip() == "":
                raise ValueError("Empty response content")
        except (KeyError, IndexError, ValueError) as e:
            logger.error(f"count failed request as incorrect: {e}")
            errors["request_failed"] += 1
            # consider all columns that have a ground truth as predicted incorrectly
            for column_type in column_types:
                if column_type is not None:
                    count_acc["incorrect"] += 1
            continue

        # parse response text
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
            continue

        if len(column_types) != len(ground_truth):
            # logger.error(f"incorrect number of columns (true: {len(column_types)}, pred: {len(column_types)})")
            errors["incorrect_num_columns"] += 1

            # insert dummy column types or trim
            if len(column_types) < len(ground_truth):
                column_types += ["not-predicted"] * (len(ground_truth) - len(column_types))
            else:
                column_types = column_types[:len(ground_truth)]

        # compare predicted with true column types
        for true_type, pred_type in zip(ground_truth, column_types):
            if true_type is not None:
                if true_type == pred_type:
                    count_acc["correct"] += 1
                else:
                    count_acc["incorrect"] += 1

    # aggregate scores
    with open(results_dir / "errors.json", "w", encoding="utf-8") as file:
        json.dump(dict(errors), file)

    accuracy = count_acc["correct"] / count_acc.total()
    with open(results_dir / "accuracy.json", "w", encoding="utf-8") as file:
        json.dump(accuracy, file)
