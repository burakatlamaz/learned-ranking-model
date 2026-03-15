import argparse
import json
import logging
import re

import tqdm

from steps.helpers import get_instances_dir, get_requests_dir, get_responses_dir

logger = logging.getLogger(__name__)

FEW_SHOT_QUERY = "As abbreviations of column names from a table, c_name | pCd | dt stand for"
FEW_SHOT_ANSWER = "Customer Name | Product Code | Date"


def split_predictions(text: str) -> list[str]:
    return [p.strip() for p in text.split("|")]


def is_ambiguous(column_name: str, prediction: str) -> bool:
    parts = [p for p in re.split(r"[_\W]+", column_name.lower()) if p]
    if not parts:
        return False

    compact_len = len("".join(parts))
    short_parts = sum(len(p) <= 2 for p in parts)
    pred_words = len([w for w in prediction.split() if w])

    all_short = short_parts == len(parts)
    mostly_short = short_parts >= max(1, len(parts) - 1)

    return (
        (compact_len <= 4 or all_short or (compact_len <= 5 and mostly_short))
        and pred_words <= 2
    )


if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="prepare_refine_request",
        description="Prepare the second-pass refinement requests."
    )
    parser.add_argument(
        "exp_name",
        help="name of the refinement experiment"
    )
    parser.add_argument(
        "--source_exp",
        required=True,
        type=str,
        help="baseline experiment name"
    )
    parser.add_argument(
        "-t", "--max_completion_tokens",
        required=True,
        type=int,
        help="maximum number of tokens to generate"
    )
    parser.add_argument(
        "-r", "--reasoning_effort",
        required=True,
        type=str,
        help="reasoning effort (minimal, low, medium, high)"
    )
    parser.add_argument(
        "--no_context",
        action="store_true",
        help="exclude table context from refinement requests"
    )
    args = parser.parse_args()

    source_instances_dir = get_instances_dir(args.source_exp)
    source_responses_dir = get_responses_dir(args.source_exp)

    refine_instances_dir = get_instances_dir(args.exp_name, clear=True)
    refine_requests_dir = get_requests_dir(args.exp_name, clear=True)

    created = 0
    instance_paths = list(sorted(source_instances_dir.glob("*/")))
    for instance_path in tqdm.tqdm(instance_paths, desc=f"{args.exp_name} - prepare requests"):
        with open(instance_path / "instance.json", "r", encoding="utf-8") as f:
            instance = json.load(f)

        response_path = source_responses_dir / f"{instance_path.name}.json"
        if not response_path.exists():
            continue

        with open(response_path, "r", encoding="utf-8") as f:
            response = json.load(f)

        try:
            response_text = response["choices"][0]["message"]["content"]
            if not response_text or response_text.strip() == "":
                raise ValueError("Empty response content")
        except (TypeError, KeyError, IndexError, ValueError):
            continue

        predictions = split_predictions(response_text)
        if len(predictions) < len(instance["technical_name"]):
            predictions += ["not-predicted"] * (len(instance["technical_name"]) - len(predictions))
        else:
            predictions = predictions[:len(instance["technical_name"])]

        refine_ixs = []
        refine_abbrs = []
        refine_preds = []
        for ix, (column_name, prediction, true_type) in enumerate(zip(instance["technical_name"], predictions, instance["gt_label"])):
            if true_type is None:
                continue
            if is_ambiguous(column_name, prediction):
                refine_ixs.append(ix)
                refine_abbrs.append(column_name)
                refine_preds.append(prediction)

        if len(refine_ixs) == 0:
            continue
        if len(refine_ixs) > 3:
            continue

        query = (
            "As abbreviations of column names from a table, "
            + " | ".join(refine_abbrs)
            + " stand for"
        )

        initial_guess = "\n".join(
            f"{abbr} -> {pred}"
            for abbr, pred in zip(refine_abbrs, refine_preds)
        )

        user_parts = []
        if not args.no_context:
            user_parts.append(instance["table_prompt"])
        user_parts.append("Initial guesses:\n" + initial_guess)
        user_parts.append("Revise only these abbreviations if the initial guesses look wrong.")
        user_parts.append(query)

        request = {
            "messages": [
                {
                    "role": "system",
                    "content": "Refine only the listed ambiguous abbreviations. "
                               "Start from the initial guesses. "
                               "If table rows are provided, use them as the main evidence. "
                               "Change a guess only if there is a clearly better expansion. "
                               "Return only the final names for the listed abbreviations separated by |."
                },
                {
                    "role": "user",
                    "content": FEW_SHOT_QUERY
                },
                {
                    "role": "assistant",
                    "content": FEW_SHOT_ANSWER
                },
                {
                    "role": "user",
                    "content": "\n\n".join(user_parts)
                }
            ],
            "model": "gpt-5-mini-2025-08-07",
            "max_completion_tokens": args.max_completion_tokens,
            "reasoning_effort": args.reasoning_effort
        }

        refine_instance_dir = refine_instances_dir / instance_path.name
        refine_instance_dir.mkdir()

        with open(refine_instance_dir / "instance.json", "w", encoding="utf-8") as f:
            json.dump({
                "source_instance_name": instance_path.name,
                "refine_ixs": refine_ixs,
                "refine_abbrs": refine_abbrs,
                "refine_preds": refine_preds,
            }, f, ensure_ascii=False)

        request_path = refine_requests_dir / f"{instance_path.name}.json"
        with open(request_path, "w", encoding="utf-8") as f:
            json.dump(request, f)

        created += 1

    logger.info(f"Created {created} refinement requests in {refine_requests_dir}")
