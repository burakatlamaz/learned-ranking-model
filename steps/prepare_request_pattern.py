import argparse
import json
import logging
import re

import tqdm

from steps.helpers import get_instances_dir, get_requests_dir

logger = logging.getLogger(__name__)


def use_candidate_generation(column_name: str) -> bool:
    parts = [p for p in re.split(r"[_\W]+", column_name.lower()) if p]
    if not parts:
        return False

    compact_len = len("".join(parts))
    short_parts = sum(len(p) <= 2 for p in parts)

    return compact_len <= 4 or short_parts >= max(1, len(parts) - 1)


if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="prepare_requests_pattern",
        description="Prepare the API requests."
    )
    parser.add_argument(
        "exp_name",
        help="name of the experiment"
    )
    parser.add_argument(
        "--source_exp",
        type=str,
        default=None,
        help="experiment name where instances are stored (defaults to exp_name)"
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
    args = parser.parse_args()

    instances_dir = get_instances_dir(args.source_exp if args.source_exp else args.exp_name)
    requests_dir = get_requests_dir(args.exp_name, clear=True)

    instance_paths = list(sorted(instances_dir.glob("*/")))
    for instance_path in tqdm.tqdm(instance_paths, desc=f"{args.exp_name} - prepare requests"):
        with open(instance_path / "instance.json", "r", encoding="utf-8") as f:
            instance = json.load(f)

        selected_names = [
            column_name
            for column_name in instance["technical_name"]
            if use_candidate_generation(column_name)
        ]

        if not selected_names:
            continue

        request = {
            "messages": [
                {
                    "role": "system",
                    "content": "For each abbreviated column name, suggest up to two plausible full expansions. "
                               "Return all items in the same order, separated by |, using this format: "
                               "<abbreviation> -> <candidate 1> ; <candidate 2>. "
                               "If there is only one strong candidate, return only one. "
                               "Do not add explanations."
                },
                {
                    "role": "user",
                    "content": f"Column names: {' | '.join(selected_names)}"
                }
            ],
            "model": "gpt-5-mini-2025-08-07",
            "max_completion_tokens": args.max_completion_tokens,
            "reasoning_effort": args.reasoning_effort
        }

        request_path = requests_dir / f"{instance_path.name}.json"
        with open(request_path, "w", encoding="utf-8") as file:
            json.dump(request, file)
