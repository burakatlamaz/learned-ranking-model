import argparse
import json
import logging

import tqdm
from steps.helpers import get_instances_dir, get_requests_dir, get_responses_dir

logger = logging.getLogger(__name__)

# Got from Paper -> Methods -> Prediction
FEW_SHOT_TABLE = "column names : c_name, pCd, dt\nrow 1 : John Smith, P001, 2021-01-01\n"
FEW_SHOT_QUERY = "As abbreviations of column names from a table, c_name | pCd | dt stand for"
FEW_SHOT_ANSWER = "Customer Name | Product Code | Date"

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="prepare_requests",
        description="Prepare the API requests."
    )
    parser.add_argument(
        "exp_name",
        help="name of the experiment"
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
        help="exclude table context (query only, no table_prompt)"
    )
    parser.add_argument(
        "--pattern_exp",
        type=str,
        default=None,
        help="experiment name where Round 1 candidate responses are stored"
    )
    args = parser.parse_args()

    instances_dir = get_instances_dir(args.exp_name)
    requests_dir = get_requests_dir(args.exp_name, clear=True)

    pattern_responses_dir = None
    if args.pattern_exp is not None:
        pattern_responses_dir = get_responses_dir(args.pattern_exp)
        logger.info(f"Using pattern responses from: {pattern_responses_dir}")

    instance_paths = list(sorted(instances_dir.glob("*/")))
    for instance_path in tqdm.tqdm(instance_paths, desc=f"{args.exp_name} - prepare requests"):
        with open(instance_path / "instance.json", "r", encoding="utf-8") as f:
            instance = json.load(f)

        pattern_info = ""
        if pattern_responses_dir is not None:
            pattern_path = pattern_responses_dir / f"{instance_path.name}.json"
            if pattern_path.exists():
                with open(pattern_path, "r", encoding="utf-8") as f:
                    pattern_response = json.load(f)
                try:
                    detected_pattern = pattern_response["choices"][0]["message"]["content"].strip()
                    if detected_pattern:
                        pattern_info = "Candidate options:\n" + detected_pattern
                except (KeyError, IndexError):
                    pass

        user_content = instance["query"] if args.no_context else instance["table_prompt"] + "\n" + instance["query"]
        if pattern_info:
            user_content += "\n\n" + pattern_info

        if args.pattern_exp is None:
            system_content = "Expand the abbreviated column names to their full names. Return the answers separated by |."
        else:
            system_content = (
                "Expand the abbreviated column names to their full names. "
                "Candidate options may help, but you may ignore them if they will direct to wrong putput. "
                "Return only the full names separated by |."
                if args.no_context else
                "Expand the abbreviated column names to their full names using the table rows as the main evidence. "
                "Candidate options may help, but you may ignore them if they do not match the table. "
                "Return only the full names separated by |."
            )

        request = {
            "messages": [
                {
                    "role": "system",
                    "content": system_content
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
                    "content": user_content
                }
            ],
            "model": "gpt-5-mini-2025-08-07",
            "max_completion_tokens": args.max_completion_tokens,
            "reasoning_effort": args.reasoning_effort
        }

        request_path = requests_dir / f"{instance_path.name}.json"
        with open(request_path, "w", encoding="utf-8") as file:
            json.dump(request, file)
