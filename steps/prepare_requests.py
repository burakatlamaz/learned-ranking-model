import argparse
import json
import logging

import pandas as pd
import tqdm

from steps.helpers import get_instances_dir, get_requests_dir

logger = logging.getLogger(__name__)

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
    args = parser.parse_args()

    instances_dir = get_instances_dir(args.exp_name)
    requests_dir = get_requests_dir(args.exp_name, clear=True)

    with open(instances_dir / "all_column_types.json", "r", encoding="utf-8") as file:
        all_column_types = json.load(file)

    instance_paths = list(sorted(instances_dir.glob("*/")))
    for instance_path in tqdm.tqdm(instance_paths, desc=f"{args.exp_name} - prepare requests"):
        df = pd.read_csv(instance_path / "table.csv")

        request = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a data scientist who analyzes tables to assign semantic column types."
                },
                {
                    "role": "user",
                    "content": f"Predict the column types of the following tables. Answer with a JSON list of column types!\n"
                               f"Column types are: {all_column_types}"
                },
                {
                    "role": "user",
                    "content": "col0,col1,col2,col3,col4\n"
                               "ec34a45a-8fd1-11eb-924d-9cd76263cbd0,genus,Zanonia,,\n"
                               "5f0fcc80-8fcc-11eb-924d-9cd76263cbd0,species,angulata,Zanonia,\n"
                               "cfd441e4-8fcc-11eb-924d-9cd76263cbd0,species,bibracteata,Zanonia,"
                },
                {
                    "role": "assistant",
                    "content": "[\"id\", \"rank\", \"name\", \"genus\", \"species\"]"
                },
                {
                    "role": "user",
                    "content": f"{df.to_csv(index=False)}"
                }
            ],
            "model": "gpt-5-mini-2025-08-07",
            "max_completion_tokens": args.max_completion_tokens,
            "reasoning_effort": args.reasoning_effort
        }

        request_path = requests_dir / f"{instance_path.name}.json"
        with open(request_path, "w", encoding="utf-8") as file:
            json.dump(request, file)
