import argparse
import json
import logging
import random

import pandas as pd
import tqdm

from steps.helpers import get_download_dir, get_instances_dir, get_data_dir

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="preprocess",
        description="Preprocess the data to generate instances."
    )
    parser.add_argument("exp_name", help="name of the experiment")
    parser.add_argument("-n", "--num_instances", type=int, help="number of instances to sample")
    parser.add_argument("-c", "--cities", nargs="+", default=["chicago", "la", "sf"], help="city datasets to include")
    parser.add_argument("--min_rows", type=int, default=None,
                        help="minimum number of rows in table_prompt)")
    args = parser.parse_args()

    nameguess_dir = get_data_dir() / "nameguess"
    instances_dir = get_instances_dir(args.exp_name, clear=True)

    # Load entries from selected cities
    table_paths = []
    for city in args.cities:
        with open(nameguess_dir / f"eval_{city}.json", "r", encoding="utf-8") as f:
            entries = json.load(f)
        table_paths.extend(entries)
        logger.info(f"Loaded {len(entries)} entries from {city}")

    if args.num_instances is not None:
        table_paths = random.Random(5693823).sample(table_paths, k=args.num_instances)

    # create instances
    for ix, table_path in enumerate(tqdm.tqdm(table_paths, desc=f"{args.exp_name} - preprocess")):
        instance_dir = instances_dir / f"{ix}"
        instance_dir.mkdir()

        with open(instance_dir / "instance.json", "w", encoding="utf-8") as f:
            json.dump(table_path, f, ensure_ascii=False)

    logger.info(f"Created {len(table_paths)} instances in {instances_dir}")
