import argparse
import json
import logging
import random

import pandas as pd
import tqdm

from steps.helpers import get_download_dir, get_instances_dir

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="preprocess",
        description="Preprocess the data to generate instances."
    )
    parser.add_argument("exp_name", help="name of the experiment")
    parser.add_argument("-n", "--num_instances", type=int, help="number of instances to sample")
    parser.add_argument("-r", "--trim_rows", type=int, help="trim the number of rows")
    args = parser.parse_args()

    download_dir = get_download_dir()
    instances_dir = get_instances_dir(args.exp_name, clear=True)

    # load column types
    ground_truth = pd.read_csv(download_dir / "dbpedia_gt.csv", index_col=0)
    labels = pd.read_csv(download_dir / "dbpedia_labels.csv", index_col=0)
    all_column_types = list(sorted(set(labels["annotation_label"].to_list())))
    with open(instances_dir / "all_column_types.json", "w", encoding="utf-8") as file:
        json.dump(all_column_types, file)

    # load tables
    table_paths = list(sorted(download_dir.joinpath("tables").glob("*.csv")))
    if args.num_instances is not None:
        table_paths = random.Random(5693823).sample(table_paths, k=args.num_instances)

    # create instances
    for ix, table_path in enumerate(tqdm.tqdm(table_paths, desc=f"{args.exp_name} - preprocess")):
        instance_dir = instances_dir / f"{ix}"
        instance_dir.mkdir()

        df = pd.read_csv(table_path, index_col=0)
        if args.trim_rows is not None:
            df = df.head(args.trim_rows)
        df.to_csv(instance_dir / "table.csv", index=False)

        # get column type for each column
        column_types = []
        for col_ix, column in enumerate(df.columns.to_list()):
            ground_truth_rows = ground_truth.loc[(ground_truth["table_id"] == f"{table_path.name[:-4]}_dbpedia") & (
                    ground_truth["target_column"] == col_ix)]
            if len(ground_truth_rows) == 0:
                column_types.append(None)  # column type is not specified
            else:
                column_types.append(ground_truth_rows.iloc[0]["annotation_label"])

        with open(instance_dir / "column_types.json", "w", encoding="utf-8") as file:
            json.dump(column_types, file)
