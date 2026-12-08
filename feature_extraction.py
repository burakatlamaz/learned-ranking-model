import json
import os
import re
import argparse
from typing import Any, Dict
import numpy as np


def extract_feature(plan: Dict) -> Any:
    # TODO implement feature extraction logic here
    # DEMO Implementation: return the depth of the plan
    op_names = {
        # "Hash": 0,              # does not vary
        "Hash Join": 0,
        "Index Nested Loop": 0,
        "Index Only Scan": 0,
        "Index Scan": 0,
        "Materialize": 0,
        "Merge Join": 0,
        "Nested Loop": 0,
        "Seq Scan": 0,
        # "Bitmap Heap Scan": 0,  # constant
        # "Bitmap Index Scan": 0, # constant
        # "Simple Aggregate": 0,  # does not vary
        "Sort": 0
    }

    est_params = {
        "est_card_count": 0,
        "est_card_sum": 0,
        "est_card_max": 0,
        "est_loops_sum": 0,
        "est_loops_max": 0,
        "est_width_sum": 0,
        "est_width_max": 0,
        "est_children_card_sum": 0,
        "est_children_card_max": 0,
        "est_cost_sum": 0,
        "est_cost_max": 0,
        "est_scan_cost_sum": 0,
        "est_join_cost_sum": 0,
    }

    def compute_depth(node: Dict) -> int:
        if 'children' not in node or not node['children']:
            return 1
        return 1 + max(compute_depth(child) for child in node['children'])

    def compute_node_count(node: Dict) -> int:
        if 'children' not in node or not node['children']:
            return 1
        return 1 + sum(compute_node_count(child) for child in node['children'])

    def compute_op_counts(node: Dict) -> None:
        op = node["plan_parameters"]["op_name"]
        if op in op_names.keys():
            op_names[op] += 1
        for child in node.get("children", []):
            compute_op_counts(child)

    def compute_est_child_params(node: Dict) -> None:
        plan_param = node["plan_parameters"]

        est_params["est_card_count"] += 1

        est_params["est_card_sum"] += plan_param["est_card"]
        est_params["est_loops_sum"] += plan_param["est_loops"]

        est_params["est_card_max"] = max(plan_param["est_card"], est_params["est_card_max"])
        est_params["est_loops_max"] = max(plan_param["est_loops"], est_params["est_loops_max"])

        est_params["est_width_sum"] += plan_param["est_width"]
        est_params["est_width_max"] = max(plan_param["est_width"], est_params["est_width_max"])

        est_children_card = plan_param.get("est_children_card", 0)
        est_params["est_children_card_sum"] += est_children_card
        est_params["est_children_card_max"] = max(est_children_card, est_params["est_children_card_max"])

        # est_card * est_loops = total rows processed
        est_cost = plan_param["est_card"] * plan_param["est_loops"]
        est_params["est_cost_sum"] += est_cost
        est_params["est_cost_max"] = max(est_cost, est_params["est_cost_max"])
        
        op = plan_param["op_name"]
        if "Scan" in op:
            est_params["est_scan_cost_sum"] += est_cost
        elif "Join" in op or "Loop" in op:
            est_params["est_join_cost_sum"] += est_cost

        for child in node.get("children", []):
            compute_est_child_params(child)

    features = []

    # depth and node count
    features.append(compute_depth(plan))
    features.append(compute_node_count(plan))

    # operation counts
    compute_op_counts(plan)
    for op in op_names.keys():
        features.append(op_names[op])

    node_count = features[1] if features[1] > 0 else 1

    # join type ratios
    features.append(op_names["Seq Scan"] / node_count)  # seq_scan_ratio
    features.append((op_names["Index Scan"] + op_names["Index Only Scan"]) / node_count)  # index_scan_ratio
    features.append(op_names["Hash Join"] / node_count)  # hash_join_ratio
    features.append(op_names["Merge Join"] / node_count)  # merge_join_ratio
    features.append((op_names["Nested Loop"] + op_names["Index Nested Loop"]) / node_count)  # nested_loop_ratio

    # EST
    compute_est_child_params(plan)
    
    # est_card: sum + max
    features.append(np.log1p(est_params["est_card_sum"]))
    features.append(np.log1p(est_params["est_card_max"]))

    # est_loops: sum + max
    features.append(np.log1p(est_params["est_loops_sum"]))
    features.append(np.log1p(est_params["est_loops_max"]))

    # est_width: sum + max
    features.append(est_params["est_width_sum"])
    features.append(est_params["est_width_max"])

    # est_children_card: sum + max
    features.append(np.log1p(est_params["est_children_card_sum"]))
    features.append(np.log1p(est_params["est_children_card_max"]))

    # est_cost sum + max
    features.append(np.log1p(est_params["est_cost_sum"]))
    features.append(np.log1p(est_params["est_cost_max"]))
    
    features.append(np.log1p(est_params["est_scan_cost_sum"]))
    features.append(np.log1p(est_params["est_join_cost_sum"]))

    # other features,
    # features.append(plan["num_tables"])
    # features.append(plan["num_filters"])

    return features


def extract_features(file_path: str):
    """
    Extracts features and labels from the provided JSON file.

    Parameters:
        file_path (str): Path to the input JSON file.
        estimated_regex (re.Pattern): Regular expression to match and extract estimated values.

    Returns:
        tuple: A tuple containing a list of feature vectors and corresponding labels.
    """
    with open(file_path, 'r') as file:
        json_data = json.load(file)

    plans = json_data['parsed_plans']

    feature_vectors = []

    for plan in plans:
        # extract label
        label = plan.get("plan_runtime_ms")

        # if label is none (timeout during execution), we skip this entry
        if label is None:
            continue

        # extract query identifier (to map this plan to the corresponding query)
        sql = plan.pop("sql")

        # extract feature information
        features = extract_feature(plan)

        feature_vectors.append({
            'sql': sql,
            'features': features,
            'label': label
        })

    return feature_vectors


def save_data(file_path, data):
    """
    Saves data to the specified file path in JSON format.

    Parameters:
        file_path (str): Path to save the output file.
        data (list): Data to be saved.

    Returns:
        None
    """

    # make sure the output path exists
    dir_name = os.path.dirname(file_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    with open(file_path, 'w') as file:
        json.dump(data, file)


def main():
    parser = argparse.ArgumentParser(description="Extract features from the provided JSON file.")
    parser.add_argument("--file_path", type=str, help="Path to the input workload JSON file.", required=True)
    parser.add_argument("--output_path", type=str, help="Path to the output features JSON file", required=True)
    args = parser.parse_args()

    feature_vectors = extract_features(args.file_path)

    save_data(args.output_path, feature_vectors)

    print("Feature vectors saved successfully!")


if __name__ == "__main__":
    main()
