import argparse
import json
import logging
import shutil

import tqdm

from steps.helpers import get_instances_dir, get_responses_dir

logger = logging.getLogger(__name__)


def split_predictions(text: str) -> list[str]:
    return [p.strip() for p in text.split("|")]


if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="merge_refine_responses",
        description="Merge the second-pass refinement responses."
    )
    parser.add_argument(
        "exp_name",
        help="name of the final merged experiment"
    )
    parser.add_argument(
        "--source_exp",
        required=True,
        type=str,
        help="baseline experiment name"
    )
    parser.add_argument(
        "--refine_exp",
        required=True,
        type=str,
        help="refinement experiment name"
    )
    args = parser.parse_args()

    source_instances_dir = get_instances_dir(args.source_exp)
    source_responses_dir = get_responses_dir(args.source_exp)

    refine_instances_dir = get_instances_dir(args.refine_exp)
    refine_responses_dir = get_responses_dir(args.refine_exp)

    final_instances_dir = get_instances_dir(args.exp_name, clear=True)
    final_responses_dir = get_responses_dir(args.exp_name, clear=True)

    for instance_path in sorted(source_instances_dir.glob("*/")):
        shutil.copytree(instance_path, final_instances_dir / instance_path.name)

    response_paths = list(sorted(source_responses_dir.glob("*.json")))
    for response_path in tqdm.tqdm(response_paths, desc=f"{args.exp_name} - merge responses"):
        with open(response_path, "r", encoding="utf-8") as f:
            baseline_response = json.load(f)

        final_response = baseline_response

        instance_path = source_instances_dir / response_path.stem / "instance.json"
        with open(instance_path, "r", encoding="utf-8") as f:
            instance = json.load(f)

        try:
            baseline_text = baseline_response["choices"][0]["message"]["content"]
            merged_predictions = split_predictions(baseline_text)
            if len(merged_predictions) < len(instance["technical_name"]):
                merged_predictions += ["not-predicted"] * (len(instance["technical_name"]) - len(merged_predictions))
            else:
                merged_predictions = merged_predictions[:len(instance["technical_name"])]
        except (TypeError, KeyError, IndexError):
            merged_predictions = None

        refine_instance_path = refine_instances_dir / response_path.stem / "instance.json"
        refine_response_path = refine_responses_dir / response_path.name

        if merged_predictions is not None and refine_instance_path.exists() and refine_response_path.exists():
            with open(refine_instance_path, "r", encoding="utf-8") as f:
                refine_instance = json.load(f)

            with open(refine_response_path, "r", encoding="utf-8") as f:
                refine_response = json.load(f)

            try:
                refine_text = refine_response["choices"][0]["message"]["content"]
                refine_predictions = split_predictions(refine_text)

                if len(refine_predictions) < len(refine_instance["refine_ixs"]):
                    refine_predictions += ["not-predicted"] * (len(refine_instance["refine_ixs"]) - len(refine_predictions))
                else:
                    refine_predictions = refine_predictions[:len(refine_instance["refine_ixs"])]

                for ix, refined_prediction in zip(refine_instance["refine_ixs"], refine_predictions):
                    merged_predictions[ix] = refined_prediction

                final_response["choices"][0]["message"]["content"] = " | ".join(merged_predictions)
            except (TypeError, KeyError, IndexError):
                pass

        response_out_path = final_responses_dir / response_path.name
        with open(response_out_path, "w", encoding="utf-8") as f:
            json.dump(final_response, f)

    logger.info(f"Merged responses written to {final_responses_dir}")
