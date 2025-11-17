#!/bin/bash

set -e

export PYTHONPATH=${PYTHONPATH}:./

python steps/download.py

python steps/preprocess.py "3_rows" --num_instances 10 --trim_rows 3
python steps/prepare_requests.py "3_rows" --max_completion_tokens 1000 --reasoning_effort "low"
python steps/execute_requests.py "3_rows"
python steps/evaluate.py "3_rows"

python steps/preprocess.py "10_rows" --num_instances 10 --trim_rows 10
python steps/prepare_requests.py "10_rows" --max_completion_tokens 1000 --reasoning_effort "low"
python steps/execute_requests.py "10_rows"
python steps/evaluate.py "10_rows"

python steps/plot.py