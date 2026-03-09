#!/bin/bash

set -e

export PYTHONPATH=${PYTHONPATH}:./

python steps/download.py

# with table context (paper setting: t' + q)
python steps/preprocess.py "nameguess_with_context" --num_instances 100 --cities chicago la sf
python steps/prepare_requests.py "nameguess_with_context" --max_completion_tokens 2000 --reasoning_effort "low"
python steps/execute_requests.py "nameguess_with_context"
python steps/evaluate.py "nameguess_with_context"

# without table context (paper setting: q only)
python steps/preprocess.py "nameguess_no_context" --num_instances 50 --cities chicago la sf
python steps/prepare_requests.py "nameguess_no_context" --max_completion_tokens 2000 --reasoning_effort "low" --no_context
python steps/execute_requests.py "nameguess_no_context"
python steps/evaluate.py "nameguess_no_context"

: << 'COMMENT'
python steps/preprocess.py "3_rows" --num_instances 10 --trim_rows 3
python steps/prepare_requests.py "3_rows" --max_completion_tokens 2000 --reasoning_effort "low"
python steps/execute_requests.py "3_rows"
python steps/evaluate.py "3_rows"

python steps/preprocess.py "10_rows" --num_instances 10 --trim_rows 10
python steps/prepare_requests.py "10_rows" --max_completion_tokens 2000 --reasoning_effort "low"
python steps/execute_requests.py "10_rows"
python steps/evaluate.py "10_rows""""
COMMENT

python steps/plot.py