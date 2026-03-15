#!/bin/bash

set -e

export PYTHONPATH=${PYTHONPATH}:./

python steps/download.py

# BASELINES
python steps/preprocess.py "nameguess_with_context" --cities chicago la sf
python steps/prepare_requests.py "nameguess_with_context" --max_completion_tokens 2000 --reasoning_effort "low"
python steps/execute_requests.py "nameguess_with_context"
python steps/evaluate.py "nameguess_with_context"

python steps/preprocess.py "nameguess_no_context" --cities chicago la sf
python steps/prepare_requests.py "nameguess_no_context" --max_completion_tokens 2000 --reasoning_effort "low" --no_context
python steps/execute_requests.py "nameguess_no_context"
python steps/evaluate.py "nameguess_no_context"

# FAILED UPGRADE: GLOBAL CANDIDATE AUGMENTATION
python steps/preprocess.py "nameguess_with_context_candidates" --cities chicago la sf
python steps/prepare_request_pattern.py "with_context_candidates_round1" --source_exp "nameguess_with_context_candidates" --max_completion_tokens 1000 --reasoning_effort "low"
python steps/execute_requests.py "with_context_candidates_round1"
python steps/prepare_requests.py "nameguess_with_context_candidates" --pattern_exp "with_context_candidates_round1" --max_completion_tokens 2000 --reasoning_effort "low"
python steps/execute_requests.py "nameguess_with_context_candidates"
python steps/evaluate.py "nameguess_with_context_candidates"

python steps/preprocess.py "nameguess_no_context_candidates" --cities chicago la sf
python steps/prepare_request_pattern.py "no_context_candidates_round1" --source_exp "nameguess_no_context_candidates" --max_completion_tokens 1000 --reasoning_effort "low"
python steps/execute_requests.py "no_context_candidates_round1"
python steps/prepare_requests.py "nameguess_no_context_candidates" --pattern_exp "no_context_candidates_round1" --max_completion_tokens 2000 --reasoning_effort "low" --no_context
python steps/execute_requests.py "nameguess_no_context_candidates"
python steps/evaluate.py "nameguess_no_context_candidates"

# FINAL UPGRADE: SELECTIVE REFINEMENT
python steps/prepare_refine_request.py "with_context_refine_round2" --source_exp "nameguess_with_context" --max_completion_tokens 2000 --reasoning_effort "low"
python steps/execute_requests.py "with_context_refine_round2"
python steps/merge_refine_responses.py "nameguess_with_context_refine" --source_exp "nameguess_with_context" --refine_exp "with_context_refine_round2"
python steps/evaluate.py "nameguess_with_context_refine"

python steps/prepare_refine_request.py "no_context_refine_round2" --source_exp "nameguess_no_context" --max_completion_tokens 1000 --reasoning_effort "low" --no_context
python steps/execute_requests.py "no_context_refine_round2"
python steps/merge_refine_responses.py "nameguess_no_context_refine" --source_exp "nameguess_no_context" --refine_exp "no_context_refine_round2"
python steps/evaluate.py "nameguess_no_context_refine"

python steps/plot.py
