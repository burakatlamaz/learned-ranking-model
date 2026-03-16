#!/bin/bash

set -e

export PYTHONPATH=${PYTHONPATH}:./

python steps/download.py

# BASELINES
python steps/preprocess.py "nameguess_with_context_promptfix" --cities chicago la sf
python steps/prepare_requests.py "nameguess_with_context_promptfix" --max_completion_tokens 2000 --reasoning_effort "low"
python steps/execute_requests.py "nameguess_with_context_promptfix"
python steps/evaluate.py "nameguess_with_context_promptfix"

python steps/preprocess.py "nameguess_no_context_promptfix" --cities chicago la sf
python steps/prepare_requests.py "nameguess_no_context_promptfix" --max_completion_tokens 2000 --reasoning_effort "low" --no_context
python steps/execute_requests.py "nameguess_no_context_promptfix"
python steps/evaluate.py "nameguess_no_context_promptfix"

# IMPROVE IDEA: CANDIDATE AUGMENTATION
python steps/preprocess.py "nameguess_with_context_candidates_promptfix" --cities chicago la sf
python steps/prepare_request_pattern.py "with_context_candidates_promptfix_round1" --source_exp "nameguess_with_context_candidates_promptfix" --max_completion_tokens 1000 --reasoning_effort "low"
python steps/execute_requests.py "with_context_candidates_promptfix_round1"
python steps/prepare_requests.py "nameguess_with_context_candidates_promptfix" --pattern_exp "with_context_candidates_promptfix_round1" --max_completion_tokens 2000 --reasoning_effort "low"
python steps/execute_requests.py "nameguess_with_context_candidates_promptfix"
python steps/evaluate.py "nameguess_with_context_candidates_promptfix"
python steps/analyze_candidates.py "analysis_with_context_candidates_promptfix" --baseline_exp "nameguess_with_context_promptfix" --candidate_exp "nameguess_with_context_candidates_promptfix"

python steps/preprocess.py "nameguess_no_context_candidates_promptfix" --cities chicago la sf
python steps/prepare_request_pattern.py "no_context_candidates_promptfix_round1" --source_exp "nameguess_no_context_candidates_promptfix" --max_completion_tokens 1000 --reasoning_effort "low"
python steps/execute_requests.py "no_context_candidates_promptfix_round1"
python steps/prepare_requests.py "nameguess_no_context_candidates_promptfix" --pattern_exp "no_context_candidates_promptfix_round1" --max_completion_tokens 2000 --reasoning_effort "low" --no_context
python steps/execute_requests.py "nameguess_no_context_candidates_promptfix"
python steps/evaluate.py "nameguess_no_context_candidates_promptfix"
python steps/analyze_candidates.py "analysis_no_context_candidates_promptfix" --baseline_exp "nameguess_no_context_promptfix" --candidate_exp "nameguess_no_context_candidates_promptfix"

python steps/plot.py
