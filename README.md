# AIDM 2025 - LLMs for Data Engineering

This is the template repository for the *LLMs for Data Engineering* part of the AIDM seminar. You will explore how LLMs
can solve classical data engineering tasks. Each student reproduces one approach from existing literature and extends it
with their own ideas.

## Submission

**As part of the grading, we will inspect the code to check that you have reproduced the results and implemented your
approach. Please explain in 2-3 sentences where in the repository we can find the code for the reproducibility study and
your own approach:**

The reproducibility study is implemented in `steps/preprocess.py`, `steps/prepare_requests.py`,
`steps/execute_requests.py`, and `steps/evaluate.py`. The final reproducibility experiments are run in
`reproduce.sh` under the `nameguess_with_context_promptfix` and `nameguess_no_context_promptfix` names.

My own approach is implemented in `steps/prepare_request_pattern.py` and the candidate-aware branch of
`steps/prepare_requests.py`. The final candidate experiments are run in `reproduce.sh` under the
`nameguess_with_context_candidates_promptfix` and `nameguess_no_context_candidates_promptfix` names.

## Setup

Make sure you have **[Python 3.13](https://www.python.org)** installed.

Create a virtual environment, activate it, install the dependencies, and add the project to the Python path:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=${PYTHONPATH}:./
```

Alternatively, you can use [uv](https://docs.astral.sh/uv/getting-started/installation/) to manage Python versions:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
export PYTHONPATH=${PYTHONPATH}:./
```

To run the experiments, execute:

```bash
bash reproduce.sh
```

If you use Windows, we recommend using
the [Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/install).

## Suggested Procedure

This template repository is filled with a basic evaluation of the column type annotation task to get you up to speed.

The code is organized along the data pipeline described below. Each step is a parameterized Python script. To conduct
multiple experiments with different configurations, steps 2-5 have an `exp_name` parameter to identify individual
experiments.

### 1. Download the Dataset

The first step is to download the original dataset implemented in `steps/download.py`. The output of this step is placed
in `data/download/`. In case you are unable to automate this step fully, you should document how to obtain the necessary
data and where to place it.

### 2. Preprocess the Dataset

The second step is to preprocess the original dataset to generate evaluation instances. It is implemented in
`steps/preprocess.py`. The output of this step is placed in `data/<exp-name>/instances/`and consists of sequentially
numbered directories, one for each instance. Since the concrete shape of an instance depends on the nature of the task,
you are free to decide on how to best store each instance.

You may also use this step to filter the original dataset, for example to focus on particular instances such as fully
numerical or single-column tables.

### 3. Prepare API Requests

The third step is to transform the instances into prompts for the LLM. It is implemented in `steps/prepare_requests.py`.
The output of this step must be valid [OpenAI API requests](https://platform.openai.com/docs/guides/gpt) saved as
sequentially numbered JSON files in
`data/<exp-name>/requests`.

This step is also where you may experiment with different prompting and linearization techniques. Note that we restrict
the models you can access to `gpt-5-mini-2025-08-07`.

### 4. Execute API Requests

The fourth step is to execute the API requests. This step is already implemented in `steps/execute_requests.py`. You
must **add your secret username in line 20 of the script**. The resulting responses are placed in
`data/<exp-name>/responses`. We use an API proxy to manage your monthly token usage. Please contact us if you have used
up your monthly token budget.

### 5. Quantitative Evaluation

The final step is to evaluate the API responses. It is implemented in `steps/evaluate.py`, and the output is placed in
`data/<exp-name>/results`. Here, you should automatically compute the metrics we specify for each paper and create
visualizations using libraries such as matplotlib, seaborn, or plotnine. You may also use additional scripts (e.g.,
`steps/plot.py`) to aggregate results from multiple experiments in a single plot. Include the result table as requested
for the reproducibility study in the written report. For the presentation, you should also show plots that demonstrate
how your approach performs compared to the original paper. To make your results more tangible, it can make sense to show
individual examples (e.g., for failure cases) in addition to the quantitative results.
