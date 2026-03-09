import re
import string
from collections import Counter

"""This file is obtained from nameguess/src/metric.py"""
"""https://github.com/amazon-science/nameguess/blob/main/src/metric.py"""
"""I only removed self parameter etc"""


def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def replace_underscore_with_space(text):
        return text.replace("_", " ")

    def replace_hyphen_with_space(text):
        return text.replace("-", " ")

    def lower(text):
        return text.lower()

    if "_" in s or "-" in s:
        return white_space_fix(
            remove_articles(
                remove_punc(
                    replace_hyphen_with_space(
                        replace_underscore_with_space(lower(s))
                    )
                )
            )
        )

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def _token_overlap(prediction, ground_truth):
    prediction_tokens = prediction.split()
    ground_truth_tokens = ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    return num_same, prediction_tokens, ground_truth_tokens

def precision_score(prediction, ground_truth):
    """
    len(matched tokens) / len(prediction tokens)

    Parameters
    ----------
    prediction: str
    ground_truth: str

    Returns
    -------
    float
        Range from 0 to 1.
    """
    num_same, prediction_tokens, ground_truth_tokens = _token_overlap(
        prediction, ground_truth
    )
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    return precision


def recall_score(prediction, ground_truth):
    """
    len(matched tokens) / len(ground truth tokens)

    Parameters
    ----------
    prediction: str
    ground_truth: str

    Returns
    -------
    float
        Range from 0 to 1.
    """
    num_same, prediction_tokens, ground_truth_tokens = _token_overlap(
        prediction, ground_truth
    )
    if num_same == 0:
        return 0.0
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return recall

def f1_score(prediction, ground_truth):
    """
    (2 * precision * recall) / (precision + recall)

    Parameters
    ----------
    prediction: str
    ground_truth: str

    Returns
    -------
    float
        Range from 0 to 1.
    """
    precision = precision_score(prediction, ground_truth)
    recall = recall_score(prediction, ground_truth)
    if precision == 0 or recall == 0:
        return 0.0
    f1 = (2 * precision * recall) / (precision + recall)
    return f1