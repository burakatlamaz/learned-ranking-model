import logging
import os
import pathlib
import shutil

logger = logging.getLogger(__name__)


def _prepare_directory(exp_name: str | None, dir_name: str, clear: bool) -> pathlib.Path:
    path = get_data_dir()
    if exp_name is None:
        path = path / dir_name
    else:
        path = path / "experiments" / exp_name / dir_name
    if path.is_dir() and clear:
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    return path


def get_data_dir() -> pathlib.Path:
    """Data directory.

    This path is the same for all experiments.

    Returns:
        A pathlib.Path to the directory.
    """
    path = pathlib.Path(os.path.dirname(__file__)).joinpath("../data/").resolve()
    os.makedirs(path, exist_ok=True)
    return path


def get_download_dir(clear: bool = False) -> pathlib.Path:
    """Directory in which to place the **downloaded data**.

    This path is the same for all experiments.

    Args:
        clear: Whether to clear the directory.

    Returns:
        A pathlib.Path to the directory.
    """
    return _prepare_directory(None, "download", clear)


def get_instances_dir(exp_name: str, clear: bool = False) -> pathlib.Path:
    """Directory in which to place the **preprocessed instances**.

    Args:
        exp_name: The name of the current experiment.
        clear: Whether to clear the directory.

    Returns:
        A pathlib.Path to the directory.
    """
    return _prepare_directory(exp_name, "instances", clear)


def get_requests_dir(exp_name: str, clear: bool = False) -> pathlib.Path:
    """Directory in which to place the **requests**.

    Args:
        exp_name: The name of the current experiment.
        clear: Whether to clear the directory.

    Returns:
        A pathlib.Path to the directory.
    """
    return _prepare_directory(exp_name, "requests", clear)


def get_responses_dir(exp_name: str, clear: bool = False) -> pathlib.Path:
    """Directory in which to place the **responses**.

    Args:
        exp_name: The name of the current experiment.
        clear: Whether to clear the directory.

    Returns:
        A pathlib.Path to the directory.
    """
    return _prepare_directory(exp_name, "responses", clear)


def get_results_dir(exp_name: str, clear: bool = False) -> pathlib.Path:
    """Directory in which to place the **results**.

    Args:
        exp_name: The name of the current experiment.
        clear: Whether to clear the directory.

    Returns:
        A pathlib.Path to the directory.
    """
    return _prepare_directory(exp_name, "results", clear)
