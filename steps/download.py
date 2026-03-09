import argparse
import io
import logging
import os
import zipfile

import requests

from steps.helpers import get_data_dir

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="download",
        description="Download the original dataset from the internet."
    )
    args = parser.parse_args()

    nameguess_dir = get_data_dir() / "nameguess"
    os.makedirs(nameguess_dir, exist_ok=True)

    base_url = "https://raw.githubusercontent.com/amazon-science/nameguess/main/data"
    for city in ["chicago", "la", "sf"]:
        url = f"{base_url}/eval_{city}.json"
        logger.info(f"download {url}")
        response = requests.get(url)
        response.raise_for_status()
        with open(nameguess_dir / f"eval_{city}.json", "wb") as f:
            f.write(response.content)


    """logger.info(f"download and extract {url}")
    response = requests.get(url)
    zip_data = io.BytesIO(response.content)
    with zipfile.ZipFile(zip_data, "r") as zip_ref:
        zip_ref.extractall(download_dir)

    with zipfile.ZipFile(download_dir / "tables.zip", "r") as file:
        file.extractall(path=download_dir)
    os.remove(download_dir / "tables.zip")"""
