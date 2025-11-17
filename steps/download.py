import argparse
import io
import logging
import os
import zipfile

import requests

from steps.helpers import get_download_dir

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="download",
        description="Download the original dataset from the internet."
    )
    args = parser.parse_args()

    url = r"https://zenodo.org/api/records/5706316/files-archive"

    download_dir = get_download_dir(clear=True)

    logger.info(f"download and extract {url}")
    response = requests.get(url)
    zip_data = io.BytesIO(response.content)
    with zipfile.ZipFile(zip_data, "r") as zip_ref:
        zip_ref.extractall(download_dir)

    with zipfile.ZipFile(download_dir / "tables.zip", "r") as file:
        file.extractall(path=download_dir)
    os.remove(download_dir / "tables.zip")
