import os
import zipfile
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH)

def main():
    from kaggle.api.kaggle_api_extended import KaggleApi

    competition = 'titanic'
    current_data_dir = BASE_DIR / "data" / competition
    current_data_dir.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()

    api.competition_download_files(competition, path=str(current_data_dir))

    zip_path = current_data_dir / f"{competition}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(current_data_dir)
        zip_path.unlink()

    file_map = {
        "train": current_data_dir / "train.csv",
        "test": current_data_dir / "test.csv",
        "submission": current_data_dir / "gender_submission.csv"
    }

    dataframes = {}

    for key, path in file_map.items():
        if path.exists():
            dataframes[key] = pd.read_csv(path)
            print(f"Cargado: {key} desde {path}")
        else:
            print(f"No se encontro: {path}")

    if "train" in dataframes:
        print(dataframes["train"].head())

if __name__ == "__main__":
    main()