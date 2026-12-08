import json
import logging
import os
from datetime import datetime

import pandas as pd

############# Load config.json and get input and output paths
with open("config.json", "r") as f:
    config = json.load(f)

input_folder_path = config["input_folder_path"]
output_folder_path = config["output_folder_path"]


############# Function for data ingestion
def merge_multiple_dataframe(source_path=None):
    # Check for datasets, compile them together, and write to an output file
    active_input_path = source_path if source_path is not None else input_folder_path
    df = pd.DataFrame()
    file_names = []

    logging.info(f"Reading files from {active_input_path}")
    for file in sorted(os.listdir(active_input_path)):
        file_path = os.path.join(active_input_path, file)
        if not os.path.isfile(file_path) or not file.endswith(".csv"):
            continue

        df_tmp = pd.read_csv(file_path)
        file_names.append(file)
        df = pd.concat([df, df_tmp], ignore_index=True)

    logging.info("Dropping duplicates")
    df = df.drop_duplicates().reset_index(drop=True)

    os.makedirs(output_folder_path, exist_ok=True)

    logging.info("Saving ingested metadata")
    with open(os.path.join(output_folder_path, "ingestedfiles.txt"), "w") as f:
        f.write(f"Ingestion date: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n")
        f.write("\n".join(file_names) + ("\n" if file_names else ""))

    logging.info("Saving ingested data")
    df.to_csv(os.path.join(output_folder_path, "finaldata.csv"), index=False)


if __name__ == "__main__":
    merge_multiple_dataframe()