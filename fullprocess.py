import fcntl
import json
import os
import pickle
import subprocess
import sys
import time

import pandas as pd
import requests

import ingestion
import training
import scoring
import deployment

with open("config.json", "r") as f:
    config = json.load(f)

prod_deployment_path = config["prod_deployment_path"]
ingested_data_path = config["output_folder_path"]
test_data_path = config["test_data_path"]

# For this stage, use sourcedata as input_folder_path and models as output_model_path.
input_folder_path = "sourcedata"
output_model_path = "models"

API_URL = "http://127.0.0.1:8000"

# Only one copy of this script may run at a time. An overlapping run would
# start or stop the shared API server underneath the other one.
_lock_file = open("fullprocess.lock", "w")
try:
    fcntl.flock(_lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("Another fullprocess.py run is in progress; exiting.")


def ensure_api_running():
    """Return None if the API is already up, otherwise start app.py and
    return its process. Exits with an error if the API cannot be reached."""
    try:
        requests.get(f"{API_URL}/", timeout=3)
        return None
    except requests.ConnectionError:
        pass

    # Keep the server output so a crash can be diagnosed afterwards
    server_log = open("api_server.log", "a")
    proc = subprocess.Popen(
        [sys.executable, "app.py"],
        stdout=server_log,
        stderr=server_log,
    )
    for _ in range(30):
        time.sleep(1)
        try:
            requests.get(f"{API_URL}/", timeout=3)
            return proc
        except requests.ConnectionError:
            continue
    proc.terminate()
    sys.exit("API did not start on port 8000")


################## Check and read new data
# Read ingestedfiles.txt from prod_deployment_path.
with open(os.path.join(prod_deployment_path, "ingestedfiles.txt"), "r") as f:
    ingestedfiles = {
        line.strip()
        for line in f
        if line.strip() and not line.strip().startswith("Ingestion date:")
    }

# Compare the input_folder_path files with that deployed ingestion record.
source_contents = {
    name
    for name in os.listdir(input_folder_path)
    if os.path.isfile(os.path.join(input_folder_path, name)) and name.endswith(".csv")
}

################## Deciding whether to proceed, part 1
# If no new files are found, stop before drift checking or reporting.
# Otherwise, run ingestion to update the dataset and local ingestedfiles.txt.
if source_contents == ingestedfiles:
    sys.exit(0)

ingestion.merge_multiple_dataframe(input_folder_path)

################## Checking for model drift
# Read the baseline latestscore.txt and model from prod_deployment_path.
# Score that SAME deployed model on the newly ingested data, before any training.
with (
    open(os.path.join(prod_deployment_path, "latestscore.txt"), "r") as f,
    open(os.path.join(prod_deployment_path, "trainedmodel.pkl"), "rb") as mf,
):
    baseline = float(f.read().strip())
    deployed_model = pickle.load(mf)

new_df = pd.read_csv(os.path.join(ingested_data_path, "finaldata.csv"))
new_score = scoring.score_model(model=deployed_model, dataframe=new_df, score_path=None)

################## Deciding whether to proceed, part 2
# Retrain and redeploy only if the new F1 score is LOWER than the baseline.
drift_detected = new_score < baseline

################## Re-deployment
if drift_detected:
    training.model_path = output_model_path
    scoring.model_path = output_model_path
    scoring.output_score_path = output_model_path
    deployment.model_path = output_model_path
    deployment.prod_deployment_path = prod_deployment_path
    deployment.dataset_csv_path = ingested_data_path

    replacement_model = training.train_model()
    test_df = pd.read_csv(os.path.join(test_data_path, "testdata.csv"))
    scoring.score_model(
        model=replacement_model,
        dataframe=test_df,
        score_path=output_model_path,
    )
    deployment.store_model_into_pickle(replacement_model)

################## Diagnostics and reporting
# Report in both drift and no-drift cases, after any re-deployment.
# The API must be running for apicalls.py, so start it if needed and stop it
# afterwards. check=True makes a failing step stop the process with an error.
api_proc = ensure_api_running()
try:
    subprocess.run([sys.executable, "reporting.py", "confusionmatrix2.png"], check=True)
    subprocess.run([sys.executable, "apicalls.py", "apireturns2.txt"], check=True)
finally:
    if api_proc is not None:
        api_proc.terminate()
