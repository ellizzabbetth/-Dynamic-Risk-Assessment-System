"""Call every API endpoint on the running server and save the combined
responses to <output_model_path>/apireturns.txt.

Start the server first (python app.py), then run from the repo root:
    python apicalls.py [output_filename]
"""
import json
import os
import sys

import requests

# URL of the running API
URL = "http://127.0.0.1:8000"

# /diagnostics reruns ingestion and training several times, so allow time
TIMEOUT = 600

with open("config.json", "r") as f:
    config = json.load(f)

model_path = config["output_model_path"]
test_data_path = config["test_data_path"]

test_data_file = os.path.join(test_data_path, "testdata.csv")


def check(response, name):
    """Fail loudly if an endpoint did not return a successful response,
    instead of saving an HTML error page."""
    try:
        response.raise_for_status()
    except requests.HTTPError:
        sys.exit(f"{name} failed with status {response.status_code}. "
                 f"Check the server terminal for the traceback.\n"
                 f"{response.text[:500]}")
    try:
        return response.json()
    except ValueError:
        return response.text.strip()


# Call each API endpoint and store the responses
r_prediction = requests.post(f"{URL}/prediction",
                             json={"filepath": test_data_file},
                             timeout=TIMEOUT)
r_scoring = requests.get(f"{URL}/scoring", timeout=TIMEOUT)
r_summary = requests.get(f"{URL}/summarystats", timeout=TIMEOUT)
r_diagnostics = requests.get(f"{URL}/diagnostics", timeout=TIMEOUT)

# Combine all API responses
responses = {
    "prediction": check(r_prediction, "/prediction"),
    "scoring": check(r_scoring, "/scoring"),
    "summarystats": check(r_summary, "/summarystats"),
    "diagnostics": check(r_diagnostics, "/diagnostics"),
}

# Write the responses to your workspace
output_filename = sys.argv[1] if len(sys.argv) > 1 else "apireturns.txt"
output_path = os.path.join(model_path, output_filename)

os.makedirs(model_path, exist_ok=True)
with open(output_path, "w") as f:
    f.write(json.dumps(responses, indent=2) + "\n")

print(f"Saved API responses to {output_path}")
