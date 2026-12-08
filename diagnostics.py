"""Model and data diagnostics: predictions, summary stats, missing data,
script timings, and dependency versions.

Run from the repository root so the relative paths in config.json resolve.
"""
import json
import os
import pickle
import re
import subprocess
import sys
import timeit

import numpy as np
import pandas as pd

################## Load config.json and get environment variables
with open('config.json', 'r') as f:
    config = json.load(f)

dataset_csv_path = os.path.join(config['output_folder_path'])
test_data_path = os.path.join(config['test_data_path'])
prod_deployment_path = os.path.join(config['prod_deployment_path'])

# Must match the predictor columns used in training.py (target excluded)
FEATURES = ['lastmonth_activity', 'lastyear_activity', 'number_of_employees']
TARGET = 'exited'

# Number of repetitions when timing scripts (kept small so /diagnostics is fast)
TIMING_RUNS = 5


################## Function to get model predictions
def model_predictions(dataframe):
    """Predict with the deployed model.

    Args:
        dataframe (pd.DataFrame): data containing the predictor columns.

    Returns:
        list: one prediction per row.
    """
    with open(os.path.join(prod_deployment_path, 'trainedmodel.pkl'), 'rb') as f:
        model = pickle.load(f)

    X = dataframe[FEATURES]
    return [int(p) for p in model.predict(X)]


################## Function to get summary statistics
def dataframe_summary():
    """Mean, median and standard deviation of each numeric column
    (target excluded) in the ingested dataset.

    Returns:
        list[dict]: one dict per column with keys column, mean, median, std.
    """
    data_df = pd.read_csv(os.path.join(dataset_csv_path, 'finaldata.csv'))
    data_df = data_df.drop(columns=[TARGET], errors='ignore')
    data_df = data_df.select_dtypes('number')

    return [
        {
            'column': col,
            'mean': float(data_df[col].mean()),
            'median': float(data_df[col].median()),
            'std': float(data_df[col].std()),
        }
        for col in data_df.columns
    ]


################## Function to check missing data
def missing_percentage():
    """Percentage of missing values in every column of the ingested dataset,
    including non-numeric ones.

    Returns:
        list[float]: percentages in column order.
    """
    data_df = pd.read_csv(os.path.join(dataset_csv_path, 'finaldata.csv'))
    return [float(p) for p in data_df.isna().mean() * 100]


# Alias kept so older callers of missing_data() keep working
missing_data = missing_percentage


################## Function to get timings
def _time_script(script_name):
    """Run a script once and return its running time in seconds."""
    start = timeit.default_timer()
    subprocess.run([sys.executable, script_name], capture_output=True)
    return timeit.default_timer() - start


def execution_time():
    """Average running time of ingestion.py and training.py.

    Returns:
        list[float]: [ingestion_seconds, training_seconds]
    """
    ingestion_times = [_time_script('ingestion.py') for _ in range(TIMING_RUNS)]
    training_times = [_time_script('training.py') for _ in range(TIMING_RUNS)]
    return [float(np.mean(ingestion_times)), float(np.mean(training_times))]


################## Function to check dependencies
def _normalize(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def _project_dependencies():
    """Package names the project uses, from requirements.txt if present."""
    if os.path.exists('requirements.txt'):
        names = []
        with open('requirements.txt', 'r') as f:
            for line in f:
                line = line.split('#')[0].strip()
                if not line or line.startswith('-'):
                    continue
                match = re.match(r'[A-Za-z0-9][A-Za-z0-9._-]*', line)
                if match:
                    names.append(_normalize(match.group(0)))
        return names
    return ['pandas', 'numpy', 'scikit-learn', 'flask', 'requests']


def _pip_json(*args):
    result = subprocess.run(
        [sys.executable, '-m', 'pip', 'list', '--format=json', *args],
        capture_output=True, text=True,
    )
    try:
        return json.loads(result.stdout or '[]')
    except json.JSONDecodeError:
        return []


def outdated_packages_list():
    """Installed and latest versions of every dependency the project uses.
    Does not upgrade anything.

    Returns:
        list[dict]: package, installed, latest.
    """
    installed = {_normalize(p['name']): p for p in _pip_json()}
    outdated = {_normalize(p['name']): p for p in _pip_json('--outdated')}

    rows = []
    for name in _project_dependencies():
        if name not in installed:
            rows.append({'package': name, 'installed': 'not installed',
                         'latest': 'unknown'})
            continue
        current = installed[name]['version']
        latest = outdated[name]['latest_version'] if name in outdated else current
        rows.append({'package': installed[name]['name'],
                     'installed': current, 'latest': latest})
    return rows


if __name__ == '__main__':
    test_df = pd.read_csv(os.path.join(test_data_path, 'testdata.csv'))
    print('Predictions:', model_predictions(test_df))
    print('Summary:', dataframe_summary())
    print('Missing %:', missing_percentage())
    print('Timings (ingestion, training):', execution_time())
    print('Dependencies:', outdated_packages_list())
