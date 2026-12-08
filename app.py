"""Flask API exposing prediction, scoring, summary stats and diagnostics.

Run from the repository root: python app.py
"""
import json
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, request

import diagnostics
import scoring

app = Flask(__name__)
app.secret_key = '1652d576-484a-49fd-913a-6879acfa6ba4'

with open('config.json', 'r') as f:
    config = json.load(f)

test_data_path = os.path.join(config['test_data_path'])
prod_deployment_path = os.path.join(config['prod_deployment_path'])


@app.route('/')
def index():
    return 'ML model API is running\n'


# Prediction endpoint: POST {"filepath": "<path to csv>"}
@app.route('/prediction', methods=['POST', 'OPTIONS'])
def predict():
    body = request.get_json(silent=True) or {}
    filepath = body.get('filepath') or request.form.get('filepath')
    if not filepath:
        return jsonify({'error': 'filepath is required'}), 400
    if not os.path.exists(filepath):
        return jsonify({'error': f'file not found: {filepath}'}), 404

    df = pd.read_csv(filepath)
    preds = diagnostics.model_predictions(df)
    return jsonify(preds)


# Scoring endpoint: runs scoring.py and returns the F1 score
@app.route('/scoring', methods=['GET', 'OPTIONS'])
def scoring_endpoint():
    # Score the deployed model on the test data. No score_path is passed,
    # so the baseline latestscore.txt is not overwritten.
    with open(os.path.join(prod_deployment_path, 'trainedmodel.pkl'), 'rb') as f:
        model = pickle.load(f)
    test_df = pd.read_csv(os.path.join(test_data_path, 'testdata.csv'))
    f1 = scoring.score_model(model, test_df)
    return jsonify(float(f1))


# Summary statistics endpoint
@app.route('/summarystats', methods=['GET', 'OPTIONS'])
def stats_endpoint():
    return jsonify(diagnostics.dataframe_summary())


# Diagnostics endpoint: timing, missing data, dependency versions
@app.route('/diagnostics', methods=['GET', 'OPTIONS'])
def diagnostics_endpoint():
    timing = diagnostics.execution_time()
    missing = diagnostics.missing_percentage()
    packages = diagnostics.outdated_packages_list()
    return jsonify({
        'execution_time': {
            'ingestion_seconds': timing[0],
            'training_seconds': timing[1],
        },
        'missing_data_percentage': missing,
        'dependencies': packages,
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=False, threaded=True)
