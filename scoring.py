from flask import Flask, session, jsonify, request
import pandas as pd
import numpy as np
import pickle
import os
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import json



################# Load config.json and get path variables
with open('config.json','r') as f:
    config = json.load(f) 

test_data_path = config["test_data_path"]
model_path = config["output_model_path"]
output_score_path = config["output_model_path"]

################# Function for model scoring
def score_model(model, dataframe, score_path=None):
    # Calculate and return the supplied model's F1 score on the supplied DataFrame.
    # Step 2: use the output_model_path model and test_data_path/testdata.csv.
    # API: use the deployed model and test_data_path/testdata.csv.
    # Drift check: use the same deployed model and newly ingested data.
    # Write latestscore.txt only when score_path is supplied; API and drift checks
    # must not overwrite the deployed baseline score.





    X_test = dataframe.drop(columns=["corporation", "exited"])
    y_test = dataframe["exited"]

    y_pred = model.predict(X_test)
    f1 = metrics.f1_score(y_test.values, y_pred)

    if score_path:
        os.makedirs(score_path, exist_ok=True)
        with open(os.path.join(score_path, "latestscore.txt"), "w") as f:
            f.write(str(f1))

    return f1