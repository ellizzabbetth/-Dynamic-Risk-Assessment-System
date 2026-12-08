from flask import Flask, session, jsonify, request
import pandas as pd
import numpy as np
import pickle
import shutil
import os
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import json



################## Load config.json and correct path variable
with open('config.json','r') as f:
    config = json.load(f) 

dataset_csv_path = os.path.join(config['output_folder_path']) 
model_path = os.path.join(config['output_model_path'])
prod_deployment_path = os.path.join(config['prod_deployment_path']) 


#################### Function for deployment
def store_model_into_pickle(model):
    os.makedirs(prod_deployment_path, exist_ok=True)

    dest_model_path = os.path.join(prod_deployment_path, "trainedmodel.pkl")
    with open(dest_model_path, "wb") as f:
        pickle.dump(model, f)

    score_src = os.path.join(model_path, "latestscore.txt")
    ingested_src = os.path.join(dataset_csv_path, "ingestedfiles.txt")

    for src in (score_src, ingested_src):
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing required file for deployment: {src}")

    shutil.copy2(score_src, os.path.join(prod_deployment_path, "latestscore.txt"))
    shutil.copy2(ingested_src, os.path.join(prod_deployment_path, "ingestedfiles.txt"))