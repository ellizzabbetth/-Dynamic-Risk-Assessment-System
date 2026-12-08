import json
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from sklearn import metrics

import diagnostics

############### Load config.json and get path variables
with open("config.json", "r") as f:
    config = json.load(f)

model_output_path = os.path.join(config["output_model_path"])
test_data_path = os.path.join(config["test_data_path"])


############## Function for reporting
def score_model(output_filename="confusionmatrix.png"):
    # Calculate a confusion matrix using the test data and the deployed model
    # and write the confusion matrix to the workspace
    test_df = pd.read_csv(os.path.join(test_data_path, "testdata.csv"))

    y_true = test_df.pop("exited")
    X_df = test_df.drop(columns=["corporation"])

    y_pred = diagnostics.model_predictions(X_df)

    cm = metrics.confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = metrics.ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])

    fig, ax = plt.subplots()
    disp.plot(ax=ax, cmap="Blues")
    ax.set_title("Model Confusion Matrix")

    os.makedirs(model_output_path, exist_ok=True)
    fig.savefig(os.path.join(model_output_path, output_filename), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    filename = sys.argv[1] if len(sys.argv) > 1 else "confusionmatrix.png"
    score_model(filename)