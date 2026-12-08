# ML Model Pipeline

A configurable pipeline that ingests a changing set of CSV files into a master
dataset, then trains, scores, deploys, monitors, and serves a model through an
API. A cron job reruns the whole process on a schedule.

## Project Structure

```
.
├── config.json          # Paths used by every script
├── ingestion.py         # Merges input CSVs into one deduplicated dataset
├── training.py          # Trains the model and saves trainedmodel.pkl
├── scoring.py           # Scores the model and saves latestscore.txt
├── deployment.py        # Copies model, score and ingestion record to production
├── diagnostics.py       # Predictions, summary stats, missing data, timings, dependencies
├── reporting.py         # Confusion matrix plot and report
├── app.py               # Flask API
├── apicalls.py          # Calls every API endpoint and saves the responses
├── fullprocess.py       # Runs the full automated process (used by cron)
├── cronjob.txt          # The crontab line used for scheduling
├── practicedata/        # Practice input data
├── sourcedata/          # Final input data
├── testdata/            # Test dataset (testdata.csv)
├── ingesteddata/        # Ingestion output (finaldata.csv, ingestedfiles.txt)
├── practicemodels/      # Practice model outputs and API responses
├── models/              # Final model outputs and API responses
└── production_deployment/  # Deployed model files
```

## Configuration

All paths live in `config.json` and are relative to the repository root.
**Always run scripts from the repository root.**

| Key                    | Purpose                                              |
|------------------------|------------------------------------------------------|
| `input_folder_path`    | Folder of input CSVs to ingest and train on          |
| `output_folder_path`   | Where ingestion output is written (`ingesteddata`)   |
| `test_data_path`       | Location of the test dataset                         |
| `output_model_path`    | Where trained models, scores, and API output go      |
| `prod_deployment_path` | Where production models are stored                   |

During setup the config reads `practicedata` and writes `practicemodels`.
For the final run, set `input_folder_path` to `sourcedata` and
`output_model_path` to `models`. Changing `input_folder_path` changes the data
every step uses.

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn flask requests
```

Optionally use a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Manual Execution

Run these from the repository root, in this order. Each step needs the output
of the one before it.

### 1. Ingest the data

```bash
python ingestion.py
```

Reads every `.csv` in `input_folder_path`, drops duplicate rows, and writes to
`output_folder_path`:

- `finaldata.csv`: the combined dataset
- `ingestedfiles.txt`: the list of files that were read

### 2. Train the model

```bash
python training.py
```

Trains on `finaldata.csv` and saves `trainedmodel.pkl` to `output_model_path`.

### 3. Score the model

```bash
python scoring.py
```

Scores the model on the test data and saves the F1 score to
`latestscore.txt` in `output_model_path`.

### 4. Deploy the model

```bash
python deployment.py
```

Copies `trainedmodel.pkl`, `latestscore.txt`, and `ingestedfiles.txt` into
`prod_deployment_path`.

### 5. Run diagnostics (optional standalone check)

```bash
python diagnostics.py
```

Prints predictions on the test data, summary statistics, missing-data
percentages, average ingestion and training times, and dependency versions.
This reruns `ingestion.py` and `training.py` several times to measure timing,
so it takes a while.

### 6. Generate the report

```bash
python reporting.py
```

Saves the confusion matrix plot (`confusionmatrix.png`) to `output_model_path`.

### 7. Start the API

In one terminal:

```bash
python app.py
```

The server listens on `http://127.0.0.1:8000`. If you see
`Address already in use`, an old copy is still running. Stop it with
`pkill -f "python app.py"` and start again.

### 8. Call the API endpoints

In a second terminal, with the server still running:

```bash
python apicalls.py                 # writes <output_model_path>/apireturns.txt
python apicalls.py myoutput.txt    # custom filename, same folder
```

| Endpoint        | Method | Description                                   |
|-----------------|--------|-----------------------------------------------|
| `/prediction`   | POST   | Predictions for the CSV at `filepath`         |
| `/scoring`      | GET    | Model F1 score                                |
| `/summarystats` | GET    | Mean, median, and std of each numeric column  |
| `/diagnostics`  | GET    | Timings, missing data, dependency versions    |

You can also test one endpoint directly:

```bash
curl http://127.0.0.1:8000/scoring
curl -X POST http://127.0.0.1:8000/prediction \
     -H "Content-Type: application/json" \
     -d '{"filepath": "testdata/testdata.csv"}'
```

The combined output is saved in `output_model_path` (for example
`practicemodels/apireturns.txt`), not in the current directory.

### 9. Run the full process

```bash
python fullprocess.py
```

Runs the automated pipeline end to end. This is the same command cron runs.
Keep `app.py` running if `fullprocess.py` calls the API.

## Automation with Cron

The full process runs every 10 minutes. The crontab line is also saved in
`cronjob.txt`:

```
*/10 * * * * cd /workspace/cd0583-project-starter-file && /opt/conda/envs/ml/bin/python fullprocess.py >> cron.log 2>&1
```

Install and check it:

```bash
crontab cronjob.txt     # install the job from the file
crontab -l              # confirm it is scheduled
cat cron.log            # output and errors from each run
```

The `cd` and the absolute interpreter path are required because cron starts
with a minimal environment. If the cron daemon is not running, start it with
`/usr/sbin/service cron start` or `/usr/sbin/cron`.

If no drift is detected, the deployed model and ingestedfiles.txt are left unchanged, so each cycle reruns reporting and the API calls on the same deployed model.

## Troubleshooting

- **`apireturns.txt` not found:** look in the folder set by `output_model_path`.
- **`ConnectionError`:** the API server is not running on port 8000.
- **`Address already in use`:** stop the old server with `pkill -f "python app.py"`.
- **`FileNotFoundError: config.json`:** run the script from the repo root.
- **Cron job does not run:** check `cron.log`, confirm the paths in the crontab
  line, and confirm the daemon is running with `pgrep cron`.
