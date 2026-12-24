#!/usr/bin/env bash
# Reproduce everything from scratch.  Usage:
#   bash run_all.sh [IEEE_DIR] [CREDITCARD_CSV]
# IEEE_DIR       folder with train_transaction.csv and train_identity.csv (Kaggle: ieee-fraud-detection)
# CREDITCARD_CSV path to creditcard.csv (Kaggle: mlg-ulb/creditcardfraud)
# Without the two Kaggle paths only the synthetic-data part is run (about 5 minutes on 2 CPU cores).
set -euo pipefail
cd "$(dirname "$0")"
IEEE_DIR="${1:-}"; CC_CSV="${2:-}"

pip install -q -r requirements.txt
mkdir -p outputs/eval figures models

python synthetic_audit_logs.py --users 600 --days 120 --difficulty 0.35 --seed 42 --out outputs/audit_logs.csv
python features.py --events outputs/audit_logs.csv --users outputs/users.csv --out outputs/session_features.csv
python train.py                                   # production model used by the dashboard
DATASETS="synthetic"
ARGS=""
if [[ -n "$IEEE_DIR" ]]; then DATASETS="$DATASETS ieee"; ARGS="$ARGS --ieee-dir $IEEE_DIR"; fi
if [[ -n "$CC_CSV" ]];  then DATASETS="$DATASETS creditcard"; ARGS="$ARGS --cc-path $CC_CSV"; fi
python evaluate.py --datasets $DATASETS $ARGS --mlflow
python plots.py
echo
echo "Done. Start the dashboard:  streamlit run app.py"
echo "Experiment tracking:        mlflow ui --backend-store-uri sqlite:///mlflow.db"
