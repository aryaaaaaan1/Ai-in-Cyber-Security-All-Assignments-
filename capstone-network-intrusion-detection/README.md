# Network Intrusion Detection using Machine Learning

Capstone project for **AI in Cyber Security**. A machine-learning IDS that classifies a network
connection as **Normal**, **DoS**, **Probe** (port scan) or **R2L** (remote-to-local / password guessing).

> **Data note:** the lab machine had no internet access, so `data/connections.csv` is a **synthetic**
> dataset made by `src/generate_dataset.py` with features modelled on KDD Cup 99 / NSL-KDD. Scores below
> are optimistic and are *not* real-world performance. To use real data, provide a CSV with the same
> columns plus `attack_class` and re-run `python src/train.py`.

## Results (held-out test set, 1660 connections)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.9380 | 0.9321 |
| Decision Tree | 0.9217 | 0.9132 |
| **Random Forest** | **0.9434** | **0.9403** |
| Gradient Boosting | 0.9422 | 0.9389 |

Attack detection rate (all attacks vs normal): 91.0%, false-alarm rate: 2.1%.
Full details, figures and error analysis: `report/Capstone_Report.pdf`.

## Project structure

```
data/connections.csv        labelled connection records
src/generate_dataset.py     builds the synthetic dataset
src/train.py                trains 4 models, evaluates, saves model + figures
src/predict.py              classify connections (--demo or --csv file.csv)
src/make_report.py          builds the PDF report from results/
models/best_model.joblib    trained model (Random Forest pipeline)
results/                    metrics.json, figures, misclassified examples
report/Capstone_Report.pdf  capstone report
VIVA_QA.md                  viva preparation notes
```

## How to run

```bash
pip install -r requirements.txt
python src/generate_dataset.py      # optional: regenerate data
python src/train.py                 # train + evaluate + save figures
python src/predict.py --demo        # classify four example connections
python src/make_report.py --name "Your Name" --roll "Your Roll No" \
       --program "Your Programme" --institute "Your Institute"
```

## Limitations

Synthetic data; connection-level features only (no payloads or time sequences); four classes only;
static model that needs retraining as traffic changes.
