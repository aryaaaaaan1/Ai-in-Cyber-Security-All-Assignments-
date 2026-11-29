"""
predict.py
----------
Classify network connections with the trained model.

Usage:
    python src/predict.py --demo              # four hand-made example connections
    python src/predict.py --csv new_flows.csv # CSV with the same feature columns as training
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.joblib"

DEMO = [
    ("Ordinary web browsing", dict(duration=2, protocol_type="tcp", service="http", flag="SF",
        src_bytes=480, dst_bytes=5200, count=6, srv_count=5, serror_rate=0.0, rerror_rate=0.0,
        same_srv_rate=1.0, diff_srv_rate=0.0, dst_host_count=90, dst_host_srv_count=80,
        logged_in=1, failed_logins=0, hot=0, num_compromised=0, root_shell=0, wrong_fragment=0)),
    ("SYN flood style burst", dict(duration=0, protocol_type="tcp", service="other", flag="S0",
        src_bytes=0, dst_bytes=0, count=300, srv_count=290, serror_rate=1.0, rerror_rate=0.0,
        same_srv_rate=1.0, diff_srv_rate=0.0, dst_host_count=255, dst_host_srv_count=20,
        logged_in=0, failed_logins=0, hot=0, num_compromised=0, root_shell=0, wrong_fragment=0)),
    ("Port scan across services", dict(duration=0, protocol_type="tcp", service="smtp", flag="REJ",
        src_bytes=0, dst_bytes=0, count=45, srv_count=3, serror_rate=0.2, rerror_rate=0.9,
        same_srv_rate=0.1, diff_srv_rate=0.8, dst_host_count=160, dst_host_srv_count=8,
        logged_in=0, failed_logins=0, hot=0, num_compromised=0, root_shell=0, wrong_fragment=0)),
    ("SSH password guessing", dict(duration=8, protocol_type="tcp", service="ssh", flag="SF",
        src_bytes=190, dst_bytes=420, count=5, srv_count=5, serror_rate=0.0, rerror_rate=0.1,
        same_srv_rate=0.9, diff_srv_rate=0.0, dst_host_count=55, dst_host_srv_count=40,
        logged_in=0, failed_logins=3, hot=2, num_compromised=1, root_shell=0, wrong_fragment=0)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--csv")
    args = ap.parse_args()
    bundle = joblib.load(MODEL_PATH)
    model, feats, classes = bundle["model"], bundle["features"], list(bundle["model"].classes_)
    print(f"Model: {bundle['name']}\n")
    if args.csv:
        data = pd.read_csv(args.csv)
        names = [f"row {i}" for i in range(len(data))]
    elif args.demo:
        names = [n for n, _ in DEMO]
        data = pd.DataFrame([r for _, r in DEMO])
    else:
        ap.print_help(); return
    proba = model.predict_proba(data[feats])
    for n, p in zip(names, proba):
        k = p.argmax()
        print(f"{classes[k]:7s} ({p[k]:.0%} confidence)  <- {n}")


if __name__ == "__main__":
    main()
