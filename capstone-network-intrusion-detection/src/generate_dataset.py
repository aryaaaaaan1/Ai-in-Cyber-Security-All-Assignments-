"""
generate_dataset.py
-------------------
Builds a SYNTHETIC labelled network-connection dataset (data/connections.csv).

Each row is one network connection described by features modelled on the classic
KDD Cup 99 / NSL-KDD benchmark (protocol, service, flag, bytes, connection counts,
error rates, login indicators).  The label (`attack_class`) is one of:

    Normal  - benign traffic
    DoS     - denial of service (SYN flood, ICMP flood): huge number of connections,
              many half-open (S0) connections
    Probe   - reconnaissance / port scan: many different services, many rejected (REJ)
    R2L     - remote-to-local: password guessing against ftp/ssh/telnet/smtp,
              failed logins, few connections

Why synthetic?  The lab machine had no internet access, so NSL-KDD / CICIDS could not
be downloaded.  The class profiles below follow how those attacks typically look in
the benchmark, and difficulty is added on purpose: a share of attack records is
generated to look like normal traffic ("stealthy / low-and-slow" attacks) and a few
normal records look like scanners.  The result is therefore NOT real network traffic.

To use a real dataset, provide a CSV with the same columns (see FEATURE lists in
train.py) plus `attack_class` and re-run src/train.py.

Run:  python src/generate_dataset.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
COUNTS = {"Normal": 4000, "DoS": 2000, "Probe": 1500, "R2L": 800}   # imbalanced, like real IDS data
STEALTH = {"Normal": 0.0, "DoS": 0.05, "Probe": 0.08, "R2L": 0.15}  # share that looks like normal
SERVICES = ["http", "dns", "ssh", "smtp", "ftp", "telnet", "other"]
rng = np.random.default_rng(SEED)


def choice(options, probs, n):
    return rng.choice(options, size=n, p=probs)


def clip_int(x, lo, hi):
    return np.clip(np.round(x), lo, hi).astype(int)


def make_normal(n):
    return pd.DataFrame({
        "duration": clip_int(rng.lognormal(0.8, 1.6, n), 0, 3000),
        "protocol_type": choice(["tcp", "udp", "icmp"], [0.75, 0.20, 0.05], n),
        "service": choice(SERVICES, [0.45, 0.15, 0.10, 0.10, 0.08, 0.02, 0.10], n),
        "flag": choice(["SF", "REJ", "S0", "RSTO"], [0.93, 0.03, 0.02, 0.02], n),
        "src_bytes": clip_int(rng.lognormal(6.0, 1.5, n), 0, 1_000_000),
        "dst_bytes": clip_int(rng.lognormal(7.0, 2.0, n), 0, 5_000_000),
        "count": clip_int(rng.poisson(8, n), 1, 511),
        "srv_count": clip_int(rng.poisson(6, n), 1, 511),
        "serror_rate": rng.beta(1, 30, n),
        "rerror_rate": rng.beta(1, 30, n),
        "same_srv_rate": rng.beta(8, 1, n),
        "diff_srv_rate": rng.beta(1, 15, n),
        "dst_host_count": clip_int(rng.poisson(100, n), 1, 255),
        "dst_host_srv_count": clip_int(rng.poisson(80, n), 1, 255),
        "logged_in": rng.binomial(1, 0.75, n),
        "failed_logins": rng.poisson(0.03, n),
        "hot": rng.poisson(0.3, n),
        "num_compromised": rng.poisson(0.02, n),
        "root_shell": rng.binomial(1, 0.005, n),
        "wrong_fragment": rng.binomial(1, 0.003, n),
    })


def make_dos(n):
    flood_big = rng.random(n) < 0.15           # smaller / slower floods overlap with normal
    count = np.where(flood_big, rng.poisson(30, n), rng.poisson(250, n))
    return pd.DataFrame({
        "duration": clip_int(rng.exponential(0.2, n), 0, 5),
        "protocol_type": choice(["tcp", "udp", "icmp"], [0.60, 0.05, 0.35], n),
        "service": choice(SERVICES, [0.35, 0.02, 0.02, 0.10, 0.01, 0.0, 0.50], n),
        "flag": choice(["SF", "REJ", "S0", "RSTO"], [0.20, 0.15, 0.60, 0.05], n),
        "src_bytes": clip_int(rng.lognormal(2.5, 2.0, n), 0, 2000),
        "dst_bytes": clip_int(rng.exponential(5, n), 0, 500),
        "count": clip_int(count, 1, 511),
        "srv_count": clip_int(count * rng.uniform(0.7, 1.0, n), 1, 511),
        "serror_rate": rng.beta(18, 1.5, n),
        "rerror_rate": rng.beta(1, 25, n),
        "same_srv_rate": rng.beta(9, 1, n),
        "diff_srv_rate": rng.beta(1, 30, n),
        "dst_host_count": clip_int(rng.normal(250, 8, n), 1, 255),
        "dst_host_srv_count": clip_int(rng.poisson(25, n), 1, 255),
        "logged_in": np.zeros(n, dtype=int),
        "failed_logins": np.zeros(n, dtype=int),
        "hot": np.zeros(n, dtype=int),
        "num_compromised": np.zeros(n, dtype=int),
        "root_shell": np.zeros(n, dtype=int),
        "wrong_fragment": rng.binomial(1, 0.05, n),
    })


def make_probe(n):
    return pd.DataFrame({
        "duration": clip_int(rng.exponential(0.5, n), 0, 20),
        "protocol_type": choice(["tcp", "udp", "icmp"], [0.70, 0.10, 0.20], n),
        "service": choice(SERVICES, [0.15, 0.10, 0.15, 0.15, 0.15, 0.10, 0.20], n),
        "flag": choice(["SF", "REJ", "S0", "RSTO"], [0.25, 0.40, 0.25, 0.10], n),
        "src_bytes": clip_int(rng.lognormal(1.5, 1.5, n), 0, 500),
        "dst_bytes": clip_int(rng.exponential(10, n), 0, 800),
        "count": clip_int(rng.poisson(40, n), 1, 511),
        "srv_count": clip_int(rng.poisson(5, n), 1, 511),
        "serror_rate": rng.beta(3, 6, n),
        "rerror_rate": rng.beta(6, 3, n),
        "same_srv_rate": rng.beta(2, 6, n),
        "diff_srv_rate": rng.beta(6, 3, n),
        "dst_host_count": clip_int(rng.poisson(150, n), 1, 255),
        "dst_host_srv_count": clip_int(rng.poisson(10, n), 1, 255),
        "logged_in": np.zeros(n, dtype=int),
        "failed_logins": np.zeros(n, dtype=int),
        "hot": np.zeros(n, dtype=int),
        "num_compromised": np.zeros(n, dtype=int),
        "root_shell": np.zeros(n, dtype=int),
        "wrong_fragment": np.zeros(n, dtype=int),
    })


def make_r2l(n):
    return pd.DataFrame({
        "duration": clip_int(rng.lognormal(2.0, 1.0, n), 0, 3000),
        "protocol_type": choice(["tcp", "udp", "icmp"], [0.97, 0.03, 0.0], n),
        "service": choice(SERVICES, [0.03, 0.0, 0.30, 0.15, 0.32, 0.18, 0.02], n),
        "flag": choice(["SF", "REJ", "S0", "RSTO"], [0.85, 0.05, 0.0, 0.10], n),
        "src_bytes": clip_int(rng.lognormal(5.0, 1.0, n), 0, 100_000),
        "dst_bytes": clip_int(rng.lognormal(6.0, 1.5, n), 0, 500_000),
        "count": clip_int(rng.poisson(6, n), 1, 511),
        "srv_count": clip_int(rng.poisson(5, n), 1, 511),
        "serror_rate": rng.beta(1, 25, n),
        "rerror_rate": rng.beta(1.5, 15, n),
        "same_srv_rate": rng.beta(7, 2, n),
        "diff_srv_rate": rng.beta(1, 12, n),
        "dst_host_count": clip_int(rng.poisson(60, n), 1, 255),
        "dst_host_srv_count": clip_int(rng.poisson(40, n), 1, 255),
        "logged_in": rng.binomial(1, 0.35, n),
        "failed_logins": rng.poisson(1.5, n),
        "hot": rng.poisson(2.0, n),
        "num_compromised": rng.poisson(0.5, n),
        "root_shell": rng.binomial(1, 0.10, n),
        "wrong_fragment": np.zeros(n, dtype=int),
    })


MAKERS = {"Normal": make_normal, "DoS": make_dos, "Probe": make_probe, "R2L": make_r2l}


def main():
    frames = []
    for cls, n in COUNTS.items():
        df = MAKERS[cls](n)
        k = int(round(STEALTH[cls] * n))                    # stealthy attacks look like normal traffic
        if k:
            idx = rng.choice(n, size=k, replace=False)
            df.iloc[idx] = make_normal(k).values
        if cls == "Normal":                                 # a few benign scanners / monitoring tools
            k = int(0.02 * n)
            idx = rng.choice(n, size=k, replace=False)
            df.iloc[idx] = make_probe(k).values
        df["attack_class"] = cls
        frames.append(df)
    data = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    for c in ["serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate"]:
        data[c] = data[c].astype(float).round(3)
    out = Path(__file__).resolve().parents[1] / "data" / "connections.csv"
    data.to_csv(out, index=False)
    print(f"Saved {len(data)} connections to {out}")
    print(data["attack_class"].value_counts())


if __name__ == "__main__":
    main()
