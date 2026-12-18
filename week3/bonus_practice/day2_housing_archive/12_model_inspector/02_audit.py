"""Repeat with --seed 7, then change the seed and compare the results."""
import argparse

import joblib
import pandas as pd
from inspector import AUDIT, FILE, by_area, card, fingerprint, importance, inspect_rows, monitor

parser = argparse.ArgumentParser()
parser.add_argument("--seed", default=7, type=int, choices=range(100), metavar="0..99")
seed = parser.parse_args().seed
if not FILE.exists():
    raise SystemExit("Run python 01_prepare.py first.")
# Load only the file we created ourselves.
bundle = joblib.load(FILE)
homes = pd.read_csv(AUDIT)
rows = inspect_rows(bundle["pipeline"], homes)
scores = importance(bundle["pipeline"], homes, seed)
print("Mean absolute error in millions of PKR", rows.miss_m.mean())
print(by_area(rows))
print(scores)
print(monitor(rows, larger=True))
path = FILE.parent / f"model-card-{seed}.md"
path.write_text(card(bundle, rows, scores, seed, fingerprint(AUDIT)), encoding="utf-8")
print("Saved", path)
