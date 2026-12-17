"""Score a new CSV in a fresh Python process. Print results in input order."""
import argparse

from service import ROOT, load, predict, read_batch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", default=ROOT / "data/new_accounts.csv")
    args = parser.parse_args()
    try:
        print(predict(load(), read_batch(args.csv)).to_csv(index=False), end="")
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
