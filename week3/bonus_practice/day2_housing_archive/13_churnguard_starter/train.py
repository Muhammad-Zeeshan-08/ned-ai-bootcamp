"""Train, select on validation, then evaluate the locked choice on unseen accounts."""
import hashlib
import json
import platform
import argparse

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from service import FILE, ROOT
from workshop import FIELDS, candidates, choose, engineer, flag, prepare

SEED = 42
DATA = ROOT / "data/accounts.csv"
CUTS = range(10, 91, 5)


def split(rows):
    # Keep similar churn proportions. Each account occurs once in this snapshot.
    if not rows.account_id.is_unique:
        raise ValueError("Duplicate account ID. Resolve duplicates before splitting.")
    train, other = train_test_split(rows, test_size=.4, stratify=rows.churn, random_state=SEED)
    validation, test = train_test_split(other, test_size=.5, stratify=other.churn, random_state=SEED)
    return train, validation, test


def metrics(y, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(y, flag(scores, threshold), labels=[0, 1]).ravel().tolist()
    return dict(threshold=threshold, flagged=tp+fp, tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy=(tn+tp)/len(y), precision=tp/max(1, tp+fp),
                recall=tp/max(1, tp+fn), f1=2*tp/max(1, 2*tp+fp+fn))


def fit(train, classifier, grid):
    # Fit preprocessing separately inside each fold, including the median fee.
    pipe = Pipeline([("features", FunctionTransformer(engineer)),
                     ("prepare", prepare()), ("model", classifier)])
    search = GridSearchCV(pipe, grid, cv=3, scoring="f1")
    search.fit(train[FIELDS], train.churn)
    return search.best_estimator_, search.best_params_


def evaluate(model, test, cut):
    scores = model.predict_proba(test[FIELDS])[:, 1]
    report = metrics(test.churn, scores, cut)
    checked = test.assign(risk=scores, review=flag(scores, cut))
    regions = {key: dict(count=len(g), **metrics(g.churn, g.risk, cut))
               for key, g in checked.groupby("region")}
    mistakes = checked[checked.churn != checked.review]
    mistakes = mistakes[FIELDS + ["churn", "risk", "review"]].sort_values("risk")
    return report, regions, mistakes


def build(rows, final_run=False):
    train, val, test = split(rows)
    models, settings, results = {}, {}, []
    for name, (classifier, grid) in candidates(SEED).items():
        print("Cross-validating", name, flush=True)
        model, params = fit(train, classifier, grid)
        models[name], settings[name] = model, params
        scores = model.predict_proba(val[FIELDS])[:, 1]
        for percent in CUTS:
            results.append(dict(name=name, **metrics(val.churn, scores, percent/100)))

    # Freeze the decision before opening the test set. Do not refit after selecting a cutoff.
    best = choose(results)
    name, cut = best["name"], best["threshold"]
    model = models[name]
    if final_run and name == "Majority":
        raise SystemExit("Your rule selected Majority. Review choose() on validation first.")

    def score(estimator, X, y):
        return metrics(y, estimator.predict_proba(X)[:, 1], cut)["f1"]

    effects = permutation_importance(model, val[FIELDS], val.churn, scoring=score,
                                     random_state=SEED, n_repeats=5)
    final, regions, mistakes = (evaluate(model, test, cut) if final_run
                                else (None, {}, pd.DataFrame()))
    return dict(pipeline=model, name=name, threshold=cut, validation=pd.DataFrame(results),
                settings=settings, test=final, groups=regions, mistakes=mistakes,
                importance=dict(zip(FIELDS, effects.importances_mean.tolist())),
                monthly_share=float((train.contract == "Monthly").mean()), counts=[len(train), len(val), len(test)],
                churn_rate=float(train.churn.mean()))


def model_card(b):
    t = b["test"]
    lines = [
        "# ChurnGuard · model card", "",
        "## Intended use",
        "Classroom simulation of voluntary support outreach. Predict cancellation over the next 30 days.",
        "Never use for pricing, denying service or contacting real people. Scores are uncalibrated.",
        "The model cannot tell us whether an intervention would prevent a cancellation.", "",
        "## Data and decisions",
        f"Synthetic accounts · stratified train / validation / test {b['counts']} · seed {SEED}.",
        f"Training churn {b['churn_rate']:.1%}. Raw inputs · {', '.join(FIELDS)}.",
        "Excluded account ID, region, future closure reason and target. Region is used for auditing only.",
        f"Model · {b['name']} · settings {b['settings'][b['name']]} · review at {b['threshold']:.0%} or higher.",
        "Three-fold training search uses F1 at the classifier default. Select model and threshold on validation.",
        "", "## Locked test results",
        f"Precision {t['precision']:.3f} · recall {t['recall']:.3f} · F1 {t['f1']:.3f} · accuracy {t['accuracy']:.3f}.",
        f"True positives {t['tp']} · false alarms {t['fp']} · misses {t['fn']} · true negatives {t['tn']}.",
        "", "## Regional checks",
        *[f"- {g} · {r['count']} accounts · {r['tp']+r['fn']} churners · recall {r['recall']:.3f}"
          for g, r in b["groups"].items()],
        "", "## Limits and monitoring",
        "The generator encodes artificial relationships. A random snapshot cannot establish future performance or fairness.",
        "Compare new contract mix and missing fees with training. Recheck recall and false alarms by region after 30 days.",
        "Investigate sustained shifts and audit comparable cases before retraining. Shuffle importance cannot establish cause.",
        "", "## Reproduce", f"Run python train.py --final with {b['versions']}.",
        f"Input CSV SHA-256 · {b['digest']}", f"Workshop SHA-256 · {b['recipe']}",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="Open the reserved test set after selection")
    args = parser.parse_args()
    if args.final and len(candidates(SEED)) < 3:
        raise SystemExit("Finish the two learned classifiers before opening the test set.")
    b = build(pd.read_csv(DATA), args.final)
    b.update(versions={"Python": platform.python_version(), "sklearn": sklearn.__version__,
                       "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
             digest=hashlib.sha256(DATA.read_bytes()).hexdigest(),
             recipe=hashlib.sha256((ROOT / "workshop.py").read_bytes()).hexdigest())
    folder = FILE.parent
    folder.mkdir(exist_ok=True)
    b["validation"].to_csv(folder / "validation.csv", index=False)
    if args.final:
        b["mistakes"].to_csv(folder / "errors.csv", index=False)
        (folder / "model-card.md").write_text(model_card(b), encoding="utf-8")
    print(b["name"], b["threshold"], b["test"] or "Practice run · test set closed")
    # Keep evaluation rows and labels out of the serving artifact.
    joblib.dump({key: b[key] for key in ["pipeline", "name", "threshold"]}, FILE)
    summary = {k: v for k, v in b.items() if k not in ["pipeline", "validation", "mistakes", "train", "card"]}
    (folder / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved", FILE)


if __name__ == "__main__":
    main()
