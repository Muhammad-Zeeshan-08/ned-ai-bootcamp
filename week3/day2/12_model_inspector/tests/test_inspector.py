import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspector import (AUDIT, FEATURES, PREVIOUS, by_area, card, fingerprint, importance,
                       inspect_rows, monitor, prepare)


@pytest.fixture(scope="module")
def audit(tmp_path_factory):
    path = tmp_path_factory.mktemp("audit") / "local.joblib"
    prepare(path)
    bundle = joblib.load(path)
    return bundle, inspect_rows(bundle["pipeline"], pd.read_csv(AUDIT))


def test_separate_listings(audit):
    bundle, rows = audit
    training = pd.read_csv(PREVIOUS / "data/homes.csv")
    assert training.merge(rows, on=FEATURES).empty
    assert bundle["pipeline"]["price"].n_samples_fit_ == len(training) == 36
    assert rows.miss_m.to_numpy() == pytest.approx(abs(rows.estimate_m - rows.price_m).to_numpy())


def test_reproducible_shuffle(audit):
    bundle, rows = audit
    first = importance(bundle["pipeline"], rows, 7)
    pd.testing.assert_frame_equal(first, importance(bundle["pipeline"], rows, 7))
    assert not first.equals(importance(bundle["pipeline"], rows, 8))
    assert first.extra_mae_m.idxmax() == "area"


def test_groups_keep_counts(audit):
    _, rows = audit
    groups = by_area(rows)
    assert groups.homes.tolist() == [4, 4, 4]
    assert (groups.homes * groups.mae_m).sum() == pytest.approx(rows.miss_m.sum())


def test_drift_scenarios(audit):
    _, rows = audit
    original = rows.copy()
    assert monitor(rows).iloc[0].equals(monitor(rows).iloc[1])
    before, after = monitor(rows, shift=8).to_numpy()
    assert before[1] == after[1] and after[2] > before[2]
    mixed = monitor(rows, larger=True)
    assert mixed.large_pct.iloc[1] > mixed.large_pct.iloc[0]
    pd.testing.assert_frame_equal(rows, original)


def test_card_records_observed_audit(audit):
    bundle, rows = audit
    scores = importance(bundle["pipeline"], rows, 7)
    text = card(bundle, rows, scores, 7, fingerprint(AUDIT))
    for value in [fingerprint(AUDIT), "seed 7", "fairness", "Clifton", "Never use", f"{rows.miss_m.mean():.3f}"]:
        assert value in text
