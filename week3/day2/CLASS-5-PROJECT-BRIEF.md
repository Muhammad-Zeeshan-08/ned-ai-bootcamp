# Module 3 · ChurnGuard

**TA-led integration sprint · 150 minutes** · [Student project](13_churnguard_starter/README.md) · [Data dictionary](13_churnguard_starter/data/README.md)

A telecom support team can offer voluntary check-ins. Which active subscribers might cancel within 30 days? A false alarm takes time and may annoy someone. A miss leaves someone who might need help without a check-in. Explain the balance you choose. The simulation cannot show whether an offer would have changed an outcome.

## Classroom route

| Minutes | Student checkpoint | TA question |
| --- | --- | --- |
| 0–15 | Run the baseline, inspect the snapshot and define the target | What information arrives too late? |
| 15–40 | Engineer usage change and build both preprocessing branches | Where does the replacement fee come from? |
| 40–70 | Compare majority, logistic regression and a tree on the same split | Why does high accuracy hide a bad baseline? |
| 70–95 | Select a threshold on validation and write the decision down | What changes if the team can review only 250 accounts? |
| 95–115 | Freeze the choice, evaluate once, inspect two errors | What requires another 30 days of data? |
| 115–135 | Score new rows from disk and complete a dashboard change | Where is an invalid row rejected? |
| 135–150 | Exchange repositories, rerun and demo | What would you decline to use this model for? |

## Acceptance criteria

- Define who needs the result, the unit, decision time and outcome window. Explain all four excluded columns. Show disjoint train / validation / test IDs. Learn preprocessing within training folds.
- Implement a meaningful derived input, median replacement, scaling and categorical encoding. Compare a majority baseline and at least two learned classifiers. Explain one tuning decision, the metric and threshold before evaluating test data.
- Include a validation table and locked test confusion matrix, precision, recall and F1. Investigate a false alarm and a miss. Discuss regional counts, uncertainty, unintended uses and an input or performance drift check.
- Demonstrate loading the saved pipeline in a fresh process, single and batch predictions, an invalid request and a changed Streamlit view. Include one student-written test.
- Submit a GitHub-ready folder with code, safe sample data, environment, tests, README, results, model card and proof of the student’s own feature. Deliver the locally generated pipeline to the TA through the agreed class channel or recreate it during the demo. Keep executable artifacts out of Git.
- Optional extensions include a random forest, FastAPI demo, K-Means interpretation or a queue constrained by capacity. Supplied code earns credit when students can explain, test and extend it.

## Assessment

| Area | Weight | What to look for |
| --- | ---: | --- |
| Problem framing and data | 20% | Target timing, leakage, missing fields and split integrity |
| Pipeline and reproducibility | 20% | One fitted workflow, settings, seed and repeatable reload |
| Evaluation and error analysis | 20% | Fair baseline, selection evidence, confusion counts, mistakes |
| App integration and usability | 15% | Usable predictions, input feedback and original change |
| Code and documentation | 10% | Independent setup, test and student attribution |
| Responsible use and demo | 15% | Limits, group counts, monitoring and clear answers |

There is no required F1 score. Reward a defensible experiment and honest reporting. The TA checks reasoning at each gate and asks the student to drive the keyboard.
