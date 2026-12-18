# Chapter 12 · Can we trust this estimate?

PricePoint returned a number. Imagine a classmate now asks “How far off is it? Is it equally useful in every neighbourhood? Would you use it to sell your own flat?”

Start with the [seven interactive lessons](../../../playground/ml/index.html#inspection). Make a prediction before each experiment. Follow **Show code** to repeat it in Python. The first examples use small invented numbers so you can check the arithmetic by hand.

## 1 · Repeat someone else’s result

[Run seed 7, then 12, then 7](../../../playground/ml/index.html#inspection). The first check uses C and A. Their misses are 3 and 1 million PKR. The average is 2. The next check uses D and B, so the average is 3. The model stayed the same.

A **seed** gives a random operation a repeatable starting point. Reusing it helps isolate what you changed. A repeatable result can still be wrong. Use cross-validation for a wider check and reserve unseen data for evaluation. Record the code version, data, settings, environment and results so a classmate can rerun the experiment.

## 2 · Break one clue

[Swap the size values](../../../playground/ml/index.html#inspection-2). The first small flat originally had an estimate of 10 and an actual price of 11. Giving it the large flag raises the estimate to 16. The absolute miss becomes 5.

Across the four homes the new misses are 5, 5, 7 and 7. Their mean is 6. Subtract the original mean of 1 to get **5 million PKR of extra error**. Swapping only the area adds 1. For this little rule, size matters more.

This is permutation importance. A real audit repeats the shuffle, one column at a time, on examples the model never trained on. If size and bedrooms tell similar stories, one may cover for the other. Scrambling them can also create unrealistic homes. A small or negative result can arise from noise. Investigate before dropping a column.

## 3 · Ask who bears the mistakes

[Change the group mix](../../../playground/ml/index.html#inspection-3). With nine Clifton flats and one Gulshan flat the average miss is (9 × 1 + 1 × 5) ÷ 10 = 1.4. With five from each area it becomes 3. Every individual error stayed fixed.

A sample that repeatedly leaves out certain homes can give a misleading picture. Compare similar properties, group counts, error sizes and whether estimates consistently run high or low. Ask who might be harmed by each mistake. A neighbourhood comparison is one check. It cannot establish fairness for individuals or other groups. Avoid collecting names, contact details or exact addresses for this exercise.

## 4 · Decide what you can measure today

Try [a different mix](../../../playground/ml/index.html#inspection-4), [a market change](../../../playground/ml/index.html#inspection-5) and [the four monthly scenarios](../../../playground/ml/index.html#inspection-6).

| Observation | What can we say? | Next check |
| --- | --- | --- |
| More large homes arrive, average error stays steady | Input mix changed. Performance on this metric held steady. | Inspect the source of the new listings. |
| Same inputs, average error rises | Performance worsened. | Check new prices and recent mistakes. |
| Both change | Both signals moved. | Compare errors within each size group before attributing a cause. |
| Actual prices have yet to arrive | We can monitor inputs. Current MAE is unknown. | Collect outcomes for the same prediction period. |

A handful of changes can be chance. Compare similar time windows, check missing fields and units, and investigate sustained changes before retraining.

## 5 · Write a model card

[Build the short card](../../../playground/ml/index.html#inspection-7). Someone should be able to decide whether to use your model without reading your code. State the intended use, training data, evaluation method, results, group sizes, limits and monitoring plan. If someone needs an actual property valuation, decline to use this fictional model.

## Before using a model, decide whether you need one

A visitor omits the number of bedrooms. The form already has a required-field rule. Show a clear correction immediately. A visitor asks for an estimate for an area missing from training. Say that evidence is missing and refer the case for review. A visitor asks for a real sale valuation. These invented examples cannot support that use.

**Privacy exercise** · A spreadsheet contains an owner’s phone number, full address, floor size, area, bedrooms and asking price. For a prediction request, keep only size, area and bedrooms. For a classroom audit use fictional data, keep answers separate and export aggregate errors. Avoid copying identifiable records into logs, screenshots or Git. A saved neighbour model can retain training examples. Limit access to the artifact as well.

**Before the TA session** · In [ChurnGuard](../13_churnguard_starter/README.md) run `python explore.py` and `python train.py`. Bring the majority rule’s accuracy and missed cancellations, your proposed metric and one sentence on which error a support team should prioritise.

## Mini project · Model Inspector

Build a Streamlit dashboard that answers the opening questions. Use the [Week 3 environment](../../README.md#set-up-once) and keep the adjacent Chapter 11 folder. No running API is needed.

```bash
cd week3/day2/12_model_inspector
python 01_prepare.py
python 02_audit.py --seed 7
python 02_audit.py --seed 12
```

[01_prepare.py](01_prepare.py) reuses the [Chapter 11 recipe](../11_model_inference/housing.py) and its 36 training homes. It creates a local Joblib file containing the fitted pipeline, data and code fingerprints and package versions. A fingerprint changes when file contents change. Only load trusted local files. Rebuild after changing the training code or environment.

[02_audit.py](02_audit.py) loads the saved object and checks [12 different fictional listings](data/audit.csv). Each row has floor area in square feet, bedrooms, neighbourhood and a known price in millions of PKR. The price stays outside the inputs. Compare the two files in `artifacts/`. Only the shuffle uses the seed here. The predictions and group errors should stay fixed. Keep these rows separate from model selection.

### Build in small steps

Create `my_app.py` inside this folder. Run `python -m streamlit run my_app.py` and refresh after each change.

**First, verify one miss.** Try the following starting point.

```python
import joblib
import pandas as pd
import streamlit as st
from inspector import AUDIT, FILE, FEATURES

# Load the file you made with script 01.
bundle = joblib.load(FILE)
model = bundle["pipeline"]
homes = pd.read_csv(AUDIT)
# Supply only the three inputs. Keep the answer for the check.
homes["estimate_m"] = model.predict(homes[FEATURES])
homes["miss_m"] = (homes.price_m - homes.estimate_m).abs()
st.metric("Average miss in millions of PKR", round(homes.miss_m.mean(), 3))
st.dataframe(homes)
```

**Then check the groups.** Use `homes.groupby("area").miss_m.agg(["size", "mean"])`. Plot the means with `st.bar_chart` and display the counts beside them. Which area deserves a closer look? Check individual rows before proposing a reason.

**Add the shuffle.** Import `importance` from [inspector.py](inspector.py). Pass the model, homes and a seed slider. Chart `extra_mae_m`. The helper uses scikit-learn’s negative MAE score. For example, a score falling from −1 to −6 means errors grew by 5. The spread across ten shuffles is reported in `shuffle_sd_m`.

**Simulate next month.** Call `monitor(homes, larger=True, shift=0)`. Every home at least 1,200 sq ft is repeated twice more. These copies demonstrate a different mix. They add no independent evidence. Now try `larger=False, shift=5`. Keep predictions fixed and compare MAE. Hide the current MAE until the user reveals the actual prices.

**Finish with evidence.** Use `card` and `st.download_button` to export the original audit and a model card. Keep simulated outcomes separate from measured errors. Add a paragraph in your own words recommending what to check next.

### Check your work

```bash
python -m pytest -q tests
python -m streamlit run web/app.py
```

The [reference dashboard](web/app.py) shows the individual misses, group counts, shuffle variation, monitoring controls and downloads. On the classroom run, overall MAE was about 1.58 million PKR. Each area had only four homes. Neighbour ties and package versions can affect results.

**Portfolio challenge** · Add a signed error chart using estimate minus actual price. Positive values indicate overestimates. Explain how a group could have a small average signed error and a large average absolute error. Include the model card, a screenshot, a reproducible run command and one failed assumption in your README.
