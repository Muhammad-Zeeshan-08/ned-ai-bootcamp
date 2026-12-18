# Chapter 10 · How do we prepare a new home exactly as we trained?

Open [Pipelines in the ML Playground](../../../playground/ml/index.html#pipelines). Work through the seven steps before building Pipeline Studio. After [Week 3 setup](../../README.md), enter this folder from the repository root.

```bash
cd week3/day2/10_pipelines
python 01_manual_mismatch.py
```

## A five-minute classroom experiment

A seller offers a 1,050 sq ft flat in Clifton. Our [five practice homes](data/practice.csv) include two Clifton flats. A one-neighbour model will copy the price of the closer one. The training sizes span 800 to 1,400 sq ft. Chapter 07’s Min-Max rule converts each size to (size − 800) ÷ 600.

| Clifton home | Recorded price | Scaled size | Gap from raw 1,050 | Gap from scaled 0.417 |
| --- | ---: | ---: | ---: | ---: |
| 1,000 sq ft | 25 million | 0.333 | 1,049.667 | 0.083 |
| 1,400 sq ft | 33 million | 1.000 | 1,049.000 | 0.583 |

Ask students to predict the outcome before switching the input. A forgotten scaling step makes the larger home appear closer. The estimate jumps by PKR 8 million with no error message. Consistent preparation fixes the comparison. The actual price of the new listing is still unknown.

## Two ideas to remember

- **Pipeline** controls the order of work. Fill missing numbers, then scale them. Each step receives the previous step’s output.
- **ColumnTransformer** controls which columns receive which treatment. Send sizes down the numeric branch and areas down the category branch. Join the results for each row.

```text
Raw training clues X                Known prices y
        │                                │
        ├─ sqft → fill → scale ──────┐   │
        └─ area → fill → encode ─────┤   │
                               joined row│
                                     ↓   ↓
                                  price model
```

**Fit** learns values such as the training median. **Transform** applies those learned values. A transformer’s **fit_transform** combines both operations on training rows. During **predict**, the pipeline only transforms incoming rows and asks the fitted model for estimates.

### Trace the practice row

1. **Fill size.** The known sizes are 800, 1,000, 1,200 and 1,400. Their median is (1,000 + 1,200) ÷ 2 = 1,100. Home E uses this replacement. The new flat already has a size, so it stays at 1,050.
2. **Scale size.** (1,050 − 800) ÷ 600 ≈ 0.417.
3. **Fill area.** The most common name is Gulshan. A blank becomes Gulshan. A known name stays unchanged.
4. **Encode area.** With columns in the order Clifton, Gulshan, our flat becomes [1, 0]. New Town was absent during training, so the configured encoder gives [0, 0]. Flag this case for review.
5. **Join.** The model sees [0.417, 1, 0]. No price appears in this vector.
6. **Predict.** The closest training home is B. Its recorded price is PKR 25 million.

Run `python 02_follow_one_home.py`. Compare the printed column names and values with the browser. Then change the area to New Town. Which inputs changed?

## Why the pipeline belongs inside cross-validation

Return to the five homes. Hold out A, the 800 sq ft flat. The training minimum rises to 1,000 and the maximum remains 1,400. A transforms to (800 − 1,000) ÷ 400 = −0.5. That is valid. Using A to establish a minimum of 800 would let a validation example influence training.

Pass the full unfitted pipeline to cross-validation. Each fold gets its own preparation rules. A pipeline cannot undo leakage already introduced outside it, such as using price per square foot to predict price.

## Practice project · Pipeline Studio

Build a small dashboard for a property team that receives new listings in batches. The [36 examples](data/homes.csv) reuse three input columns from FeatureLab. We now include bedrooms and default to three neighbours. An additional known area, PECHS, also gets its own indicator. Expect five model inputs and a different estimate from the five-home demonstration.

### Checkpoint A · Build the branches

Create `my_app.py` inside this folder. Run `python -m streamlit run my_app.py` after adding the next checkpoint.

```python
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

homes = pd.read_csv("data/homes.csv")
X = homes[["sqft", "bedrooms", "area"]]
y = homes["price_m"]

# Each pair gives a step a name and an operation.
numbers = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", MinMaxScaler()),
])
names = Pipeline([
    ("fill", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
# The third item in each entry selects the input columns.
prepare = ColumnTransformer([
    ("numbers", numbers, ["sqft", "bedrooms"]),
    ("names", names, ["area"]),
])
```

### Checkpoint B · Connect the model

```python
model = Pipeline([
    ("prepare", prepare),
    ("price", KNeighborsRegressor(n_neighbors=3)),
])
model.fit(X, y)
new = pd.read_csv("data/new_homes.csv")
# Inspect the prepared table without changing the learned rules.
fitted = model["prepare"]
st.dataframe(pd.DataFrame(fitted.transform(new),
                          columns=fitted.get_feature_names_out()))
# Predict accepts the original raw columns.
st.dataframe(new.assign(estimate_m=model.predict(new)))
```

The [example batch](data/new_homes.csv) has five rows. Find a missing size, missing bedroom count, blank area and unfamiliar name. Check that all five rows keep the same output columns. The first home’s estimate should be approximately PKR 24.67 million using this project’s defaults.

### Checkpoint C · Evaluate the whole process

Use Chapter 09’s cross-validation before fitting the final working model. Insert this block immediately before `model.fit(X, y)`.

```python
from sklearn.model_selection import KFold, cross_val_score

folds = KFold(n_splits=3, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=folds,
                         scoring="neg_mean_absolute_error")
st.write("Average validation miss in millions", -scores.mean())
```

Expect an average miss of approximately PKR 4.07 million. Add controls for median versus mean, Min-Max versus standardization and neighbour count. Change one setting at a time. If you use these scores to choose settings, reserve fresh examples for a final assessment.

### Checkpoint D · Make the app useful

Accept a CSV containing sqft, bedrooms and area in any order. Transform the incoming listings with the fitted pipeline. Show which inputs were filled and flag unfamiliar names. Offer separate downloads for estimates and model inputs. Test a file missing a required column and check that one listing gets the same estimate alone and in a batch.

**Make it yours.** Add an audit table for sizes outside the training range. Explain a case where a prediction deserves human review. Include an example file, screenshots and a test in your README. Use fictional listings only. This model is a teaching example, and its small dataset cannot establish market accuracy.

### Compare with the worked version

```bash
python 03_mini_pipeline_studio.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

The [pipeline functions](studio.py) define the transformations, the [reference dashboard](web/app.py) exposes the intermediate results, and the [tests](tests/test_studio.py) check fold isolation, input handling and predictions.

Next, [keep the pipeline after Python closes](../11_model_inference/README.md) and use it from a web app.
