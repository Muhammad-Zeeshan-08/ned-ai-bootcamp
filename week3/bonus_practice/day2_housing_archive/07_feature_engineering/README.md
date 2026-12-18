# Chapter 07 · Can better clues improve the same model?

Open [Feature engineering in the ML Playground](../../../playground/ml/index.html#features). Work through the ten screens before building FeatureLab. After [Week 3 setup](../../README.md), enter this folder from the repository root.

```bash
cd week3/day2/07_feature_engineering
python 01_build_features.py
```

## 1. What should the computer see?

Home A was built in 2002 and listed in 2022. Home B was built in 2005 and listed in 2025. Both were **20 years old** when listed. Subtracting the construction year from the listing year gives the model that comparison directly. Using today's year would change old examples every January.

A feature is one clue. Feature engineering is choosing and creating useful clues. Keep the asking price separate because that is the answer. Price per square foot would give away the answer when multiplied by size.

- **Missing numbers.** For 1, 2, 2, 3, 7 bedrooms, the mean is 3 and the median is 2. The unusually large home pulls the mean up. Either replacement is only an estimate.
- **Names.** Giving neighbourhoods codes 1, 2 and 3 creates artificial distances. With columns in the order Clifton, Gulshan, PECHS, the vector for Gulshan is [0, 1, 0]. One-hot encoding marks only the matching name. It does not tell us which places are geographically close.
- **New names.** Our encoder uses all zeros when a name is missing from the fitted category list. A blank cell is handled separately by filling it with the most frequent training category.

## 2. Why do units matter?

On Distance, compare a 30-year-old earning PKR 60,000 with customer A (31, PKR 65,000) and B (44, PKR 61,000). Use the same straight-line distance from the Vector Playground. Square the two gaps, add them and take a square root.

| Units | Distance to A | Distance to B | Nearest |
| --- | ---: | ---: | --- |
| Years and rupees | √(1² + 5,000²) ≈ 5,000 | √(14² + 1,000²) ≈ 1,000 | B |
| Years and thousands of rupees | √(1² + 5²) ≈ 5.10 | √(14² + 1²) ≈ 14.04 | A |

The people stayed the same. The unit change altered how much income counted. Scaling gives us a deliberate way to set the relative sizes of the gaps. It cannot decide how important a clue ought to be. Check performance on validation examples.

This matters for nearest neighbours and the upcoming K-Means lesson. A decision tree asks one question at a time. Changing metres to centimetres usually changes its cutoff by the same factor and preserves the two groups.

## 3. Two ways to scale the same home

Run `python 02_two_scales.py`. Four training homes are 10, 10, 30 and 30 years old. The new home is 25 years old.

| | Min-Max normalization | Standardization |
| --- | --- | --- |
| Question | How far along the training range? | How far from the training average? |
| Subtract | Smallest age, 10 | Mean age, 20 |
| Divide by | Range, 30 − 10 = 20 | Standard deviation, 10 |
| Calculation | (25 − 10) ÷ 20 = **0.75** | (25 − 20) ÷ 10 = **0.5** |
| Meaning | Three quarters of the way from youngest to oldest | Half a standard deviation above average |
| Scikit-learn | `MinMaxScaler` | `StandardScaler` |

**Where did the standard deviation come from?** The gaps from the mean are −10, −10, 10 and 10. Adding them cancels the differences. Square each gap to get 100, 100, 100, 100. Average those four squares and take the square root of 100. We get 10 years. This uses the same population calculation as StandardScaler.

Try a 40-year-old home. Its Min-Max score is 1.5 because it is beyond the training maximum. Its standardized score is 2 because it is two standard deviations above the mean. Neither score is a probability. Both methods can be affected by extreme values. For a constant feature, the denominator would be zero. The default scikit-learn scalers safely map the constant training values to zero.

Here normalization means Min-Max scaling down a column. In the Vector Playground we also normalized individual vectors to length one. That operation works across a row and is called `Normalizer` in scikit-learn.

## 4. Who sets the scale?

Keep a 60-year-old home for validation. Fitting on the training ages alone puts 30 at 1. If you let the 60-year-old home set the maximum, 30 becomes (30 − 10) ÷ (60 − 10) = 0.4. The held-out row just changed the training data.

**Split first.** Fit learns from training. Transform applies what was learned. Reuse the training medians, category list and scaling statistics when processing a new home. Simple row arithmetic like subtracting two known years needs no other examples.

## 5. Which features deserve a place?

Try [Select](../../../playground/ml/index.html#features-9). A feature can be useful, redundant, irrelevant or impossible to know in time. In the toy example the size gaps are 1 and 2, so A wins. Add age and A scores 1² + 2² = 5 while B scores 2² + 0² = 4. B now wins. A square root would preserve their order. Add size a second time and the totals become 6 and 8. A wins again because we counted one measurement twice.

Run `python 02b_select_features.py` before building the app. This time `sqft` is floor size and `area` is the neighbourhood. Predict whether adding neighbourhood will help. Each run uses the same nine validation homes, scaling and neighbour count. On this small split the size-only MAE is about 4.15 million and adding the neighbourhood gives 5.00 million. A plausible feature can disappoint. A row number can even appear to help by chance. Would its pattern survive if somebody sorted the spreadsheet?

In FeatureLab use the clue selector to repeat both recipes. Write down your hypothesis, the one change, the metric before and after, and which recipe you would keep. Compare across folds in Chapter 9. Learn any data-driven selection inside each training fold and leave the final test rows untouched.

## Mini project · FeatureLab

Build a CSV preparation and comparison app. Use the [36 fictional housing listings](data/homes.csv) first. Later try a different CSV with a numeric target and enough labelled examples. For this exercise rows are independent. Time series and repeated records for the same entity need a different splitting strategy.

### Checkpoint A · Inspect the file

Create `my_app.py` in the chapter folder. Run `python -m streamlit run my_app.py`.

```python
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

upload = st.file_uploader("Choose a housing CSV", type="csv")
homes = pd.read_csv(upload if upload is not None else "data/homes.csv")
st.dataframe(homes.head())
st.write("Missing values", homes.isna().sum())
homes["age"] = homes["listed_year"] - homes["built_year"]
train, valid = train_test_split(homes, test_size=0.25, random_state=42)
st.write("Training", len(train), "Validation", len(valid))
```

Check for 27 training homes and 9 validation homes. Which columns have gaps? Before looking at prices, decide which clues are available for a new listing.

### Checkpoint B · Learn one transformation

Add this to the same file. Start with age only so you can check every value.

```python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

# Fill each blank age with the middle known training age.
fill = SimpleImputer(strategy="median")
train_age = fill.fit_transform(train[["age"]])
valid_age = fill.transform(valid[["age"]])

# Learn the endpoints once and reuse them.
scale = MinMaxScaler()
scale.fit(train_age)
st.write("Training limits", scale.data_min_, scale.data_max_)
st.write("Validation ages on the same scale", scale.transform(valid_age))
```

Try StandardScaler. Inspect `mean_` and `scale_` instead. Next apply the same steps to all numeric clues. Encode area separately using `OneHotEncoder(handle_unknown="ignore")`. See [prepare](featurelab.py) for how ColumnTransformer applies different steps to numbers and names.

### Checkpoint C · Predict and compare

A three-neighbour regressor averages the known prices of the three nearest training homes. If they cost 22, 26 and 17 million, the estimate is (22 + 26 + 17) ÷ 3 ≈ 21.67 million. Use `KNeighborsRegressor(n_neighbors=3)` on the transformed inputs. Measure the average absolute miss on the **same validation homes** for every recipe.

Try these settings in the reference app. Leave all available inputs selected, use median filling and create listed_year minus built_year. Results below are validation MAE in millions of PKR, rounded to two decimals.

| Inputs | Original units | Min-Max | Standardization |
| --- | ---: | ---: | ---: |
| Original inputs only, before adding age | 4.41 | — | — |
| Keep both years and add age | 4.41 | 4.74 | 5.15 |
| Replace both years with age | 3.96 | 4.04 | 3.85 |

Keeping both years and the difference can count related information more than once. Compare the middle and final columns in the app to isolate the effect of scaling. Nine homes are too few to recommend a universal recipe. These are validation results. Reserve fresh examples for a final evaluation.

### Checkpoint D · Make it reusable

Allow users to select their numeric target, exclude IDs, choose a difference or ratio, and switch between median and mean. Treat division by zero as missing. Show the transformed columns and offer a CSV download. Keep `split` and `target` out of the next model’s inputs.

**Make it yours.** Show the three nearest training homes for one validation example before and after scaling. Include a screenshot and explain one prediction that got worse. Add a test proving that changing a validation age cannot change the fitted training scale.

### Compare with the worked version

```bash
python 03_mini_featurelab.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

The [reference app](web/app.py) accepts a CSV with at least eight labelled rows and a numeric answer. It uses a dense preview for small classroom datasets. The [tests](tests/test_featurelab.py) cover unseen categories, missing values, zero divisors, constant columns and training-only fitting.

**Next** · Can we use distances to find groups without knowing any target values? Explore [Chapter 08 · K-Means](../08_kmeans/README.md).
