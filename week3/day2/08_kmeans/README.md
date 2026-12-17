# Chapter 08 · Can we discover groups without an answer sheet?

Open [K-Means in the ML Playground](../../../playground/ml/index.html#clustering). Work through the nine steps before building ShopperIQ. After [Week 3 setup](../../README.md), start from the repository root.

```bash
cd week3/day2/08_kmeans
python 01_labels_or_groups.py
```

## 1. Two questions for the same shop

Suppose a shop gives us 90 days of receipts. Each shopper has an order count and a total spend.

| Question | What do we need? | How can we check our work? |
| --- | --- | --- |
| Will this shopper return next month? | Supervised learning uses past examples with known Yes or No answers. | Compare predictions against actual returns on unseen cases. |
| Which shoppers have similar habits? | Unsupervised learning uses the clues without a target column. | Inspect distances, group sizes, separation and whether the profiles are useful. |

A cluster is a group of similar rows under the distance rule we chose. A cluster number does not tell us whether a customer will return. There is no answer sheet here for an accuracy or F1 calculation.

## 2. Do two rounds by hand

Each pair below is [orders, total spend in thousands of PKR]. Keep this order when reading the plot. The same six shoppers appear in the browser and in `02_kmeans_by_hand.py`.

| A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- |
| [1, 1] | [2, 3] | [3, 2] | [7, 7] | [8, 9] | [9, 8] |

1. **Choose K.** Ask for two groups. Put their initial centres on A and C. A centre is also called a centroid.
2. **Assign each shopper.** B is √((2 − 1)² + (3 − 1)²) = √5 ≈ 2.24 from A. B is √((2 − 3)² + (3 − 2)²) = √2 ≈ 1.41 from C. B joins C. After the first assignment, A is alone and everyone else is in group 2.
3. **Move the centres.** A stays at [1, 1]. For the second group, average the order counts (2 + 3 + 7 + 8 + 9) ÷ 5 = 5.8. The spending average is also 5.8. This means 5.8 orders and PKR 5,800. An average can have a fraction even when every shopper placed whole orders.
4. **Reassign.** B and C are now closer to A. The groups become ABC and DEF.
5. **Repeat.** The means move to [2, 2] and [8, 8]. Reassign once more. Nobody changes groups. This run has converged.

Run `python 02_kmeans_by_hand.py`. Try A and F as the starting pair. Did the number of rounds change? Starting points matter. A run can settle on a weaker grouping. In the app we try ten starts and keep the tightest result.

## 3. Why scaling changes the question

The Scale screen adds six more shoppers. I and J both spent PKR 7,000. I placed one order and J placed nine. In raw rupees their distance is 8. A shopper who placed one order but spent PKR 7,100 is 100 units from I. Count money in thousands and that second gap becomes 0.1 instead. Same people, different nearest neighbour.

Standardization subtracts each column’s mean and divides by its standard deviation. That gives each varying column a spread of one. It is a starting assumption about how to compare the clues. If spend should matter more for a particular task, explain why. Never compare raw and standardized inertia as if the units were the same.

## 4. How many groups should we choose?

Use several clues together on the same representation.

- **Inertia** adds up squared distances from each shopper to their centre. At K = 1 every shopper shares a centre. At one centre per distinct point, inertia can reach zero. That last solution would make a poor summary. Look for the elbow where extra groups give smaller improvements.
- **Silhouette** compares each shopper with other people. Let a be the average distance to the others in its group. For each other group, find the shopper’s average distance to its members. The smallest of these averages is b. The score is (b − a) ÷ max(a, b). With a = 1 and b = 4 we get 0.75. Near zero suggests overlap. Below zero suggests a closer neighbouring group. K = 1 has no comparison group.
- **Usefulness** means reading the profiles in familiar units. Check group sizes, unusual purchases and whether another group would lead you to do anything differently. If no clear elbow appears, compare several candidates and explain the tradeoff.

For the twelve standardized shoppers, inertia falls from 10.16 at K = 2 to about 1.99 at K = 3. At K = 4 it reaches 1.42. The largest average silhouette among K = 2 through 6 is about 0.682 at K = 3. This makes three a reasonable choice for these examples.

## Mini project · ShopperIQ

Build a customer segmentation dashboard for a fictional shop. Use [36 anonymous shopper summaries](data/shoppers.csv). Each row describes one shopper over the same 90 days. This adds a third clue to the two-dimensional exercise.

| Column | Meaning | Used for distance? |
| --- | --- | --- |
| shopper_id | Anonymous code, one per shopper | No |
| days_since_order | Recency, with 0 for today and 89 for the oldest permitted date | Yes |
| orders | Frequency, the number of orders in the period | Yes |
| spend_pkr | Monetary value, total spend in rupees | Yes |

These three clues are often called **RFM** for recency, frequency and monetary value. Smaller recency means a more recent purchase.

### Checkpoint A · Get the first groups working

Create `my_app.py` in this chapter. Run `python -m streamlit run my_app.py`.

```python
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

people = pd.read_csv("data/shoppers.csv")
features = ["days_since_order", "orders", "spend_pkr"]
X = people[features]
if st.toggle("Standardize", value=True):
    X = StandardScaler().fit_transform(X)

k = st.slider("Groups", 2, 8, 3)
# Try ten starts. The seed makes repeated runs comparable.
model = KMeans(n_clusters=k, n_init=10, random_state=42)
people["group"] = model.fit_predict(X)
# Use the original numbers when describing the groups.
st.dataframe(people.groupby("group")[features].mean())
```

Here we describe this entire snapshot. If you later assign new shoppers to an existing model, save the fitted scaler and K-Means model. Transform new rows with the same scaler before predicting. Refitting on a single new shopper would erase the comparison.

### Checkpoint B · Show the effect of scaling

Plot orders across and spend up. Colour points by group and mark the group means. Hover over S01 and S09. S01 has 12 orders worth PKR 12,500. S09 has two orders worth PKR 15,000. At K = 3 they group together with raw features and separate with standardization. Try a different pair. Changing the displayed axes must leave the fitted assignments alone.

The chart displays two of three dimensions. If a point seems closer to a different centre on screen, check the hidden third clue. Distances use all three features.

### Checkpoint C · Support a choice of K

Fit a fresh model for each K from 1 through 8. Record `model.inertia_` and, for K of at least 2, `silhouette_score(X, model.labels_)` from `sklearn.metrics`. Plot each measure against K. Highlight the current choice.

For the standardized sample, expect inertia near 108, 32.30, 8.11 and 6.27 for K = 1 through 4. At K = 3 the average silhouette is near 0.720. With scaling off, compare K = 2 and K = 3 again. Which feature seems to drive that result?

### Checkpoint D · Make the groups useful

Add a profile table with shopper counts and averages in days, orders and PKR. Group numbers are arbitrary. The reference app orders them by average spend for readability. At K = 3 with standardization, try these descriptions.

| Pattern | Average days since order | Average orders | Average PKR spent |
| --- | ---: | ---: | ---: |
| Less recent, occasional shoppers | 70.3 | 1.7 | 3,367 |
| Recent, frequent shoppers | 6.9 | 11.7 | 15,200 |
| Recent, larger baskets | 11.0 | 2.6 | 18,500 |

Offer CSV downloads for assignments and profiles. Let a classmate try a new file of anonymous shopper summaries. Validate unique IDs, whole order counts and nonnegative spending. The reference app requires three or more shoppers and at least two distinct patterns. It limits K to the available data and uses a repeatable silhouette sample for files above 1,500 rows.

**Make it yours.** Add a shopper lookup that shows how one person’s neighbours change with scaling. Include screenshots, a reason for your K, a test for duplicate shopper IDs and one hypothesis you would investigate for each group. A pattern in past purchases cannot establish whether a promotion will work.

### Compare with the reference

```bash
python 03_mini_shopperiq.py
python -m pytest -q tests
python -m streamlit run web/app.py
```

Explore the [clustering functions](shopper.py), [reference dashboard](web/app.py) and [tests](tests/test_shopper.py).

**Next** · Would a different set of validation examples change your conclusion? Try [Chapter 09 · Model tuning](../09_model_tuning/README.md).
