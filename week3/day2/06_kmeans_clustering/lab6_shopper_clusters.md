# Lab 6: Segment Shoppers with K-Means (Class 3B)

**Time Box:** 20 minutes.
**Starting Point:** Run all 3 demos in `01_kmeans_basics.py` one at a time.

## Tasks
1. Copy `01_kmeans_basics.py` to `my_labs/lab6_kmeans.py`.
2. Add a 3rd column `days_since_last_order` (e.g., `2` to `45` days) to the 15 shoppers.
3. Re-run `demo_2_elbow_and_silhouette()` with all 3 features (`StandardScaler` + `KMeans`). Which `k` gives the highest silhouette score?
4. Print the cluster averages in original units and give each cluster a cautious, descriptive business name (e.g., "Frequent Mid-Spend", "Occasional High-Ticket", "Light Shoppers").
