"""Optional unsupervised exploration. Never feed cluster IDs into the classifier."""
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def segments(train, k):
    fields = ["tenure_months", "tickets", "current_gb"]
    values = StandardScaler().fit_transform(train[fields])
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(values)
    profile = train[fields].assign(segment=labels).groupby("segment")
    summary = profile.mean().round(1)
    summary.insert(0, "accounts", profile.size())
    return summary, silhouette_score(values, labels, sample_size=min(800, len(train)), random_state=42)
