"""Suppose the friend hands us decisions and keeps the questions secret."""
from sklearn.tree import DecisionTreeClassifier, export_text

# Each row gives rent in thousands and commute time in minutes.
flats = [[30, 10], [30, 30], [30, 50],
         [50, 10], [50, 30], [50, 50],
         [70, 10], [70, 30], [70, 50]]
labels = [1, 1, 0, 1, 1, 0, 0, 0, 0]  # 1 = shortlist, 0 = skip


def gini(answers):
    green = sum(answers) / len(answers)
    orange = 1 - green
    return green * orange + orange * green


if __name__ == "__main__":
    print("Before splitting:", round(gini(labels), 3))
    for limit in [40, 60]:
        # Keep the label paired with its flat.
        yes = [y for flat, y in zip(flats, labels) if flat[0] <= limit]
        no = [y for flat, y in zip(flats, labels) if flat[0] > limit]
        weighted = (len(yes) * gini(yes) + len(no) * gini(no)) / len(labels)
        print("Rent at most", limit, "k → weighted impurity", round(weighted, 3))

    # Both first questions tie. The library can choose either order.
    tree = DecisionTreeClassifier(max_depth=2, random_state=0)
    tree.fit(flats, labels)
    print(export_text(tree, feature_names=["rent_k", "minutes"]))
    print("A flat at 50k and 30 minutes:", tree.predict([[50, 30]])[0])
