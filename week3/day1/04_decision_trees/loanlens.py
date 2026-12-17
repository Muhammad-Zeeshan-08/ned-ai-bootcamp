"""Explore historical labels in a fictional classroom exercise only."""
from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).parent / "data/fictional_cases.csv"
FEATURES = ["income_k", "debt_k"]
NAMES = ["Income", "Debt payments"]
LABELS = ["No", "Yes"]


def load():
    return pd.read_csv(DATA)


def fit(rows, depth):
    # Only training examples teach the questions.
    train = rows[rows.split == "train"]
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    return model.fit(train[FEATURES], train.recorded_yes)


def accuracy(model, rows, split):
    sample = rows[rows.split == split]
    return model.score(sample[FEATURES], sample.recorded_yes)


def trace(model, income, debt):
    """Follow the same <= comparisons as the fitted scikit-learn tree."""
    tree = model.tree_
    values = [income, debt]
    path = []
    node = 0
    while tree.children_left[node] != -1:
        feature = tree.feature[node]
        limit = tree.threshold[node]
        yes = values[feature] <= limit
        path.append((node, f"{NAMES[feature]} {values[feature]}k ≤ {limit:g}k?", yes))
        node = tree.children_left[node] if yes else tree.children_right[node]
    label = model.classes_[tree.value[node][0].argmax()]
    return path, node, LABELS[label]


def diagram(model, path, leaf):
    """Return a Graphviz diagram with the active path highlighted."""
    tree = model.tree_
    active = {node for node, _, _ in path} | {leaf}
    lines = ['digraph G {', 'node [shape=box style="rounded,filled" fontcolor="#191d37"];']
    for node in range(tree.node_count):
        feature = tree.feature[node]
        if tree.children_left[node] == -1:
            label = LABELS[model.classes_[tree.value[node][0].argmax()]]
        else:
            label = f"{NAMES[feature]} ≤ {tree.threshold[node]:g}k?"
            for answer, child in [("Yes", tree.children_left[node]), ("No", tree.children_right[node])]:
                color = "#6545eb" if child in active else "#8993aa"
                lines.append(f'{node} -> {child} [label="{answer}" color="{color}"];')
        fill = "#cabfff" if node in active else "#edf0f7"
        lines.append(f'{node} [label="{label}\\n{tree.n_node_samples[node]} cases" fillcolor="{fill}"];')
    return "\n".join(lines + ["}"])
