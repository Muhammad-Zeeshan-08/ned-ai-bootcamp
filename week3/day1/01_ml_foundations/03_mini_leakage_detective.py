"""Compare two honest guesses with a suspiciously perfect shortcut."""
import pandas as pd
from detective import DATA, compare, leak_demo, mae

homes = pd.read_csv(DATA)
rows = compare(homes)
rows["shortcut"] = leak_demo(rows)
print(rows.round(3).to_string(index=False))
for rule in ["baseline", "size_rule", "shortcut"]:
    print(rule, "mean absolute error (million PKR)", round(mae(rows, rule), 3))
print("Which rule could you use if the seller left the price blank?")
# Fix the choice BEFORE asking for the test answers.
winner = min(["baseline", "size_rule"], key=lambda rule: mae(rows, rule))
print("Chosen on validation:", winner)
print("Final test MAE:", round(mae(compare(homes, "test"), winner), 3))
