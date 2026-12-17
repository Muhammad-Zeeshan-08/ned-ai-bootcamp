"""Choose a calling strategy before opening the final eight answers."""
from budget import load, report, train_model

homes = load()
model = train_model(homes)
for cutoff in [0.30, 0.50, 0.80]:
    rows = report(model, homes, "validation", cutoff)
    print(f"Cutoff {cutoff:.0%} · {rows.shortlist.sum()} calls")
    print(rows.result.value_counts().to_string())

# Example goal: calls are cheap, so avoid missing affordable homes.
chosen = 0.30
final = report(model, homes, "test", chosen)
print("Final check for the chosen cutoff:")
print(final.round(3).to_string(index=False))
print("Accuracy:", (final.result == "Correct").mean())
