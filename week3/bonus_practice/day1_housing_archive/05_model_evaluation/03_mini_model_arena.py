"""Pick a model and cutoff on validation, then check that pair once."""
from arena import load, train, evaluate

homes = load()
models = train(homes)
# Choose the goal before comparing candidates.
goal = "f1"
candidates = {}
for name, model in models.items():
    for cutoff in [0.30, 0.50, 0.80]:
        scores, rows = evaluate(model, homes, "validation", cutoff)
        print(name, f"{cutoff:.0%}", goal, f"{scores[goal]:.1%}")
        candidates[(name, cutoff)] = scores[goal]

# This sample has a single highest validation F1.
winner, cutoff = max(candidates, key=candidates.get)
print("Selected:", winner, f"at {cutoff:.0%}")
scores, rows = evaluate(models[winner], homes, "test", cutoff)
print(rows[["home", "fits", "call", "result"]].to_string(index=False))
print("Test F1:", f"{scores[goal]:.1%}")
