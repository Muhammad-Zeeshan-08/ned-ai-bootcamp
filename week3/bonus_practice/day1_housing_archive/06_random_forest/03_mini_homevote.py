"""Choose on validation F1 before using the final twenty homes."""
from homevote import evaluate, load, train

homes = load()
single, _ = train(homes, 1)
models = {"Single tree": single}
for count in [3, 5, 9, 15]:
    _, forest = train(homes, count)
    models[f"Forest of {count}"] = forest

scores = {}
for name, model in models.items():
    measures, _ = evaluate(model, homes, "validation")
    scores[name] = measures["F1"]
    print(name, "validation F1", f"{scores[name]:.1%}")

winner = max(scores, key=scores.get)
print("Chosen using validation:", winner)
final, rows = evaluate(models[winner], homes, "test")
print("Test F1:", f"{final['F1']:.1%}")
print("Cases to investigate:")
print(rows.loc[~rows.correct, ["home", "sqft", "distance_km", "age_years", "fits", "call"]])
