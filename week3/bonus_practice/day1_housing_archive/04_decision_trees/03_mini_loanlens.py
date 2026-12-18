"""Select a depth before looking at the test labels."""
from loanlens import load, fit, accuracy, trace

cases = load()
scores = {}
for depth in range(1, 5):
    model = fit(cases, depth)
    scores[depth] = accuracy(model, cases, "validation")
    print(f"Depth {depth}: training {accuracy(model, cases, 'train'):.1%}, "
          f"validation {scores[depth]:.1%}")

# Keep the first (shallowest) winner if two scores tie.
winner = max(scores, key=scores.get)
model = fit(cases, winner)
print("Chosen depth:", winner)
path, leaf, label = trace(model, 90, 20)
for node, question, answer in path:
    print(question, "Yes" if answer else "No")
print("Predicted fictional label:", label)
print("Final test accuracy:", accuracy(model, cases, "test"))
