"""Two homes fit the budget. Eighteen cost too much."""
fits = [1, 1] + [0] * 18
skip_all = [0] * 20
call_five = [1] * 5 + [0] * 15

for strategy in [skip_all, call_five]:
    correct = 0
    found = 0
    # zip pairs each actual answer with the decision for that same home.
    for actual, call in zip(fits, strategy):
        if actual == call:
            correct += 1
        if actual == 1 and call == 1:
            found += 1
    print(f"Accuracy {correct / len(fits):.0%} · found {found} of 2 affordable homes")
# Try calling just the first home. Does higher accuracy mean more homes found?
