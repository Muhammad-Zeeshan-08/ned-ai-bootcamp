"""Work through BudgetCheck's eight validation decisions at a 50% cutoff."""
fits =  [1, 1, 0, 1, 0, 1, 0, 0]
calls = [1, 1, 1, 1, 1, 0, 0, 0]

tp = fn = fp = tn = 0
for actual, call in zip(fits, calls):
    if actual and call:
        tp += 1  # Good call
    elif actual:
        fn += 1  # Miss
    elif call:
        fp += 1  # False alarm
    else:
        tn += 1  # Correct skip

print("              Call  Skip")
print("Fits          ", tp, "   ", fn)
print("Over budget   ", fp, "   ", tn)


def percent(top, bottom):
    # We cannot judge a group that has no members.
    return f"{top / bottom:.1%}" if bottom else "N/A"


print("Accuracy ", percent(tp + tn, len(fits)))
print("Precision", percent(tp, tp + fp))  # Among all calls
print("Recall   ", percent(tp, tp + fn))  # Among affordable homes
print("F1       ", percent(2 * tp, 2 * tp + fp + fn))
# Try calls = [0] * 8 and explain each result.
