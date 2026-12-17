"""Tune on the development pool, then check the chosen pipeline once."""
from tuner import load_pool, search, final_check

experiment, board, baseline, splits = search(load_pool(), [1, 3, 5], ["uniform", "distance"])
print("Median baseline MAE:", round(baseline, 3))
print(board.round(3).to_string(index=False))
print("Search fits:", len(board) * len(splits), "plus one refit")
# Open the separate final file only now.
error, report = final_check(experiment)
print("Final MAE in millions of PKR:", round(error, 3))
print(report.nlargest(3, "absolute_error").round(3).to_string(index=False))
