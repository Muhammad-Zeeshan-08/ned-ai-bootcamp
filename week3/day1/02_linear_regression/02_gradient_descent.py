"""Teach the line with small corrections. Try running only one step first."""
import numpy as np

# Each position describes the same home in both lists.
x = np.array([500, 800, 1000, 1500]) / 1000
y = np.array([6, 8, 11, 15])
slope, intercept = 8.0, 1.0
rate = 0.2  # How big a step to take


def step(m, b):
    errors = m * x + b - y
    # Each squared error changes at 2 times the error.
    # Changing slope affects larger homes more, so multiply by size too.
    slope_change = np.mean(2 * errors * x)
    intercept_change = np.mean(2 * errors)
    # Move both knobs downhill using the SAME set of mistakes.
    return m - rate * slope_change, b - rate * intercept_change


if __name__ == "__main__":
    for count in range(501):
        if count in [0, 1, 10, 100, 500]:
            errors = slope * x + intercept - y
            print(count, "steps →", round(slope, 3), "× size +", round(intercept, 3),
                  "MSE", round(np.mean(errors ** 2), 4))
        if count < 500:
            slope, intercept = step(slope, intercept)
    print("Prediction for home E:", round(slope * 1.2 + intercept, 2))
