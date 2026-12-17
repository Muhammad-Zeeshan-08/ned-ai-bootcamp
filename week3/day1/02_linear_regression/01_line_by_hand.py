"""Change one number at a time. Prices are millions of PKR."""
slope = 8  # How much extra for another 1,000 square feet?
intercept = 1  # Where the line starts at size zero


def predict(sqft):
    x = sqft / 1000  # 1,200 square feet becomes 1.2
    return slope * x + intercept


print("Our first guess for 1,200 sq ft:", predict(1200))
squares = []
for size, actual in [(500, 6), (800, 8), (1000, 11), (1500, 15)]:
    guess = predict(size)
    error = guess - actual
    print(size, "sq ft →", guess, "vs", actual, "error", round(error, 2))
    squares.append(error * error)
print("Mean squared error:", round(sum(squares) / len(squares), 3))
# Try slope = 10. Did the average squared mistake shrink?
