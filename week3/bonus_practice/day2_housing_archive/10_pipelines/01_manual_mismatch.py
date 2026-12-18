"""A forgotten step changes the estimate even though the home is identical."""
# The training sizes have already been scaled from 800–1,400 to 0–1.
clifton = [(1000, 25), (1400, 33)]  # square feet and millions of PKR


def scale(size):
    return (size - 800) / (1400 - 800)


for incoming in [1050, scale(1050)]:
    # Both possible neighbours have the same area as the new home.
    nearest = min(clifton, key=lambda row: abs(scale(row[0]) - incoming))
    print("Input:", round(incoming, 3), "→ closest size:", nearest[0], "→ price:", nearest[1])
# Which comparison used the same units on both sides?
