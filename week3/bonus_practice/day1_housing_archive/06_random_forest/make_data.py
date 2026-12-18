"""Reproduce the fictional listings. Run from this chapter if needed."""
import csv
from random import Random

from homevote import DATA

if __name__ == "__main__":
    rng = Random(62)
    with DATA.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["home", "sqft", "distance_km", "age_years", "price_m", "split"])
        for split, count in [("train", 72), ("validation", 20), ("test", 20)]:
            for i in range(count):
                size = rng.randrange(600, 1801, 50)
                distance = rng.randint(1, 18)
                age = rng.randint(0, 25)
                # Invented classroom pricing rule with some unexplained variation.
                price = 15 + size / 100 - .5 * distance - .2 * age + rng.uniform(-3, 3)
                writer.writerow([f"{split[:2]}{i+1}", size, distance, age, round(price, 2), split])
