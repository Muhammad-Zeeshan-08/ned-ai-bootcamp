"""The same six shoppers and starting positions as the playground."""
from math import dist
from statistics import mean

points = {"A": [1, 1], "B": [2, 3], "C": [3, 2],
          "D": [7, 7], "E": [8, 9], "F": [9, 8]}


def assign(centres):
    groups = [[] for _ in centres]
    for name, point in points.items():
        # Calculate every distance. index picks the first centre in a tie.
        gaps = [dist(point, centre) for centre in centres]
        nearest = gaps.index(min(gaps))
        groups[nearest].append(name)
    return groups


def move(groups):
    new_centres = []
    for group in groups:
        # Average each feature separately.
        orders = mean(points[name][0] for name in group)
        spend = mean(points[name][1] for name in group)
        new_centres.append([orders, spend])
    return new_centres


if __name__ == "__main__":
    centres = [points["A"], points["C"]]  # Try A and F next.
    groups = assign(centres)
    print("First groups:", groups)
    for step in range(1, 21):
        centres = move(groups)
        updated = assign(centres)
        print("Round", step, "centres", centres, "groups", updated)
        if updated == groups:
            print("Nobody moved. Stop here.")
            break
        groups = updated
