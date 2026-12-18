"""Start with two questions you can answer without machine learning."""


def shortlist(rent_k, minutes):
    if rent_k <= 60:  # 60k means 60,000 PKR per month.
        if minutes <= 40:
            return "Shortlist"
    return "Skip"


if __name__ == "__main__":
    for rent in [30, 50, 70]:
        for commute in [10, 30, 50]:
            print(rent, "k rent,", commute, "minutes →", shortlist(rent, commute))
    # Try exactly 60k and 40 minutes. Should either limit exclude equality?
