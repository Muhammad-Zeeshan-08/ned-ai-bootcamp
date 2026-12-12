"""Pure Pandas data cleaning service for the Food Delivery Orders Cleaner app."""

import pandas as pd


def starter_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Starter cleaning pipeline (leaves Lab 2 validation tasks for students to complete)."""
    # Track exact before/after row counts so we never lose data silently
    report = {"raw_rows": len(df)}
    clean = df.copy()

    # Step 1: Remove exact duplicate rows
    rows_before = len(clean)
    clean = clean.drop_duplicates()
    report["duplicates_removed"] = rows_before - len(clean)

    # Step 2: Clean category text ("  fast food " -> "Fast Food")
    trimmed_category = clean["category"].str.strip()
    clean["category"] = trimmed_category.str.title()

    # Step 3: Parse mixed date formats explicitly ("2026-11-05" and "06/11/2026")
    raw_dates = clean["order_date"]
    iso_dates = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    dmy_dates = pd.to_datetime(raw_dates, format="%d/%m/%Y", errors="coerce")
    clean["order_date"] = iso_dates.fillna(dmy_dates)

    # Step 4: Convert order totals to numbers (unparseable text like "N/A" becomes NaN)
    numeric_totals = pd.to_numeric(clean["order_total_pkr"], errors="coerce")
    clean["order_total_pkr"] = numeric_totals
    bad_numeric_count = int(numeric_totals.isna().sum())
    # Targeted drop: only remove rows missing required order_total_pkr (keeps unrated orders!)
    clean = clean.dropna(subset=["order_total_pkr"])
    report["non_numeric_totals_dropped"] = bad_numeric_count

    # Step 5: Strip outer whitespace on city (NOTE: does NOT map KHI/LHR/ISB yet — Lab 2 Task 1!)
    clean["city"] = clean["city"].str.strip()

    # =========================================================================
    # STUDENT LAB 2 WORKSPACE (Fill in the TODOs below, then re-run the app!)
    # =========================================================================

    # TODO (Lab 2 - Task 1): Normalize messy city abbreviations into 3 clean names
    # Hint:
    #   city_map = {
    #       "karachi": "Karachi", "khi": "Karachi",
    #       "lahore": "Lahore",   "lhr": "Lahore",
    #       "islamabad": "Islamabad", "isb": "Islamabad",
    #   }
    #   clean["city"] = clean["city"].str.lower().map(city_map)

    # TODO (Lab 2 - Task 2): Drop negative prices (<= 0) and extreme IQR outliers (> Q3 + 1.5 * IQR)
    # Hint:
    #   negative_count = int((clean["order_total_pkr"] <= 0).sum())
    #   clean = clean[clean["order_total_pkr"] > 0]
    #   report["negative_totals_dropped"] = negative_count
    #
    #   q1 = clean["order_total_pkr"].quantile(0.25)
    #   q3 = clean["order_total_pkr"].quantile(0.75)
    #   upper_limit = q3 + 1.5 * (q3 - q1)
    #   outlier_count = int((clean["order_total_pkr"] > upper_limit).sum())
    #   clean = clean[clean["order_total_pkr"] <= upper_limit]
    #   report["outlier_totals_dropped"] = outlier_count

    # TODO (Lab 2 - Task 3): Fix out-of-range ratings (< 1.0 or > 5.0) WITHOUT dropping unrated orders
    # Hint:
    #   ratings = clean["delivery_rating"]
    #   invalid_mask = ratings.notna() & ((ratings < 1.0) | (ratings > 5.0))
    #   clean.loc[invalid_mask, "delivery_rating"] = pd.NA
    #   report["invalid_ratings_nulled"] = int(invalid_mask.sum())

    report["clean_rows"] = len(clean)
    return clean, report
