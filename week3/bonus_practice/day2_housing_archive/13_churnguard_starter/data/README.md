# The telecom snapshot

This project contains 10,000 original synthetic accounts generated with seed 42 by `generate.py`. There are no real customers. You can use and redistribute the sample data in your student project. Credit the NED AI bootcamp starter. The invented patterns teach a workflow and cannot establish how actual subscribers behave.

Each account is active at the end of day 0. Features describe information available through that day. The outcome is observed over days 1–30. There is one row per account. A real service with repeated snapshots would need a time-aware split and checks for overlapping customers and outcome windows.

| Field | Meaning | Use |
| --- | --- | --- |
| account_id | Unique synthetic identifier | Check duplicates, exclude from model |
| region | Central, North or South | Audit groups only |
| tenure_months | Completed months, 1–72 | Input |
| monthly_pkr | Fee in PKR, 600–4,000 | Input, blank allowed. 400 missing fees across the full snapshot |
| contract | Monthly, Annual or Two-year | Input |
| autopay | Yes or No | Input |
| tickets | Support requests in latest 30 days, 0–10 | Input |
| previous_gb | Whole GB used in days −59 through −30, 0–150 | Input |
| current_gb | Whole GB used in days −29 through 0, 0–150 | Input |
| churn | 1 if cancelled in the next 30 days, 0 otherwise | Target only |
| closure_reason | Open or Cancelled after follow-up | Leakage trap, exclude |

The two usage windows describe this customer’s service usage history, including any previous plan. Define a drop as previous minus current. A negative drop means usage increased.

Use `accounts.csv` for training. `new_accounts.csv` contains three unlabeled scenarios. Only the seven inputs belong in prediction requests. The monthly fee column must exist, even when a value is blank. In JSON send null. `invalid.csv` deliberately includes an unsupported contract and negative ticket count on data row 2. The entire batch should be rejected so no row silently disappears.
