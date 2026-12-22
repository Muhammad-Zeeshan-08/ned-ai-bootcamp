# Lab 1: Ticket Effort Estimator (Class 1)

**Goal:** Practice Python variables, numeric type conversion, f-strings, and fixing `TypeError` / `ValueError`.
**Time Box:** 25 minutes.
**Starting Point:** Review `day1/01_variables_and_types.py` through `day1/04_cli_input_basics.py` inside `week1/`.

---

## Step-by-Step Tasks

1. Create a working file `my_labs/lab1_estimator.py` inside `bootcamp/week1/` (create the `my_labs/` folder if needed).
2. Prompt the user with `input()` for:
   - `title`: ticket name (`str`)
   - `raw_hours`: estimated hours (`str` -> convert to `float`)
   - `raw_rate`: hourly rate in PKR (`str` -> convert to `float`)
   - `raw_priority`: priority level (`"low"`, `"medium"`, or `"high"`)
3. Wrap the `float(...)` conversions in `try / except ValueError` so invalid numeric input prints a helpful message and exits cleanly instead of crashing with a traceback.
4. Calculate:
   - `subtotal = hours * rate`
   - `buffer_amount = subtotal * 0.15` (15% engineering buffer)
   - `total = subtotal + buffer_amount`
5. Print a clean, formatted summary using f-strings (`:.1f` for hours and `:,.2f` for PKR currency).
6. **Intentional bug drill:** Temporarily try `"Total: " + total`, read the bottom line of the traceback (`TypeError`), then replace it with an f-string.

---

## Expected Output

```text
Ticket title: Build FastAPI health endpoint
Estimated hours: 3
Hourly rate (PKR): 4000
Priority (low/medium/high): high

=== Estimate Summary ===
Ticket:   Build FastAPI health endpoint [HIGH]
Hours:    3.0 hrs
Subtotal: PKR 12,000.00
Buffer:   PKR 1,800.00 (15%)
Total:    PKR 13,800.00
```

---

## Check Your Work
- Does entering `"abc"` for hours print a friendly error instead of a crash?
- Does `title.strip()` default to `"Untitled ticket"` if the user presses Enter with no text?
- Does every line use f-strings instead of `+` between strings and numbers?
