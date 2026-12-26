# Lab 2: Interactive CLI Ticket Tracker (Class 2)

**Goal:** Practice `if/elif/else`, lists, dicts, comprehensions, functions, and input validation.
**Time Box:** 35 minutes.
**Starting Point:** Review `day1/10_ticket_tracker_combined.py`, then copy it to `my_labs/lab2_cli_tracker.py` and extend it.

---

## Step-by-Step Tasks

1. Copy `day1/10_ticket_tracker_combined.py` to `my_labs/lab2_cli_tracker.py`.
2. Add a new helper function `filter_by_priority(tickets, priority)`:
   - Normalize `priority` with `.strip().lower()`.
   - Validate it is in `VALID_PRIORITIES` (`{"low", "medium", "high"}`); otherwise raise `ValueError`.
   - Use a **list comprehension** to return only matching tickets.
3. Add a second helper function `mark_done(tickets, ticket_id)`:
   - Loop through `tickets` to find the dictionary where `t["id"] == ticket_id`.
   - Set `t["status"] = "done"` and return the updated dictionary.
   - Return `None` if no ticket matches `ticket_id`.
4. Wire both functions into `run_interactive()` as new menu options (`[5] Filter by priority`, `[6] Mark done`, `[7] Quit`).
5. Handle invalid non-numeric ticket IDs in `mark_done` menu input using `try / except ValueError`.

---

## Expected Output

```text
[1] Add ticket  [2] List tickets  [3] Search  [4] Summary  [5] Filter  [6] Mark done  [7] Quit
Choose an option: 5
Priority (low/medium/high): high
#1 [HIGH] (open) Install Python 3.12 and VS Code

Choose an option: 6
Ticket ID to mark done: 1
Updated: #1 [HIGH] (done) Install Python 3.12 and VS Code
```

---

## Check Your Work
- Does entering an invalid priority (e.g., `"urgent"`) print a clean validation error without crashing?
- Does entering `ticket_id = 999` print `"Ticket #999 not found."`?
- Did you avoid mutable default arguments (`items=[]`) in every function signature?
