# Lab 3: Persistent Ticket Store with OOP & `venv` (Class 3)

**Goal:** Practice `pathlib.Path`, JSON/CSV persistence, `try/except/else/finally`, `@dataclass`, type hints, and virtual environments.
**Time Box:** 30 minutes.
**Starting Point:** Review `day1/11_file_io_basics.py`, `day1/12_oop_basics.py`, and `day1/13_oop_and_persistence.py`, then copy `13_oop_and_persistence.py` to `my_labs/lab3_persistent_store.py`.

---

## Step-by-Step Tasks

1. Create and activate a virtual environment inside `bootcamp/week1/` (or confirm `.venv` is active in your terminal prompt):
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows Git Bash: source .venv/Scripts/activate
   pip install python-dotenv
   ```
2. Copy `day1/13_oop_and_persistence.py` to `my_labs/lab3_persistent_store.py`.
3. Add a method `update_status(self, ticket_id: int, new_status: Status) -> Ticket | None` to `TicketStore`:
   - Call `self.load()`.
   - Find the `Ticket` dataclass matching `ticket_id`.
   - Update `ticket.status = new_status`, call `self.save(tickets)`, and return the updated `Ticket` (or `None` if not found).
4. In `my_labs/`, verify **restart persistence**:
   - Store data at `Path("my_labs/data/tickets.json")`.
   - Run the script once to add 2 tickets and update ticket `#1` to `"done"`.
   - Run a fresh `TicketStore(Path("my_labs/data/tickets.json"))` load and confirm ticket `#1` is still `"done"`.
5. **Corrupt file recovery drill:** Manually edit `my_labs/data/tickets.json` to `{broken json`, run `load()`, and confirm the `except json.JSONDecodeError` handler recovers cleanly instead of crashing.

---

## Expected Output

```text
Reloaded 2 ticket(s) from tickets.json:
  - #1 [high] Configure .venv and .gitignore (done)
  - #2 [medium] Refactor tracker into @dataclass (open)
Exported 2 row(s) to tickets.csv
```

---

## Check Your Work
- Does `TicketStore` use `pathlib.Path` instead of string concatenation for file paths?
- Does `Ticket` use `@dataclass` with type hints and docstrings?
- Does `load()` recover cleanly when `tickets.json` is missing OR contains invalid JSON?
- Remember to remove `my_labs/data/` (or keep `my_labs/` ignored) before committing to Git.
