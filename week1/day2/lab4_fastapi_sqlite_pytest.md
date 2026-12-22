# Lab 4: FastAPI Endpoint, Parameterized SQLite & `pytest` (Class 4)

**Goal:** Practice Git branching, FastAPI + Pydantic schemas, parameterized SQLite queries, and `pytest` tests using `tmp_path`.
**Time Box:** 30 minutes.
**Starting Point:** From the repository root, run `cd week1/day2/07_ticket_tracker_reference`. With the Day 2 environment active, run `python -m pytest -q test_api.py`. Check that all six existing tests pass before editing.

---

## Step-by-Step Tasks

1. Create a feature branch in Git before editing:
   ```bash
   git checkout -b feat/ticket-stats
   ```
2. In `schemas.py`, add a `TicketStats` Pydantic model:
   - `total: int`
   - `open: int`
   - `in_progress: int`
   - `done: int`
3. In `db.py`, implement `get_ticket_stats(db_path: Path) -> dict[str, int]`:
   - Query `SELECT status, COUNT(*) AS count FROM tickets GROUP BY status`.
   - Build a dictionary initialized with `{"total": 0, "open": 0, "in_progress": 0, "done": 0}` and fill counts from the query rows.
4. In `main.py`, add `GET /tickets/stats` (placed **before** `GET /tickets/{ticket_id}` so FastAPI does not try to parse `"stats"` as an integer `ticket_id`!):
   - `response_model=TicketStats`
   - Returns `db.get_ticket_stats(application.state.db_path)`.
5. In `test_api.py`, write a `pytest` test `test_ticket_stats(tmp_path: Path)` following **Arrange -> Act -> Assert**:
   - **Arrange:** Create 2 `"open"` tickets and update 1 of them to `"done"`.
   - **Act:** Call `client.get("/tickets/stats")`.
   - **Assert:** Status code is `200`, `total == 2`, `open == 1`, `in_progress == 0`, `done == 1`.
6. Run `pytest -v` and inspect `http://127.0.0.1:8000/docs` to verify `/tickets/stats` appears in OpenAPI docs.

---

## Expected Output

```json
{
  "total": 2,
  "open": 1,
  "in_progress": 0,
  "done": 1
}
```

---

## Check Your Work
- Why must `/tickets/stats` be registered above `/tickets/{ticket_id}` in `main.py`?
- Does `pytest -v` pass with zero writes to the real database file (using `tmp_path`)?
- Does `git status` show only code/test changes (no `.db`, `.env`, or `.venv/`)?
