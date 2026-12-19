"""07: Collections (list, tuple, dict, set), slicing, and comprehensions."""

# 1. list (ordered, mutable) & slicing [start:stop:step]
print("=== 1. Lists & Slicing ===")
codes = ["T1", "T2", "T3", "T4", "T5"]
#print("length - before:", len(codes)) 
codes.append("T6")
#print("length - after:", len(codes))
## last item (negative index counts from the end)
#print("first:", codes[0], "| last:", codes[-1])
print("top 3:", codes[0:3], "| recent 2:", codes[-2:])

# When you leave start and stop blank with step = 2:
#   Start defaults to index 0 -> grabs 'T1'.
#   Step = 2 jumps from index 0 to 0 + 2 = 2 -> grabs 'T3' (skipping 'T2').
#   Jumps from index 2 to 2 + 2 = 4 -> grabs 'T5' (skipping 'T4').
#   Next jump would be 4 + 2 = 6, which is past the end of the list, so slicing stops. 
#   Result = ['T1', 'T3', 'T5'] (every other item starting from the first).
print("every other:", codes[::2])

# When you leave start and stop blank with negative step = -3 (moving backward):
#   Start defaults to the end of the list (index 5) -> grabs 'T6'.
#   Step = -3 jumps backward from index 5 to 5 + (-3) = 2 -> grabs 'T3' (skipping indices 4 and 3).
#   Next jump would be 2 + (-3) = -1, which is past the start of the list, so slicing stops.
#   Result = ['T6', 'T3'] (starting from the last item and stepping backward by 3).
print("every 3rd from end:", codes[::-3])  # step = -3 jumps backwards
print("every 3rd from end:", codes[-1::-3])  # same as above, but more explicit

# step = -1 reverses the list
print("reverse:", codes[::-1]) 
print("reverse:", codes[-1::-1])  # same as above, but more explicit
print("reverse - excluding first:", codes[-1:0:-1])  # same as above, but stops before index 0


# slicing does NOT mutate the original list
print("original list:", codes)  

# Mutation: lists are mutable, so you can change them in place.
codes[0] = "T0"  # change first item
print("after mutation:", codes)

# 2. tuple (ordered, IMMUTABLE: great for fixed constants, records, and coordinates)
VALID_PRIORITIES = ("low", "medium", "high")
print("\n=== 2. Tuple Operations ===")
print("Allowed priorities:", VALID_PRIORITIES)
print("first:", VALID_PRIORITIES[0], "| last:", VALID_PRIORITIES[-1], "| slice:", VALID_PRIORITIES[:2])
print("len:", len(VALID_PRIORITIES), "| has 'high'?", "high" in VALID_PRIORITIES)
print("count('low'):", VALID_PRIORITIES.count("low"), "| index('medium'):", VALID_PRIORITIES.index("medium"))

# Immutability: once created, you CANNOT change, append, or remove items
# VALID_PRIORITIES[0] = "urgent"   # TypeError: 'tuple' object does not support item assignment

# Unpacking works on tuples, lists, or any iterable (counts must match, else ValueError!)
task = ("FastAPI", 4)
task_name, hours = task
print(f"Unpacked tuple: {task_name} takes {hours} hrs")

# Unpacking a list works the exact same way
role, level = ["Engineer", "Senior"]
print(f"Unpacked list : {level} {role}")

# Uncomment either line to show count-mismatch ValueError in class:
# x, y, z = [1, 2]     # ValueError: not enough values to unpack (expected 3, got 2)
# x, y = [1, 2, 3]     # ValueError: too many values to unpack (expected 2)

# Star (*) unpacking gathers remaining items into a list (like JS `[first, ...rest]`)
first_code, *middle_codes, last_code = ["T1", "T2", "T3", "T4"]
first_code, *rest_codes = ["T1", "T2", "T3", "T4"]
print("Star unpack:", first_code, "|", middle_codes, "|", last_code)
print("Star unpack:", first_code, "|", rest_codes)  # rest_codes is a list of the remaining items

# Swap two variables cleanly without a temporary variable
a, b = 10, 20
a, b = b, a
print("Swapped:", a, b)

# Tuples work as dictionary keys (lists raise TypeError because they are mutable!)
scores_by_coord = {
    (0, 0): 10, 
    (0, 1): 25
}
print("Tuple as dict key (0, 1):", scores_by_coord[(0, 1)])

# Gotcha: a 1-item tuple MUST have a trailing comma!
single_tuple = ("only_one",)       # tuple
not_a_tuple = ("only_one")         # just a plain str inside parentheses
print("with comma:", type(single_tuple), "| without comma:", type(not_a_tuple))

# Subtle gotcha: a tuple cannot be reassigned, BUT a mutable list inside it CAN still be modified!
team_bundle = ("team_a", ["T1", "T2"])
# team_bundle[0] = "team_b"        # TypeError: tuple itself is immutable
team_bundle[1].append("T3")        # Works! The inner list is still mutable
print("Tuple with mutated inner list:", team_bundle)

# 3. dict (key -> value) with safe .get()
print("\n=== 3. Dict & .get() ===")
ticket = {
    "id": 1, 
    "title": "Add health route", 
    "priority": "high", 
    "done": False
}
print("title   :", ticket["title"])
print("assignee:", ticket.get("assignee", "Unassigned"))  # safe fallback, no KeyError

# Dict keys do NOT have to be strings: any immutable/hashable type works (int, str, tuple)
tickets_by_id = {101: "Fix login timeout", 102: "Add unit tests"}
print("int key 101:", tickets_by_id[101])
# bad_dict = {["a", "b"]: 1}   # TypeError: unhashable type: 'list' (lists are mutable!)

# 4. set (unique items, fast membership test)
print("\n=== 4. Set ===")
tags = {"api", "backend", "api", "sql"}
print("unique tags:", tags, "| has 'api'?", "api" in tags)

# 5. List & Dict comprehensions (plain Python equivalent of filter + map)
print("\n=== 5. Comprehensions ===")
tickets = [
    {"id": 1, "title": "Setup repo", "done": True},
    {"id": 2, "title": "Fix 500 bug", "done": False},
    {"id": 3, "title": "Add tests", "done": False},
]

open_titles = [t["title"] for t in tickets if not t["done"]]
title_by_id = {t["id"]: t["title"] for t in tickets}
print("open_titles:", open_titles)
print("title_by_id:", title_by_id)