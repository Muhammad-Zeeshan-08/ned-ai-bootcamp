"""A shop has receipts for 90 days. What can we learn from them?"""
# Each row has [orders, spending in thousands of PKR].
X = [[1, 1], [2, 3], [3, 2], [7, 7], [8, 9], [9, 8]]
# A later month gave us an answer for each shopper.
y = ["Yes", "No", "No", "Yes", "Yes", "No"]

print("Supervised question: who will return next month?")
for inputs, answer in zip(X, y):
    print(inputs, "→ observed return:", answer)

print("Unsupervised question: which shoppers have similar habits?")
print(X)  # No answer column. Try making two groups by eye.
