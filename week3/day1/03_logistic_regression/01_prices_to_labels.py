"""Which past homes were within PKR 20 million?"""
prices = [17, 20, 22, 24]  # All four homes are 1,200 square feet.
labels = []
for price in prices:
    fits = price <= 20
    labels.append(int(fits))  # True becomes 1 and False becomes 0.
    print(price, "million →", "Yes" if fits else "No")

# Counting the ones gives the number of Yes answers.
print("Labels:", labels)
print("Share within budget:", sum(labels) / len(labels))
# Try a budget of 19. Which home changes its label?
