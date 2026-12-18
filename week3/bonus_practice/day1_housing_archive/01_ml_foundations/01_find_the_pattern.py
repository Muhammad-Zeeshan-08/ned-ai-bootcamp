"""Try this before using a library. All prices are millions of PKR."""
# Each pair records (size in square feet, asking price).
examples = [(500, 5), (800, 8), (1000, 10), (1500, 15)]
for size, price in examples:
    print(size, "sq ft costs", price, "million")

# Learn the rate from the examples. We assume one constant price per sq ft.
rates = [price / size for size, price in examples]
rate = sum(rates) / len(rates)
print("Price per square foot in PKR:", round(rate * 1_000_000))
print("Prediction for 1,200 sq ft:", 1200 * rate, "million")
# Try changing one example. Does a single rate still fit every home?
