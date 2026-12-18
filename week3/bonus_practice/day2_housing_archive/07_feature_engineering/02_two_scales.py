"""Compare two rulers learned from the same four training ages."""
from statistics import mean, pstdev

from sklearn.preprocessing import MinMaxScaler, StandardScaler

ages = [10, 10, 30, 30]
new_age = 25
# The range runs from 10 to 30.
print("Min-Max:", (new_age - min(ages)) / (max(ages) - min(ages)))
# pstdev divides by the full number of examples, just like StandardScaler.
print("Standardized:", (new_age - mean(ages)) / pstdev(ages))

# Each row has one feature. fit learns the ruler. transform applies it.
train = [[age] for age in ages]
for scaler in [MinMaxScaler(), StandardScaler()]:
    scaler.fit(train)
    print(type(scaler).__name__, scaler.transform([[new_age]])[0, 0])
# Try 40. Why can a new home have a Min-Max value above 1?
