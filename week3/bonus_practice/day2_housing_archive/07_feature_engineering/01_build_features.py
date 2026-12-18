"""Turn raw housing records into questions a model can use."""
import pandas as pd
from featurelab import DATA

homes = pd.read_csv(DATA)
# Use the listing date so the same row stays the same next year.
homes["age_at_listing"] = homes["listed_year"] - homes["built_year"]
print(homes[["built_year", "listed_year", "age_at_listing"]].head())

# A small illustration. For evaluation, learn the category list on training only.
for area in ["Clifton", "Gulshan", "PECHS"]:
    print(area, [int(area == name) for name in ["Clifton", "Gulshan", "PECHS"]])
# Why would giving these neighbourhoods codes 1, 2 and 3 distort distances?
