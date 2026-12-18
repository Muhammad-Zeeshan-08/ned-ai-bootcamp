"""Compare several choices of K, then describe the groups in original units."""
from shopper import DATA, diagnostics, fit, validate
import pandas as pd

people = validate(pd.read_csv(DATA))
print("Standardized features")
print(diagnostics(people).round(3).to_string(index=False))
for scaled in [False, True]:
    tagged, profiles, inertia, silhouette = fit(people, k=3, scaled=scaled)
    print("Standardization on:", scaled)
    print(profiles.round(2))
    print("Silhouette:", round(silhouette, 3))
    print("Where did S01 and S09 go?")
    print(tagged[tagged.shopper_id.isin(["S01", "S09"])].to_string(index=False))
# Use profiles and shopping context to decide whether these segments are useful.
