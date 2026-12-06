import pandas as pd

df = pd.read_csv("data.csv")

feature = input("Enter categorical feature name: ")

abc = df[df[feature] == "abc"]
xyz = df[df[feature] == "xyz"]

print("Instances in abc:", len(abc))
print("Instances in xyz:", len(xyz))

abc.to_csv("subset_abc.csv", index=False)
xyz.to_csv("subset_xyz.csv", index=False)

print("Subsets saved successfully!")