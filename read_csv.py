import pandas as pd

df = pd.read_csv("data.csv")

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

i = int(input("Enter row index: "))
j = int(input("Enter column index: "))

print("Element xij:", df.iloc[i, j])