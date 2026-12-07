import numpy as np
import pandas as pd

# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
cols = ["sl", "sw", "pl", "pw", "species"]
df = pd.read_csv(url, names=cols).dropna()

X = df.iloc[:, :4].values

labels, y = np.unique(df["species"], return_inverse=True)

# Split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(X))

train = idx[:split]
test = idx[split:]

Xtr, Xte = X[train], X[test]
ytr, yte = y[train], y[test]

# Gini Index
def gini(y):
    p = np.bincount(y, minlength=len(labels)) / len(y)
    return 1 - np.sum(p ** 2)

# Find best split
def best_split(X, y):

    best_gain = 0
    best = None

    parent = gini(y)

    for j in range(X.shape[1]):

        for threshold in np.unique(X[:, j]):

            left = X[:, j] <= threshold
            right = ~left

            if not left.any() or not right.any():
                continue

            gain = parent - (
                np.mean(left) * gini(y[left]) +
                np.mean(right) * gini(y[right])
            )

            if gain > best_gain:
                best_gain = gain
                best = (j, threshold)

    return best

# Build tree
def build_tree(X, y, depth=0, max_depth=5):

    counts = np.bincount(y, minlength=len(labels))

    node = {"class": np.argmax(counts)}

    if depth >= max_depth or len(np.unique(y)) == 1 or len(y) < 2:
        return node

    split = best_split(X, y)

    if split is None:
        return node

    j, threshold = split

    left = X[:, j] <= threshold

    if not left.any() or left.all():
        return node

    node["feature"] = j
    node["threshold"] = threshold

    node["left"] = build_tree(
        X[left], y[left], depth + 1, max_depth
    )

    node["right"] = build_tree(
        X[~left], y[~left], depth + 1, max_depth
    )

    return node

# Prediction
def predict_one(row, node):

    while "feature" in node:

        if row[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]

    return node["class"]

tree = build_tree(Xtr, ytr, max_depth=5)

pred = np.array([
    predict_one(row, tree) for row in Xte
])

# Results
print("Decision Tree Accuracy:", np.mean(pred == yte))
print("Actual:", labels[yte[:10]])
print("Predicted:", labels[pred[:10]])