import numpy as np
import pandas as pd

# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
cols = ["sl", "sw", "pl", "pw", "species"]
df = pd.read_csv(url, names=cols).dropna()

X = df.iloc[:, :4].values

labels, y = np.unique(df["species"], return_inverse=True)
n_classes = len(labels)

# Split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(X))

train = idx[:split]
test = idx[split:]

Xtr, Xte = X[train], X[test]
ytr, yte = y[train], y[test]

# Gini
def gini(y):

    p = np.bincount(y, minlength=n_classes) / len(y)

    return 1 - np.sum(p ** 2)

# Build decision tree
def build_tree(X, y, depth=0, max_depth=5):

    counts = np.bincount(y, minlength=n_classes)

    node = {"class": np.argmax(counts)}

    if depth >= max_depth or len(np.unique(y)) == 1 or len(y) < 2:
        return node

    # Randomly select features at each node
    features = np.random.choice(
        X.shape[1],
        size=min(2, X.shape[1]),
        replace=False
    )

    best_gain = 0
    best = None

    parent = gini(y)

    for j in features:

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

    if best is None:
        return node

    j, threshold = best

    left = X[:, j] <= threshold

    node["feature"] = j
    node["threshold"] = threshold

    node["left"] = build_tree(
        X[left], y[left], depth + 1, max_depth
    )

    node["right"] = build_tree(
        X[~left], y[~left], depth + 1, max_depth
    )

    return node

# Predict one sample
def predict_one(row, node):

    while "feature" in node:

        if row[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]

    return node["class"]

# Train multiple trees
trees = []

n_trees = 25

for i in range(n_trees):

    sample = np.random.choice(
        len(Xtr),
        size=len(Xtr),
        replace=True
    )

    tree = build_tree(
        Xtr[sample],
        ytr[sample],
        max_depth=5
    )

    trees.append(tree)

# Predictions from all trees
votes = np.array([
    [predict_one(row, tree) for row in Xte]
    for tree in trees
])

# Majority voting
pred = []

for i in range(len(Xte)):

    count = np.bincount(
        votes[:, i],
        minlength=n_classes
    )

    pred.append(np.argmax(count))

pred = np.array(pred)

# Results
print("Random Forest Trees:", n_trees)
print("Random Forest Accuracy:", np.mean(pred == yte))
print("Actual:", labels[yte[:10]])
print("Predicted:", labels[pred[:10]])