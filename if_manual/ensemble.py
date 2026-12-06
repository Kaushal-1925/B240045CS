import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

class Node:
    def __init__(self, feat=None, thresh=None, left=None, right=None, val=None):
        self.feat, self.thresh, self.left, self.right, self.val = feat, thresh, left, right, val

class ManualTree:
    def __init__(self, max_depth=3, max_feats=None):
        self.max_depth = max_depth
        self.max_feats = max_feats

    def fit(self, X, y):
        self.root = self._grow(X, y, 0)

    def _grow(self, X, y, depth):
        if len(np.unique(y)) == 1 or depth >= self.max_depth or len(y) < 2:
            return Node(val=np.bincount(y).argmax())

        n_feats = X.shape[1]
        feats = np.random.choice(n_feats, self.max_feats or n_feats, replace=False)
        best_gini, best_f, best_t = 999, None, None

        for f in feats:
            for t in np.unique(X[:, f]):
                left_y = y[X[:, f] <= t]
                right_y = y[X[:, f] > t]
                if len(left_y) == 0 or len(right_y) == 0:
                    continue
                g_l = 1 - np.sum((np.bincount(left_y) / len(left_y)) ** 2)
                g_r = 1 - np.sum((np.bincount(right_y) / len(right_y)) ** 2)
                gini = (len(left_y) * g_l + len(right_y) * g_r) / len(y)
                if gini < best_gini:
                    best_gini, best_f, best_t = gini, f, t

        if best_f is None:
            return Node(val=np.bincount(y).argmax())

        idx = X[:, best_f] <= best_t
        return Node(best_f, best_t, self._grow(X[idx], y[idx], depth + 1), self._grow(X[~idx], y[~idx], depth + 1))

    def predict(self, X):
        return np.array([self._pred_one(x, self.root) for x in X])

    def _pred_one(self, x, node):
        if node.val is not None:
            return node.val
        return self._pred_one(x, node.left if x[node.feat] <= node.thresh else node.right)

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.3, random_state=42)

# 1. Single Decision Tree
dt = ManualTree(max_depth=4)
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)

# 2. Bagging (15 trees on bootstrap samples)
bag_preds = []
for _ in range(15):
    idx = np.random.choice(len(X_train), len(X_train), replace=True)
    t = ManualTree(max_depth=4)
    t.fit(X_train[idx], y_train[idx])
    bag_preds.append(t.predict(X_test))
pred_bag = (np.mean(bag_preds, axis=0) >= 0.5).astype(int)

# 3. Random Forest (15 trees with random feature subsets)
rf_preds = []
for _ in range(15):
    idx = np.random.choice(len(X_train), len(X_train), replace=True)
    t = ManualTree(max_depth=4, max_feats=int(np.sqrt(X_train.shape[1])))
    t.fit(X_train[idx], y_train[idx])
    rf_preds.append(t.predict(X_test))
pred_rf = (np.mean(rf_preds, axis=0) >= 0.5).astype(int)

# 4. AdaBoost (15 depth-1 decision stumps)
y_ada = np.where(y_train == 0, -1, 1)
w = np.ones(len(X_train)) / len(X_train)
stumps = []
for _ in range(15):
    idx = np.random.choice(len(X_train), len(X_train), replace=True, p=w)
    stump = ManualTree(max_depth=1)
    stump.fit(X_train[idx], y_train[idx])
    p = np.where(stump.predict(X_train) == 0, -1, 1)
    err = np.sum(w[p != y_ada]) + 1e-9
    alpha = 0.5 * np.log((1 - err) / err)
    w *= np.exp(-alpha * y_ada * p)
    w /= np.sum(w)
    stumps.append((alpha, stump))

ada_score = sum(a * np.where(s.predict(X_test) == 0, -1, 1) for a, s in stumps)
pred_ada = (ada_score >= 0).astype(int)

results = {"Decision Tree": pred_dt, "Bagging": pred_bag, "Random Forest": pred_rf, "AdaBoost": pred_ada}
accs = []

for name, pred in results.items():
    acc = accuracy_score(y_test, pred)
    accs.append(acc)
    print(f"--- {name} ---")
    print("Accuracy:", acc)
    print("Precision:", precision_score(y_test, pred, average='macro'))
    print("Recall:", recall_score(y_test, pred, average='macro'))
    print("F1 Score:", f1_score(y_test, pred, average='macro'), "\n")

plt.bar(results.keys(), accs, color=['blue', 'green', 'orange', 'red'])
plt.ylabel("Accuracy")
plt.title("Manual Decision Tree vs Ensemble Classifiers")
plt.show()
