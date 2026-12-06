import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

data = load_breast_cancer()
X = data.data[:, :2]
y = data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

lr = 0.1
epochs = 200

w_bgd = np.zeros(X_train.shape[1])
b_bgd = 0

for i in range(epochs):
    pred = sigmoid(X_train @ w_bgd + b_bgd)
    dw = (X_train.T @ (pred - y_train)) / len(y_train)
    db = np.mean(pred - y_train)
    w_bgd -= lr * dw
    b_bgd -= lr * db

pred_bgd = (sigmoid(X_test @ w_bgd + b_bgd) >= 0.5).astype(int)

print("Batch GD Metrics:")
print("Accuracy:", accuracy_score(y_test, pred_bgd))
print("Precision:", precision_score(y_test, pred_bgd))
print("Recall:", recall_score(y_test, pred_bgd))
print("F1 Score:", f1_score(y_test, pred_bgd))

w_sgd = np.zeros(X_train.shape[1])
b_sgd = 0

for i in range(epochs):
    for j in range(len(X_train)):
        p = sigmoid(X_train[j] @ w_sgd + b_sgd)
        err = p - y_train[j]
        w_sgd -= lr * err * X_train[j]
        b_sgd -= lr * err

pred_sgd = (sigmoid(X_test @ w_sgd + b_sgd) >= 0.5).astype(int)

print("\nStochastic GD Metrics:")
print("Accuracy:", accuracy_score(y_test, pred_sgd))
print("Precision:", precision_score(y_test, pred_sgd))
print("Recall:", recall_score(y_test, pred_sgd))
print("F1 Score:", f1_score(y_test, pred_sgd))

xx, yy = np.meshgrid(
    np.linspace(X_train[:, 0].min() - 1, X_train[:, 0].max() + 1, 100),
    np.linspace(X_train[:, 1].min() - 1, X_train[:, 1].max() + 1, 100)
)
Z = (sigmoid(np.c_[xx.ravel(), yy.ravel()] @ w_bgd + b_bgd) >= 0.5).reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Logistic Regression Decision Boundary")
plt.show()





# df = pd.read_csv("data.csv")
# X = df.iloc[:, :2].values
# y = df.iloc[:, -1].values