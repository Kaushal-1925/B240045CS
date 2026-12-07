
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()
X = iris.data[iris.target != 0][:, [0, 2]]
y = iris.target[iris.target != 0] - 1

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Linear Regression using BGD
m, n = X_train.shape
w = np.zeros(n)
b = 0
lr = 0.03
epochs = 3000

for i in range(epochs):
    y_pred = np.dot(X_train, w) + b
    error = y_pred - y_train

    dw = np.dot(X_train.T, error) / m
    db = np.sum(error) / m

    w -= lr * dw
    b -= lr * db

# Prediction
y_pred = np.dot(X_test, w) + b
y_pred = (y_pred >= 0.5).astype(int)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred) * 100)

# Visualization
xx, yy = np.meshgrid(
    np.arange(X_train[:, 0].min()-1, X_train[:, 0].max()+1, 0.02),
    np.arange(X_train[:, 1].min()-1, X_train[:, 1].max()+1, 0.02)
)

grid = np.c_[xx.ravel(), yy.ravel()]
Z = (np.dot(grid, w) + b >= 0.5).astype(int)
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='coolwarm', edgecolors='black')
plt.title("Linear Regression BGD")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.show()
