import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data.csv")
x = df.iloc[:, 0].values
y = df.iloc[:, -1].values

x = (x - np.mean(x)) / np.std(x)

n = len(x)
lr = 0.01
epochs = 100

m_bgd, b_bgd = 0, 0
bgd_cost = []

for i in range(epochs):
    y_pred = m_bgd * x + b_bgd
    dm = (-2/n) * np.sum(x * (y - y_pred))
    db = (-2/n) * np.sum(y - y_pred)

    m_bgd -= lr * dm
    b_bgd -= lr * db
    bgd_cost.append(np.mean((y - y_pred) ** 2))

m_sgd, b_sgd = 0, 0
sgd_cost = []

for i in range(epochs):
    for j in range(n):
        y_pred_j = m_sgd * x[j] + b_sgd
        dm = -2 * x[j] * (y[j] - y_pred_j)
        db = -2 * (y[j] - y_pred_j)

        m_sgd -= lr * dm
        b_sgd -= lr * db

    sgd_cost.append(np.mean((y - (m_sgd * x + b_sgd)) ** 2))

print("BGD -> Slope:", m_bgd, "Intercept:", b_bgd)
print("SGD -> Slope:", m_sgd, "Intercept:", b_sgd)

plt.scatter(x, y, label="Actual Data")
plt.plot(x, m_bgd * x + b_bgd, color="red", label="BGD Line")
plt.plot(x, m_sgd * x + b_sgd, color="green", linestyle="--", label="SGD Line")
plt.xlabel("X (Scaled)")
plt.ylabel("Y")
plt.title("Linear Regression: BGD vs SGD")
plt.legend()
plt.show()

plt.plot(bgd_cost, color="red", label="BGD Cost")
plt.plot(sgd_cost, color="green", linestyle="--", label="SGD Cost")
plt.xlabel("Epochs")
plt.ylabel("Cost (MSE)")
plt.title("Cost Function Convergence")
plt.legend()
plt.show()
