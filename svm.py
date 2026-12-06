import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train = train_df.iloc[:, :-1]
y_train = train_df.iloc[:, -1]

X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

model = SVC(C=1.0, kernel='rbf')
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall:", recall_score(y_test, y_pred, average='macro'))
print("F1 Score:", f1_score(y_test, y_pred, average='macro'))

C_values = [0.01, 0.1, 1, 10, 100]
accuracies = []

for c in C_values:
    svm = SVC(C=c, kernel='rbf')
    svm.fit(X_train, y_train)
    accuracies.append(accuracy_score(y_test, svm.predict(X_test)))

best_C = C_values[np.argmax(accuracies)]
print("\nOptimal C:", best_C, "| Best Accuracy:", max(accuracies))

plt.plot(C_values, accuracies, marker='o')
plt.xscale('log')
plt.xlabel("Value of C (log scale)")
plt.ylabel("Accuracy")
plt.title("Effect of Hyperparameter C on SVM Accuracy")
plt.show()



# If only 1 dataset given 

# from sklearn.model_selection import train_test_split

# df = pd.read_csv("data.csv")
# X = df.iloc[:, :-1]
# y = df.iloc[:, -1]

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
