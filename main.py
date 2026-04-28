import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

import numpy as np

# -------------------------------
# 1. LOAD DATA
# -------------------------------
columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

data = pd.read_csv("processed.cleveland.data", names=columns)

data.replace("?", pd.NA, inplace=True)
data.dropna(inplace=True)
data = data.apply(pd.to_numeric)

data['target'] = data['target'].apply(lambda x: 1 if x > 0 else 0)

print("Dataset Loaded\n")
print(data.head())

# -------------------------------
# 2. PREPARE DATA
# -------------------------------
X = data.drop('target', axis=1)
y = data['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 3. TRAIN MODELS
# -------------------------------
lr = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier()
svm = SVC()

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)
svm.fit(X_train, y_train)

print("\nModels trained successfully!")

# -------------------------------
# 4. PREDICTIONS
# -------------------------------
lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)
svm_pred = svm.predict(X_test)   # ✅ FIXED

# -------------------------------
# 5. TESTING ACCURACY
# -------------------------------
lr_acc = accuracy_score(y_test, lr_pred)
rf_acc = accuracy_score(y_test, rf_pred)
svm_acc = accuracy_score(y_test, svm_pred)

print("\nTesting Accuracy:")
print("Logistic Regression:", lr_acc)
print("Random Forest:", rf_acc)
print("SVM:", svm_acc)

# -------------------------------
# 6. TRAINING ACCURACY
# -------------------------------
lr_train_acc = accuracy_score(y_train, lr.predict(X_train))
rf_train_acc = accuracy_score(y_train, rf.predict(X_train))
svm_train_acc = accuracy_score(y_train, svm.predict(X_train))

print("\nTraining Accuracy:")
print("Logistic Regression:", lr_train_acc)
print("Random Forest:", rf_train_acc)
print("SVM:", svm_train_acc)

# -------------------------------
# 7. CONFUSION MATRIX (FINAL)
# -------------------------------
cm = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(6,6))

# draw matrix
plt.imshow(cm, cmap='gray')   # ← simple color, no contrast issues

# FORCE BIG TEXT + BACKGROUND BOX
for i in range(2):
    for j in range(2):
        label = ""
        if i == 0 and j == 0:
            label = "TN"
        elif i == 0 and j == 1:
            label = "FP"
        elif i == 1 and j == 0:
            label = "FN"
        elif i == 1 and j == 1:
            label = "TP"

        plt.text(j, i,
                 f"{label}\n{cm[i][j]}",
                 ha='center',
                 va='center',
                 fontsize=18,
                 color='black',
                 bbox=dict(facecolor='white', edgecolor='black'))

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.xticks([0,1], ["No Disease", "Disease"])
plt.yticks([0,1], ["No Disease", "Disease"])

plt.show()
# -------------------------------
# 8. MODEL COMPARISON GRAPH
# -------------------------------
models = ['Logistic Regression', 'Random Forest', 'SVM']
test_accuracies = [lr_acc, rf_acc, svm_acc]

plt.figure()
plt.bar(models, test_accuracies)
plt.title("Model Comparison (Testing Accuracy)")
plt.xlabel("Models")
plt.ylabel("Accuracy")

for i, v in enumerate(test_accuracies):
    plt.text(i, v + 0.01, str(round(v, 2)), ha='center')

plt.show()

# -------------------------------
# 9. TRAIN vs TEST GRAPH
# -------------------------------
train_accuracies = [lr_train_acc, rf_train_acc, svm_train_acc]

x = range(len(models))

plt.figure()
plt.bar(x, train_accuracies, width=0.4, label='Training')
plt.bar([i + 0.4 for i in x], test_accuracies, width=0.4, label='Testing')

plt.xticks([i + 0.2 for i in x], models)
plt.ylabel("Accuracy")
plt.title("Training vs Testing Accuracy")
plt.legend()

plt.show()

# -------------------------------
# 10. FINAL PREDICTION
# -------------------------------
sample = X_test.iloc[[0]]
prediction = rf.predict(sample)

print("\nFinal Prediction using Random Forest:")
print("Disease Detected" if prediction[0] == 1 else "No Disease")