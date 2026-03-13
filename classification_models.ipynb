import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import roc_curve, auc


# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("Food_Delivery_Time_Prediction.csv")

print("Dataset Shape:", df.shape)
print("Columns:", df.columns)


# -----------------------------
# Handle Missing Values
# -----------------------------

df = df.fillna(df.mean(numeric_only=True))

for col in df.select_dtypes(include='object'):
    df[col].fillna(df[col].mode()[0], inplace=True)


# -----------------------------
# Encode Categorical Variables
# -----------------------------

le = LabelEncoder()

for col in df.select_dtypes(include='object'):
    df[col] = le.fit_transform(df[col])


# -----------------------------
# Create Binary Target
# -----------------------------

df['delivery_status'] = (df['Delivery_Time_min'] > df['Delivery_Time_min'].median()).astype(int)
# -----------------------------
# Features and Target
# -----------------------------

X = df.drop(['Delivery_Time_min', 'delivery_status'], axis=1)
y = df['delivery_status']


# -----------------------------
# Feature Scaling
# -----------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# -----------------------------
# Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


# ======================================================
# Naive Bayes
# ======================================================

nb = GaussianNB()
nb.fit(X_train, y_train)

y_pred_nb = nb.predict(X_test)

print("\n===== Naive Bayes =====")
print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))


# ======================================================
# KNN
# ======================================================

param_grid = {'n_neighbors': range(1, 15)}

grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
grid.fit(X_train, y_train)

knn = grid.best_estimator_

y_pred_knn = knn.predict(X_test)

print("\n===== KNN =====")
print("Best K:", grid.best_params_)
print("Accuracy:", accuracy_score(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn))


# ======================================================
# Decision Tree
# ======================================================

param_grid = {
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10]
}

grid_dt = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5)
grid_dt.fit(X_train, y_train)

dt = grid_dt.best_estimator_

y_pred_dt = dt.predict(X_test)

print("\n===== Decision Tree =====")
print("Best Parameters:", grid_dt.best_params_)
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))


# ======================================================
# Confusion Matrix
# ======================================================

models = {
    "Naive Bayes": y_pred_nb,
    "KNN": y_pred_knn,
    "Decision Tree": y_pred_dt
}

for name, pred in models.items():

    cm = confusion_matrix(y_test, pred)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


# ======================================================
# ROC Curve
# ======================================================

plt.figure()

models_prob = {
    "Naive Bayes": nb.predict_proba(X_test)[:,1],
    "KNN": knn.predict_proba(X_test)[:,1],
    "Decision Tree": dt.predict_proba(X_test)[:,1]
}

for name, prob in models_prob.items():

    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=name + " (AUC=" + str(round(roc_auc,2)) + ")")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()

plt.show()