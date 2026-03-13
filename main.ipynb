# ============================================
# Food Delivery Time Prediction Project
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ============================================
# Load Dataset
# ============================================

data = pd.read_csv("Food_Delivery_Time_Prediction.csv")

print("\nDataset Preview\n")
print(data.head())

print("\nDataset Info\n")
print(data.info())

# ============================================
# Handle Missing Values
# ============================================

print("\nMissing Values\n")
print(data.isnull().sum())

data.fillna(data.mean(numeric_only=True), inplace=True)

for col in data.select_dtypes(include=['object']).columns:
    data[col].fillna(data[col].mode()[0], inplace=True)

# ============================================
# Encode Categorical Variables
# ============================================

label = LabelEncoder()

for col in data.select_dtypes(include=['object']).columns:
    data[col] = label.fit_transform(data[col])

# ============================================
# Standardize Numerical Data
# ============================================

scaler = StandardScaler()

num_cols = data.select_dtypes(include=['int64','float64']).columns

data[num_cols] = scaler.fit_transform(data[num_cols])

# ============================================
# Exploratory Data Analysis
# ============================================

print("\nStatistical Summary\n")
print(data.describe())

plt.figure(figsize=(10,6))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Scatter Plot

if 'Distance' in data.columns and 'Delivery_Time' in data.columns:

    plt.scatter(data['Distance'], data['Delivery_Time'])
    plt.xlabel("Distance")
    plt.ylabel("Delivery Time")
    plt.title("Distance vs Delivery Time")
    plt.show()

# ============================================
# Feature and Target
# ============================================

if 'Delivery_Time' not in data.columns:
    print("Dataset must contain Delivery_Time column")
    exit()

X = data.drop("Delivery_Time", axis=1)
y = data["Delivery_Time"]

# ============================================
# Train Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================
# Linear Regression Model
# ============================================

print("\nTraining Linear Regression Model...\n")

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

# Evaluation

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Linear Regression Results")
print("-------------------------")
print("MSE :", mse)
print("MAE :", mae)
print("R2 Score :", r2)

# ============================================
# Logistic Regression (Fast vs Delayed)
# ============================================

print("\nTraining Logistic Regression Model...\n")

# Create binary class

median_time = data["Delivery_Time"].median()

data["Delivery_Status"] = data["Delivery_Time"].apply(
    lambda x: 1 if x > median_time else 0
)

X = data.drop(["Delivery_Time","Delivery_Status"], axis=1)
y = data["Delivery_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

log_model = LogisticRegression(max_iter=1000)

log_model.fit(X_train, y_train)

y_pred = log_model.predict(X_test)

# Evaluation

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Logistic Regression Results")
print("---------------------------")
print("Accuracy :", accuracy)
print("Precision :", precision)
print("Recall :", recall)
print("F1 Score :", f1)

# Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()

plt.title("Confusion Matrix")

plt.show()