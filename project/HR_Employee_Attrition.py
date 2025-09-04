# HR Analytics - Predict Employee Attrition

# ===============================
# 1. Import Required Libraries
# ===============================
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree

import shap
import warnings
warnings.filterwarnings("ignore")

# ===============================
# 2. Load Dataset
# ===============================
# Example dataset: IBM HR Analytics (Kaggle)
df = pd.read_csv("HR_Employee_Attrition.csv")

print("First 5 rows of dataset:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nColumns:", df.columns)

# ===============================
# 3. Data Preprocessing
# ===============================

# Check missing values
print("\nMissing Values:\n", df.isnull().sum())

# Drop Employee ID column if exists
if 'EmployeeNumber' in df.columns:
    df.drop("EmployeeNumber", axis=1, inplace=True)

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

print("\nData after encoding:\n", df.head())

# Features and Target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]   # Yes=1, No=0

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize numeric features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# 4. Exploratory Data Analysis (EDA)
# ===============================
plt.figure(figsize=(6,4))
sns.countplot(x="Attrition", data=df)
plt.title("Employee Attrition Count")
plt.show()

plt.figure(figsize=(5,5))
sns.barplot(x="Department", y="Attrition", data=df)
plt.title("Attrition by Department")
plt.show()

# ===============================
# 5. Logistic Regression Model
# ===============================
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

print("\nLogistic Regression Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_log))
print("Classification Report:\n", classification_report(y_test, y_pred_log))

# ===============================
# 6. Decision Tree Model
# ===============================
tree_model = DecisionTreeClassifier(max_depth=5, random_state=42)
tree_model.fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

print("\nDecision Tree Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_tree))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_tree))
print("Classification Report:\n", classification_report(y_test, y_pred_tree))

# Plot Decision Tree
plt.figure(figsize=(15,8))
plot_tree(tree_model, feature_names=df.drop("Attrition", axis=1).columns,
          class_names=["Stay", "Leave"], filled=True)
plt.show()

# ===============================
# 7. Model Explainability with SHAP
# ===============================
explainer = shap.TreeExplainer(tree_model)
shap_values = explainer.shap_values(X_test)

print("\nGenerating SHAP summary plot...")
shap.summary_plot(shap_values, X_test, feature_names=df.drop("Attrition", axis=1).columns)

