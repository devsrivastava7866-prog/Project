# main.py — Train and Compare Models for Car Price Prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# ---------------------------------------------
# STEP 1: Load Dataset
# ---------------------------------------------
print("🚗 Loading dataset...")
data = pd.read_csv("car_data.csv")

print("✅ Dataset loaded successfully!")
print(data.head())

# ---------------------------------------------
# STEP 2: Feature Engineering
# ---------------------------------------------
print("\n🔧 Feature Engineering...")

# Create car age feature
data['car_age'] = 2025 - data['year']
data.drop('year', axis=1, inplace=True)

# Convert categorical features into dummy variables
data = pd.get_dummies(data, drop_first=True)

print("✅ Features prepared:")
print(data.columns)

# ---------------------------------------------
# STEP 3: Define Input and Target
# ---------------------------------------------
X = data.drop('selling_price', axis=1)
y = data['selling_price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"📊 Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

# ---------------------------------------------
# STEP 4: Train Models
# ---------------------------------------------
print("\n🤖 Training Models...")

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# ---------------------------------------------
# STEP 5: Evaluate Models
# ---------------------------------------------
print("\n📈 Evaluating Models...")

# Predictions
y_pred_lr = lr.predict(X_test)
y_pred_rf = rf.predict(X_test)

# Metrics
r2_lr = r2_score(y_test, y_pred_lr)
r2_rf = r2_score(y_test, y_pred_rf)

rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

print(f"🔹 Linear Regression → R²: {r2_lr:.2f}, RMSE: {rmse_lr:.2f}")
print(f"🔹 Random Forest     → R²: {r2_rf:.2f}, RMSE: {rmse_rf:.2f}")

# ---------------------------------------------
# STEP 6: Model Comparison Visualization
# ---------------------------------------------
models = ['Linear Regression', 'Random Forest']
r2_scores = [r2_lr, r2_rf]
rmses = [rmse_lr, rmse_rf]

plt.figure(figsize=(6,4))
sns.barplot(x=models, y=r2_scores)
plt.title("Model Comparison - R² Score")
plt.ylabel("R² Score")
plt.show()

plt.figure(figsize=(6,4))
sns.barplot(x=models, y=rmses)
plt.title("Model Comparison - RMSE")
plt.ylabel("RMSE")
plt.show()

# ---------------------------------------------
# STEP 7: Actual vs Predicted Plot (Random Forest)
# ---------------------------------------------
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred_rf, color='blue', alpha=0.7)
plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Actual vs Predicted Prices (Random Forest)")
plt.grid(True)
plt.show()

# ---------------------------------------------
# STEP 8: Save Best Model
# ---------------------------------------------
if r2_rf > r2_lr:
    best_model = rf
    print("✅ Random Forest selected as the best model.")
else:
    best_model = lr
    print("✅ Linear Regression selected as the best model.")

joblib.dump({
    "model": best_model,
    "columns": list(X.columns)
}, "car_price_model.pkl")

print("✅ Model and feature names saved successfully!")
print("💾 Model saved as car_price_model.pkl")
print("\n🎉 Training Complete! You can now run ui.py for predictions.")
print("✅ Model trained with features:")
print(list(X.columns))
