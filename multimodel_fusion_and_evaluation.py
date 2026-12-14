#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Try importing XGBoost, otherwise fallback to RandomForest
try:
    from xgboost import XGBRegressor
    print("XGBoost imported successfully.")
    USE_XGBOOST = True
except ImportError:
    from sklearn.ensemble import RandomForestRegressor
    print("XGBoost not found. Using RandomForest instead.")
    USE_XGBOOST = False

# ==========================================
# 1. LOAD DATA
# ==========================================
print("\nLoading data...")

# Update these filenames to match yours exactly
TRAIN_FILE = 'train.csv'
TEST_FILE = 'test2(test(1)).csv'  # or .csv
IMAGE_FEAT_FILE = 'image_features_fixed.csv'

df_train = pd.read_csv(TRAIN_FILE)
df_features = pd.read_csv(IMAGE_FEAT_FILE)

# Handle Test File (Excel or CSV)
try:
    df_test = pd.read_excel(TEST_FILE)
except:
    df_test = pd.read_csv(TEST_FILE)

print(f"Original Train Shape: {df_train.shape}")
print(f"Original Feature Shape: {df_features.shape}")

# ==========================================
# 2. CRITICAL FIX: REMOVE DUPLICATES & ALIGN IDs
# ==========================================
print("\n--- Cleaning Data ---")

# 1. Ensure IDs are all integers
df_train['id'] = df_train['id'].astype('int64')
df_test['id'] = df_test['id'].astype('int64')
df_features['id'] = df_features['id'].astype('int64')

# 2. REMOVE DUPLICATES from Image Features
# We keep the 'first' occurrence and drop subsequent duplicates
initial_feat_count = len(df_features)
df_features = df_features.drop_duplicates(subset=['id'], keep='first')
dropped_count = initial_feat_count - len(df_features)

print(f"Removed {dropped_count} duplicate rows from image features.")
print(f"Clean Feature Shape: {df_features.shape}")

# 3. Check Intersection
common_ids = set(df_train['id']).intersection(set(df_features['id']))
print(f"Number of Common IDs available for training: {len(common_ids)}")

# ==========================================
# 3. MERGE DATASETS
# ==========================================
print("\n--- Merging Data ---")

# TRAIN MERGE: Inner Join (Only keep rows with both Data + Image)
train_full = pd.merge(df_train, df_features, on='id', how='inner')

# TEST MERGE: Left Join (Keep all test rows, fill missing images with 0)
test_full = pd.merge(df_test, df_features, on='id', how='left')
# Fill missing features in test with 0
feat_cols = [c for c in df_features.columns if c != 'id']
test_full[feat_cols] = test_full[feat_cols].fillna(0)

print(f"Final Training Data Shape: {train_full.shape}")
print(f"Final Test Data Shape:     {test_full.shape}")

# Verification: The shape should now match common_ids (unless train has repeat sales)
# If train_full has 16110 rows, we are GOOD.

# ==========================================
# 4. PREPARE FOR TRAINING
# ==========================================
target = 'price'
# Columns to exclude from features
drop_cols = ['id', 'date', 'price', 'zipcode']

tabular_cols = [c for c in df_train.columns if c not in drop_cols]
all_cols = tabular_cols + feat_cols

X = train_full[all_cols]
y = train_full[target]

# Split for Validation (to calculate RMSE/R2 for your report)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 5. MODEL TRAINING & VALIDATION
# ==========================================
print("\n--- Training Model ---")

if USE_XGBOOST:
    print("Initializing Regularized XGBoost to fix overfitting...")
    model = XGBRegressor(
        n_estimators=800,        # Increased (since we are learning slower)
        learning_rate=0.02,      # Slower learning rate = better generalization
        max_depth=4,             # REDUCED from 6 to 4 (Crucial fix!)
        min_child_weight=5,      # Requires more samples to create a leaf (prevents outliers)
        gamma=0.2,               # Minimum loss reduction to split
        subsample=0.7,           # Randomly sample 70% of rows per tree
        colsample_bytree=0.4,    # Randomly sample 40% of features (good for high-dim image data)
        reg_alpha=0.1,           # L1 Regularization (Lasso)
        reg_lambda=1.0,          # L2 Regularization (Ridge)
        n_jobs=-1,
        random_state=42
    )
else:
    model = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)

# Train on the split
model.fit(X_train, y_train)

# Validate
preds = model.predict(X_val)
rmse = np.sqrt(mean_squared_error(y_val, preds))
r2 = r2_score(y_val, preds)

print(f"\nValidation Results (Train/Val Split):")
print(f"RMSE: ${rmse:,.0f}")
print(f"R² Score: {r2:.4f}")

# ==========================================
# 6. FINAL PREDICTION ON TEST FILE
# ==========================================
print("\n--- Retraining on ALL Data & Predicting Test ---")

# Retrain on full training set (no split)
model.fit(X, y)

# Predict on Test Data
X_test_final = test_full[all_cols]
final_predictions = model.predict(X_test_final)

# Save Submission
submission = pd.DataFrame({
    'id': test_full['id'],
    'predicted_price': final_predictions
})

submission.to_csv('final_predictions.csv', index=False)
print("Predictions saved to 'final_predictions.csv'")

# ==========================================
# 7. FEATURE IMPORTANCE PLOT
# ==========================================
feature_imp = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x='importance', y='feature', data=feature_imp.head(20))
plt.title('Top 20 Features (Multimodal)')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("Feature importance plot saved.")


# In[6]:


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error

def evaluate_model_health(model, X_train, y_train, X_test, y_test):
    # 1. Generate Predictions
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    # 2. Calculate Standard Metrics
    train_r2 = r2_score(y_train, train_preds)
    test_r2 = r2_score(y_test, test_preds)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, train_preds))
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))

    # 3. Calculate Business Metrics (MAPE & Custom Accuracy)
    # MAPE: Mean Absolute Percentage Error (e.g., 0.15 means 15% error)
    test_mape = mean_absolute_percentage_error(y_test, test_preds)
    
    # Custom Accuracy: % of predictions within 10% of actual price
    errors = np.abs((y_test - test_preds) / y_test)
    accuracy_10pct = np.mean(errors < 0.10) * 100
    accuracy_20pct = np.mean(errors < 0.20) * 100

    # ================================
    # PRINT REPORT
    # ================================
    print("------- MODEL HEALTH CHECK -------")
    print(f"Training R²:   {train_r2:.4f}  (Score on data it saw)")
    print(f"Testing R²:    {test_r2:.4f}  (Score on unseen data)")
    print(f"Gap (Overfit): {train_r2 - test_r2:.4f}")
    if (train_r2 - test_r2) > 0.10:
        print(">> WARNING: High Overfitting detected! Try reducing tree depth or increasing regularization.")
    else:
        print(">> Status: Model generalization looks healthy.")
    
    print("\n------- BUSINESS METRICS -------")
    print(f"MAPE (Avg Error %): {test_mape*100:.2f}%")
    print(f"Accuracy (within 10%): {accuracy_10pct:.1f}% of houses predicted correctly")
    print(f"Accuracy (within 20%): {accuracy_20pct:.1f}% of houses predicted correctly")
    
    # ================================
    # VISUALIZATION: RESIDUAL PLOT
    # ================================
    # We want to see if errors are random (good) or have a pattern (bad)
    residuals = y_test - test_preds
    
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Actual vs Predicted
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, test_preds, alpha=0.3, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Actual vs Predicted')
    
    # Plot 2: Residuals
    plt.subplot(1, 2, 2)
    plt.scatter(test_preds, residuals, alpha=0.3, color='crimson')
    plt.axhline(0, color='black', linestyle='--')
    plt.xlabel('Predicted Price')
    plt.ylabel('Error (Actual - Pred)')
    plt.title('Residuals (Errors)')
    
    plt.tight_layout()
    plt.savefig('model_evaluation_plots.png')
    plt.show()

    model = XGBRegressor(
        n_estimators=800,        # Increased (since we are learning slower)
        learning_rate=0.02,      # Slower learning rate = better generalization
        max_depth=4,             # REDUCED from 6 to 4 (Crucial fix!)
        min_child_weight=5,      # Requires more samples to create a leaf (prevents outliers)
        gamma=0.2,               # Minimum loss reduction to split
        subsample=0.7,           # Randomly sample 70% of rows per tree
        colsample_bytree=0.4,    # Randomly sample 40% of features (good for high-dim image data)
        reg_alpha=0.1,           # L1 Regularization (Lasso)
        reg_lambda=1.0,          # L2 Regularization (Ridge)
        n_jobs=-1,
        random_state=42
    )
model.fit(X_train ,y_train)
# --- RUN THE CHECK ---
# Pass your trained model and data variables here
evaluate_model_health(model, X_train, y_train, X_val, y_val)


# In[4]:


overall_accuracy = np.mean(
    np.abs((y_val - preds) / y_val) < 0.20
) * 100

print(f"Overall Accuracy (±20%): {overall_accuracy:.2f}%")


# In[7]:


def evaluate_model_health_regression(
    y_train_real, train_preds_real,
    y_val_real, val_preds_real
):
    # -------------------------------
    # STANDARD METRICS
    # -------------------------------
    train_r2 = r2_score(y_train_real, train_preds_real)
    val_r2   = r2_score(y_val_real, val_preds_real)

    train_rmse = np.sqrt(mean_squared_error(y_train_real, train_preds_real))
    val_rmse   = np.sqrt(mean_squared_error(y_val_real, val_preds_real))

    # -------------------------------
    # BUSINESS METRICS
    # -------------------------------
    mape = mean_absolute_percentage_error(y_val_real, val_preds_real)

    errors = np.abs((y_val_real - val_preds_real) / y_val_real)
    acc_10 = np.mean(errors < 0.10) * 100
    acc_20 = np.mean(errors < 0.20) * 100

    # -------------------------------
    # REPORT
    # -------------------------------
    print("------- MODEL HEALTH CHECK (LOG-PRICE MODEL) -------")
    print(f"Training R²:   {train_r2:.4f}")
    print(f"Validation R²: {val_r2:.4f}")
    print(f"Gap:           {train_r2 - val_r2:.4f}")

    print("\n------- BUSINESS METRICS -------")
    print(f"RMSE: ${val_rmse:,.0f}")
    print(f"MAPE: {mape*100:.2f}%")
    print(f"Accuracy ±10%: {acc_10:.1f}%")
    print(f"Accuracy ±20%: {acc_20:.1f}%")

    # -------------------------------
    # VISUAL CHECK
    # -------------------------------
    residuals = y_val_real - val_preds_real

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.scatter(y_val_real, val_preds_real, alpha=0.3)
    plt.plot([y_val_real.min(), y_val_real.max()],
             [y_val_real.min(), y_val_real.max()], 'r--')
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted")

    plt.subplot(1, 2, 2)
    plt.scatter(val_preds_real, residuals, alpha=0.3)
    plt.axhline(0, color='black', linestyle='--')
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual")
    plt.title("Residuals")

    plt.tight_layout()
    plt.show()


# In[8]:


# Train
model.fit(X_train, y_train_log)

# Predict
train_preds = np.expm1(model.predict(X_train))
val_preds   = np.expm1(model.predict(X_val))

# Evaluate
evaluate_model_health_regression(
    y_train, train_preds,
    y_val,   val_preds
)


# In[ ]:




