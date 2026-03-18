"""
LABWORK 1 — REAL ESTATE PRICE PREDICTION USING LINEAR REGRESSION
----------------------------------------------------------------
This script completes all required tasks:
1) Data loading & cleaning
2) Simple Linear Regression (House Age)
3) Correlation analysis
4) Two additional simple regressions
5) Multiple Linear Regression (all features)
6) Model evaluation & comparison

Student: <YOUR FULL NAME>
"""

# ============================
# 1. IMPORT LIBRARIES
# ============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ============================
# 1.1 CREATE OUTPUT DIRECTORIES
# ============================
output_dirs = ['task1', 'task2', 'task3', 'task4', 'model_comparison']
for dir_name in output_dirs:
    os.makedirs(dir_name, exist_ok=True)
print("✓ Output directories created successfully")


# ============================
# 2. LOAD DATASET
# ============================
# Make sure "Real estate.csv" is in the same folder as this script

df = pd.read_csv('Real estate.csv')

print("\nFirst 5 rows of dataset:\n", df.head())

# ============================
# 3. DATA CLEANING & INSPECTION
# ============================
print("\n================ TASK 1: DATA CLEANING & SPLITTING ================")
print("\nOriginal dataset shape:", df.shape)
print("\nMissing values in each column:\n", df.isnull().sum())
print("\nStatistical summary:\n", df.describe())

# Clean data by removing rows with missing values
df = df.dropna()
print("\nCleaned dataset shape:", df.shape)
print("\nFirst 5 rows of cleaned dataset:\n", df.head())

# Export cleaned dataset
df.to_csv('task1/Real_estate_cleaned.csv', index=False)
print("\n✓ Cleaned dataset saved to 'task1/Real_estate_cleaned.csv'")

# Split into features (X) and target (y)
X = df.drop(columns=['Y house price of unit area'])
y = df['Y house price of unit area']

# Split dataset into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {len(X_train)} samples")
print(f"Testing set size: {len(X_test)} samples")

# Export train and test sets
train_data = pd.concat([X_train, y_train], axis=1)
test_data = pd.concat([X_test, y_test], axis=1)

train_data.to_csv('task1/train_set.csv', index=False)
test_data.to_csv('task1/test_set.csv', index=False)

print("✓ Training set saved to 'task1/train_set.csv'")
print("✓ Testing set saved to 'task1/test_set.csv'")
print("\n" + "="*70)


# ============================
# 4. TASK 2 — SIMPLE LINEAR REGRESSION
#    Feature: House Age
# ============================
print("\n================ TASK 2: SIMPLE LINEAR REGRESSION (HOUSE AGE) ================")

# Use House Age feature from pre-split data
X_train_age = X_train[['X2 house age']]
X_test_age = X_test[['X2 house age']]

# Train model
model_age = LinearRegression()
model_age.fit(X_train_age, y_train)

# Predictions
y_pred_age = model_age.predict(X_test_age)

# Evaluation metrics
rmse_age = np.sqrt(mean_squared_error(y_test, y_pred_age))
mae_age = mean_absolute_error(y_test, y_pred_age)
r2_age = r2_score(y_test, y_pred_age)

# Print results
print(f"RMSE: {rmse_age:.4f}")
print(f"MAE: {mae_age:.4f}")
print(f"R²: {r2_age:.4f}")
print(f"Regression Equation: Price = {model_age.coef_[0]:.4f} * Age + {model_age.intercept_:.4f}")

# Export Task 2 results to file
with open('task2/task2_results.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("TASK 2: SIMPLE LINEAR REGRESSION (HOUSE AGE)\n")
    f.write("="*70 + "\n\n")
    f.write(f"Regression Equation: Price = {model_age.coef_[0]:.4f} * Age + {model_age.intercept_:.4f}\n\n")
    f.write("Model Performance on Test Set:\n")
    f.write(f"  RMSE (Root Mean Squared Error): {rmse_age:.4f}\n")
    f.write(f"  MAE (Mean Absolute Error):      {mae_age:.4f}\n")
    f.write(f"  R² (R-squared):                 {r2_age:.4f}\n\n")
    f.write(f"Training samples: {len(X_train_age)}\n")
    f.write(f"Testing samples:  {len(X_test_age)}\n")

# Export predictions vs actual for test set
age_results = pd.DataFrame({
    'House_Age': X_test_age['X2 house age'].values,
    'Actual_Price': y_test.values,
    'Predicted_Price': y_pred_age,
    'Error': y_test.values - y_pred_age
})
age_results.to_csv('task2/task2_predictions.csv', index=False)

print("✓ Results saved to 'task2/task2_results.txt'")
print("✓ Predictions saved to 'task2/task2_predictions.csv'")

# Plot regression line with actual data points
plt.figure(figsize=(10, 6))

# Plot training data (lighter color to show full dataset)
plt.scatter(X_train_age, y_train, color='lightblue', alpha=0.5, label='Training Data', s=30)

# Plot test data (highlighted)
plt.scatter(X_test_age, y_test, color='blue', alpha=0.8, label='Test Data (Actual)', s=50)

# Plot regression line
X_line = np.linspace(X_train_age.values.min(), X_test_age.values.max(), 100).reshape(-1,1)
X_line_df = pd.DataFrame(X_line, columns=['X2 house age'])
Y_line = model_age.predict(X_line_df)
plt.plot(X_line, Y_line, color='red', linewidth=2, label='Regression Line')

plt.xlabel('House Age (years)')
plt.ylabel('House Price (per unit area)')
plt.title('Task 2: Simple Linear Regression — House Age vs Price')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save plot
plt.savefig('task2/task2_plot.png', dpi=300, bbox_inches='tight')
print("✓ Plot saved to 'task2/task2_plot.png'")

plt.show()


# ============================
# 5. TASK 3 — CORRELATION ANALYSIS
# ============================
print("\n================ TASK 3: CORRELATION ANALYSIS ================")

# Calculate correlations with house price
correlations = df.corr()['Y house price of unit area'].sort_values(ascending=False)
print("\nCorrelation with House Price:")
print(correlations)

# Save correlation values
with open('task3/task3_correlation_analysis.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("TASK 3: CORRELATION ANALYSIS\n")
    f.write("="*70 + "\n\n")
    f.write("Correlation of each feature with House Price:\n")
    f.write("-"*70 + "\n")
    for feature, corr_value in correlations.items():
        f.write(f"{feature:45s}: {corr_value:7.4f}\n")
    f.write("\n" + "="*70 + "\n")
    f.write("SELECTED FEATURES FOR SIMPLE REGRESSION:\n")
    f.write("="*70 + "\n\n")
    f.write("Feature 1: X3 distance to the nearest MRT station\n")
    f.write(f"  Correlation: {correlations['X3 distance to the nearest MRT station']:.4f}\n")
    f.write("  Reason: Strong negative correlation - closer to MRT = higher price\n\n")
    f.write("Feature 2: X4 number of convenience stores\n")
    f.write(f"  Correlation: {correlations['X4 number of convenience stores']:.4f}\n")
    f.write("  Reason: Positive correlation - more stores = higher price\n")

print("✓ Correlation analysis saved to 'task3/task3_correlation_analysis.txt'")

# Plot and save correlation heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.3f', center=0)
plt.title('Task 3: Correlation Heatmap - All Features vs House Price')
plt.tight_layout()
plt.savefig('task3/task3_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Correlation heatmap saved to 'task3/task3_correlation_heatmap.png'")
plt.show()


# ============================
# 6. TASK 3 — ADDITIONAL FEATURE 1
#    Feature: Distance to MRT
# ============================
print("\n================ TASK 3: SIMPLE REGRESSION (DISTANCE TO MRT) ================")

# Use MRT Distance feature from pre-split data
X_train_mrt = X_train[['X3 distance to the nearest MRT station']]
X_test_mrt = X_test[['X3 distance to the nearest MRT station']]

model_mrt = LinearRegression()
model_mrt.fit(X_train_mrt, y_train)
y_pred_mrt = model_mrt.predict(X_test_mrt)

rmse_mrt = np.sqrt(mean_squared_error(y_test, y_pred_mrt))
mae_mrt = mean_absolute_error(y_test, y_pred_mrt)
r2_mrt = r2_score(y_test, y_pred_mrt)

print(f"RMSE: {rmse_mrt:.4f}")
print(f"MAE: {mae_mrt:.4f}")
print(f"R²: {r2_mrt:.4f}")
print(f"Equation: Price = {model_mrt.coef_[0]:.6f} * Distance + {model_mrt.intercept_:.4f}")

# Export MRT Distance results
with open('task3/task3_mrt_results.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("TASK 3 - FEATURE 1: SIMPLE LINEAR REGRESSION (MRT DISTANCE)\n")
    f.write("="*70 + "\n\n")
    f.write(f"Regression Equation: Price = {model_mrt.coef_[0]:.6f} * Distance + {model_mrt.intercept_:.4f}\n\n")
    f.write("Model Performance on Test Set:\n")
    f.write(f"  RMSE (Root Mean Squared Error): {rmse_mrt:.4f}\n")
    f.write(f"  MAE (Mean Absolute Error):      {mae_mrt:.4f}\n")
    f.write(f"  R² (R-squared):                 {r2_mrt:.4f}\n\n")
    f.write(f"Training samples: {len(X_train_mrt)}\n")
    f.write(f"Testing samples:  {len(X_test_mrt)}\n")

# Export MRT predictions
mrt_results = pd.DataFrame({
    'MRT_Distance': X_test_mrt['X3 distance to the nearest MRT station'].values,
    'Actual_Price': y_test.values,
    'Predicted_Price': y_pred_mrt,
    'Error': y_test.values - y_pred_mrt
})
mrt_results.to_csv('task3/task3_mrt_predictions.csv', index=False)

print("✓ MRT results saved to 'task3/task3_mrt_results.txt'")
print("✓ MRT predictions saved to 'task3/task3_mrt_predictions.csv'")

# Plot regression with all data points
plt.figure(figsize=(10, 6))

# Plot training data
plt.scatter(X_train_mrt, y_train, color='lightblue', alpha=0.5, label='Training Data', s=30)

# Plot test data
plt.scatter(X_test_mrt, y_test, color='blue', alpha=0.8, label='Test Data (Actual)', s=50)

# Plot regression line
X_line = np.linspace(X_train_mrt.values.min(), X_test_mrt.values.max(), 100).reshape(-1,1)
X_line_df = pd.DataFrame(X_line, columns=['X3 distance to the nearest MRT station'])
Y_line = model_mrt.predict(X_line_df)
plt.plot(X_line, Y_line, color='red', linewidth=2, label='Regression Line')

plt.xlabel('Distance to Nearest MRT Station (meters)')
plt.ylabel('House Price (per unit area)')
plt.title('Task 3 - Feature 1: Simple Linear Regression — MRT Distance vs Price')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save plot
plt.savefig('task3/task3_mrt_plot.png', dpi=300, bbox_inches='tight')
print("✓ MRT plot saved to 'task3/task3_mrt_plot.png'")

plt.show()


# ============================
# 7. TASK 3 — ADDITIONAL FEATURE 2
#    Feature: Number of Convenience Stores
# ============================
print("\n================ TASK 3: SIMPLE REGRESSION (CONVENIENCE STORES) ================")

# Use Convenience Stores feature from pre-split data
X_train_store = X_train[['X4 number of convenience stores']]
X_test_store = X_test[['X4 number of convenience stores']]

model_store = LinearRegression()
model_store.fit(X_train_store, y_train)
y_pred_store = model_store.predict(X_test_store)

rmse_store = np.sqrt(mean_squared_error(y_test, y_pred_store))
mae_store = mean_absolute_error(y_test, y_pred_store)
r2_store = r2_score(y_test, y_pred_store)

print(f"RMSE: {rmse_store:.4f}")
print(f"MAE: {mae_store:.4f}")
print(f"R²: {r2_store:.4f}")
print(f"Equation: Price = {model_store.coef_[0]:.4f} * Stores + {model_store.intercept_:.4f}")

# Export Convenience Stores results
with open('task3/task3_stores_results.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("TASK 3 - FEATURE 2: SIMPLE LINEAR REGRESSION (CONVENIENCE STORES)\n")
    f.write("="*70 + "\n\n")
    f.write(f"Regression Equation: Price = {model_store.coef_[0]:.4f} * Stores + {model_store.intercept_:.4f}\n\n")
    f.write("Model Performance on Test Set:\n")
    f.write(f"  RMSE (Root Mean Squared Error): {rmse_store:.4f}\n")
    f.write(f"  MAE (Mean Absolute Error):      {mae_store:.4f}\n")
    f.write(f"  R² (R-squared):                 {r2_store:.4f}\n\n")
    f.write(f"Training samples: {len(X_train_store)}\n")
    f.write(f"Testing samples:  {len(X_test_store)}\n")

# Export Stores predictions
stores_results = pd.DataFrame({
    'Num_Convenience_Stores': X_test_store['X4 number of convenience stores'].values,
    'Actual_Price': y_test.values,
    'Predicted_Price': y_pred_store,
    'Error': y_test.values - y_pred_store
})
stores_results.to_csv('task3/task3_stores_predictions.csv', index=False)

print("✓ Stores results saved to 'task3/task3_stores_results.txt'")
print("✓ Stores predictions saved to 'task3/task3_stores_predictions.csv'")

# Plot regression with all data points
plt.figure(figsize=(10, 6))

# Plot training data
plt.scatter(X_train_store, y_train, color='lightgreen', alpha=0.5, label='Training Data', s=30)

# Plot test data
plt.scatter(X_test_store, y_test, color='green', alpha=0.8, label='Test Data (Actual)', s=50)

# Plot regression line
X_line = np.linspace(X_train_store.values.min(), X_test_store.values.max(), 100).reshape(-1,1)
X_line_df = pd.DataFrame(X_line, columns=['X4 number of convenience stores'])
Y_line = model_store.predict(X_line_df)
plt.plot(X_line, Y_line, color='red', linewidth=2, label='Regression Line')

plt.xlabel('Number of Convenience Stores')
plt.ylabel('House Price (per unit area)')
plt.title('Task 3 - Feature 2: Simple Linear Regression — Convenience Stores vs Price')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save plot
plt.savefig('task3/task3_stores_plot.png', dpi=300, bbox_inches='tight')
print("✓ Stores plot saved to 'task3/task3_stores_plot.png'")

plt.show()


# ============================
# 8. TASK 4 — MULTIPLE LINEAR REGRESSION
#    All features
# ============================
print("\n================ TASK 4: MULTIPLE LINEAR REGRESSION (ALL FEATURES) ================")

# Use all features from pre-split data (already split in Task 1)
model_multi = LinearRegression()
model_multi.fit(X_train, y_train)
y_pred_multi = model_multi.predict(X_test)

rmse_multi = np.sqrt(mean_squared_error(y_test, y_pred_multi))
mae_multi = mean_absolute_error(y_test, y_pred_multi)
r2_multi = r2_score(y_test, y_pred_multi)

print(f"RMSE: {rmse_multi:.4f}")
print(f"MAE: {mae_multi:.4f}")
print(f"R²: {r2_multi:.4f}")

# Display feature coefficients
print("\nFeature Coefficients:")
for i, col in enumerate(X_train.columns):
    print(f"  {col:45s}: {model_multi.coef_[i]:10.6f}")
print(f"  {'Intercept':45s}: {model_multi.intercept_:10.6f}")

# Export Task 4 results
with open('task4/task4_results.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("TASK 4: MULTIPLE LINEAR REGRESSION (ALL FEATURES)\n")
    f.write("="*70 + "\n\n")
    
    # Write equation
    f.write("Regression Equation:\n")
    f.write("Price = ")
    for i, col in enumerate(X_train.columns):
        f.write(f"{model_multi.coef_[i]:.6f} * {col}")
        if i < len(X_train.columns) - 1:
            f.write(" + \n        ")
    f.write(f" + \n        {model_multi.intercept_:.6f}\n\n")
    
    # Write feature coefficients
    f.write("Feature Coefficients:\n")
    f.write("-"*70 + "\n")
    for i, col in enumerate(X_train.columns):
        f.write(f"{col:45s}: {model_multi.coef_[i]:10.6f}\n")
    f.write(f"{'Intercept':45s}: {model_multi.intercept_:10.6f}\n\n")
    
    # Write performance metrics
    f.write("="*70 + "\n")
    f.write("Model Performance on Test Set:\n")
    f.write("="*70 + "\n")
    f.write(f"  RMSE (Root Mean Squared Error): {rmse_multi:.4f}\n")
    f.write(f"  MAE (Mean Absolute Error):      {mae_multi:.4f}\n")
    f.write(f"  R² (R-squared):                 {r2_multi:.4f}\n\n")
    f.write(f"Training samples: {len(X_train)}\n")
    f.write(f"Testing samples:  {len(X_test)}\n")

# Export predictions
multi_results = pd.DataFrame({
    'Actual_Price': y_test.values,
    'Predicted_Price': y_pred_multi,
    'Error': y_test.values - y_pred_multi,
    'Absolute_Error': np.abs(y_test.values - y_pred_multi)
})
# Add all feature values
for col in X_test.columns:
    multi_results[col] = X_test[col].values

multi_results.to_csv('task4/task4_predictions.csv', index=False)

print("✓ Results saved to 'task4/task4_results.txt'")
print("✓ Predictions saved to 'task4/task4_predictions.csv'")

# Plot 1: Actual vs Predicted over sample indices
plt.figure(figsize=(12, 6))
plt.scatter(range(len(y_test)), y_test, color='blue', label='Actual Prices', alpha=0.7, s=60)
plt.scatter(range(len(y_test)), y_pred_multi, color='red', label='Predicted Prices', alpha=0.7, s=60, marker='x')
plt.plot(range(len(y_test)), y_test, color='blue', linestyle='--', alpha=0.2, linewidth=1)
plt.plot(range(len(y_test)), y_pred_multi, color='red', linestyle='--', alpha=0.2, linewidth=1)
plt.xlabel('Sample Index (Test Set)')
plt.ylabel('House Price (per unit area)')
plt.title('Task 4: Multiple Linear Regression — Actual vs Predicted Prices')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('task4/task4_plot_samples.png', dpi=300, bbox_inches='tight')
print("✓ Sample plot saved to 'task4/task4_plot_samples.png'")
plt.show()

# Plot 2: Predicted vs Actual scatter (perfect prediction line)
plt.figure(figsize=(10, 8))
plt.scatter(y_pred_multi, y_test, alpha=0.6, s=60, edgecolors='black', linewidth=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Predicted Prices')
plt.ylabel('Actual Prices')
plt.title('Task 4: Multiple Regression — Predicted vs Actual\n(Points closer to red line = better predictions)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('task4/task4_plot_scatter.png', dpi=300, bbox_inches='tight')
print("✓ Scatter plot saved to 'task4/task4_plot_scatter.png'")
plt.show()

# Plot 3: Residuals plot
residuals = y_test.values - y_pred_multi
plt.figure(figsize=(10, 6))
plt.scatter(y_pred_multi, residuals, alpha=0.6, s=60, edgecolors='black', linewidth=0.5)
plt.axhline(y=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
plt.xlabel('Predicted Prices')
plt.ylabel('Residuals (Actual - Predicted)')
plt.title('Task 4: Residual Plot — Checking Model Assumptions')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('task4/task4_plot_residuals.png', dpi=300, bbox_inches='tight')
print("✓ Residual plot saved to 'task4/task4_plot_residuals.png'")
plt.show()


# ============================
# 9. MODEL COMPARISON SUMMARY
# ============================
print("\n================ MODEL COMPARISON ================")
print(f"House Age Model        -> RMSE: {rmse_age:.4f}, MAE: {mae_age:.4f}, R²: {r2_age:.4f}")
print(f"MRT Distance Model     -> RMSE: {rmse_mrt:.4f}, MAE: {mae_mrt:.4f}, R²: {r2_mrt:.4f}")
print(f"Convenience Store Model-> RMSE: {rmse_store:.4f}, MAE: {mae_store:.4f}, R²: {r2_store:.4f}")
print(f"Multiple Regression    -> RMSE: {rmse_multi:.4f}, MAE: {mae_multi:.4f}, R²: {r2_multi:.4f}")

# Detailed interpretation
print("\n" + "="*70)
print("INTERPRETATION & ANALYSIS:")
print("="*70)

# Find best simple model
simple_models = {
    'House Age': {'rmse': rmse_age, 'mae': mae_age, 'r2': r2_age},
    'MRT Distance': {'rmse': rmse_mrt, 'mae': mae_mrt, 'r2': r2_mrt},
    'Convenience Stores': {'rmse': rmse_store, 'mae': mae_store, 'r2': r2_store}
}
best_simple = min(simple_models.items(), key=lambda x: x[1]['rmse'])

print(f"\n1. BEST SIMPLE MODEL: {best_simple[0]}")
print(f"   - RMSE: {best_simple[1]['rmse']:.4f}")
print(f"   - R²: {best_simple[1]['r2']:.4f}")

print(f"\n2. MULTIPLE REGRESSION PERFORMANCE:")
print(f"   - RMSE: {rmse_multi:.4f} (Lower is better)")
print(f"   - MAE: {mae_multi:.4f} (Lower is better)")
print(f"   - R²: {r2_multi:.4f} (Higher is better, max = 1.0)")

print(f"\n3. COMPARISON:")
rmse_improvement = ((best_simple[1]['rmse'] - rmse_multi) / best_simple[1]['rmse']) * 100
r2_improvement = ((r2_multi - best_simple[1]['r2']) / best_simple[1]['r2']) * 100
print(f"   - RMSE improved by {rmse_improvement:.2f}% compared to best simple model")
print(f"   - R² improved by {r2_improvement:.2f}%")

print("\n4. WHY MULTIPLE REGRESSION IS BETTER:")
print("   - Captures interactions between ALL features simultaneously")
print("   - Accounts for combined effects (e.g., age + location + amenities)")
print("   - Reduces prediction error by considering multiple factors")
print("   - More realistic: real estate prices depend on multiple attributes")

# Export comparison report
comparison_df = pd.DataFrame({
    'Model': ['House Age', 'MRT Distance', 'Convenience Stores', 'Multiple Regression (ALL)'],
    'RMSE': [rmse_age, rmse_mrt, rmse_store, rmse_multi],
    'MAE': [mae_age, mae_mrt, mae_store, mae_multi],
    'R²': [r2_age, r2_mrt, r2_store, r2_multi]
})
comparison_df.to_csv('model_comparison/model_comparison.csv', index=False)
print("\n✓ Model comparison saved to 'model_comparison/model_comparison.csv'")

# Save detailed comparison report
with open('model_comparison/model_comparison_report.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("COMPREHENSIVE MODEL COMPARISON REPORT\n")
    f.write("="*70 + "\n\n")
    
    f.write("TASK 2 - Simple Linear Regression (House Age):\n")
    f.write(f"  RMSE: {rmse_age:.4f}  |  MAE: {mae_age:.4f}  |  R²: {r2_age:.4f}\n\n")
    
    f.write("TASK 3 - Simple Linear Regression (MRT Distance):\n")
    f.write(f"  RMSE: {rmse_mrt:.4f}  |  MAE: {mae_mrt:.4f}  |  R²: {r2_mrt:.4f}\n\n")
    
    f.write("TASK 3 - Simple Linear Regression (Convenience Stores):\n")
    f.write(f"  RMSE: {rmse_store:.4f}  |  MAE: {mae_store:.4f}  |  R²: {r2_store:.4f}\n\n")
    
    f.write("TASK 4 - Multiple Linear Regression (All Features):\n")
    f.write(f"  RMSE: {rmse_multi:.4f}  |  MAE: {mae_multi:.4f}  |  R²: {r2_multi:.4f}\n\n")
    
    f.write("="*70 + "\n")
    f.write("ANALYSIS & INTERPRETATION\n")
    f.write("="*70 + "\n\n")
    
    f.write(f"Best Simple Model: {best_simple[0]}\n")
    f.write(f"  RMSE: {best_simple[1]['rmse']:.4f}, R²: {best_simple[1]['r2']:.4f}\n\n")
    
    f.write("Multiple Regression vs Best Simple Model:\n")
    f.write(f"  RMSE Improvement: {rmse_improvement:.2f}%\n")
    f.write(f"  R² Improvement: {r2_improvement:.2f}%\n\n")
    
    f.write("Conclusion:\n")
    f.write("The Multiple Linear Regression model significantly outperforms all\n")
    f.write("simple regression models. This is because:\n\n")
    f.write("1. It captures relationships between ALL features and house price\n")
    f.write("   simultaneously, not just one feature at a time.\n\n")
    f.write("2. It accounts for combined effects of multiple factors that\n")
    f.write("   influence real estate prices together (location, age, amenities).\n\n")
    f.write("3. It reduces prediction error significantly by considering the\n")
    f.write("   multivariate nature of real estate pricing.\n\n")
    f.write("4. Real-world scenarios: House prices are determined by multiple\n")
    f.write("   attributes working together, making multivariate models more\n")
    f.write("   realistic and accurate.\n")

print("✓ Detailed comparison report saved to 'model_comparison/model_comparison_report.txt'")

# Create comparison visualization
plt.figure(figsize=(12, 8))

models = ['House Age', 'MRT Distance', 'Conv. Stores', 'Multiple\nRegression']
metrics = {
    'RMSE': [rmse_age, rmse_mrt, rmse_store, rmse_multi],
    'MAE': [mae_age, mae_mrt, mae_store, mae_multi],
    'R²': [r2_age, r2_mrt, r2_store, r2_multi]
}

x = np.arange(len(models))
width = 0.25

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Plot RMSE and MAE
ax1.bar(x - width/2, metrics['RMSE'], width, label='RMSE', alpha=0.8)
ax1.bar(x + width/2, metrics['MAE'], width, label='MAE', alpha=0.8)
ax1.set_xlabel('Models')
ax1.set_ylabel('Error')
ax1.set_title('Error Metrics Comparison (Lower is Better)')
ax1.set_xticks(x)
ax1.set_xticklabels(models)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot R²
ax2.bar(x, metrics['R²'], width*2, color='green', alpha=0.8)
ax2.set_xlabel('Models')
ax2.set_ylabel('R² Score')
ax2.set_title('R² Comparison (Higher is Better)')
ax2.set_xticks(x)
ax2.set_xticklabels(models)
ax2.axhline(y=1.0, color='r', linestyle='--', linewidth=1, alpha=0.5, label='Perfect Score')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_comparison/model_comparison_chart.png', dpi=300, bbox_inches='tight')
print("✓ Comparison chart saved to 'model_comparison/model_comparison_chart.png'")
plt.show()


# ============================
# END OF SCRIPT
# ============================
print("\nLabwork completed successfully.")
