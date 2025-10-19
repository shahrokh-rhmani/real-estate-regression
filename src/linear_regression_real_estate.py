import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import os

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== REAL ESTATE VALUATION - LINEAR REGRESSION ===")
print("Loading dataset...")

# Get the current directory and navigate to project root
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
excel_file_path = os.path.join(project_root, "Real-estate.xlsx")

try:
    # Try to load from local file first
    df = pd.read_excel(excel_file_path)
    print("Dataset loaded successfully from local file!")
    
except Exception as e:
    print(f"Error loading local file: {e}")
    print("Trying to download from UCI repository...")
    
    # Fallback to UCI download
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00477/Real%20estate%20valuation%20data%20set.xlsx"
    try:
        df = pd.read_excel(url)
        print("Dataset downloaded successfully from UCI!")
        
        # Save locally for future use
        df.to_excel(excel_file_path, index=False)
        print("Dataset saved locally for future use.")
        
    except Exception as e2:
        print(f"Error downloading from UCI: {e2}")
        print("Please make sure the file 'Real-estate.xlsx' exists in the project root directory.")
        exit()

# Clean column names (remove extra spaces and make lowercase)
df.columns = df.columns.str.strip().str.lower()

print(f"Dataset shape: {df.shape}")

# Display basic information
print("\n" + "="*50)
print("DATASET INFO:")
print("="*50)
print(df.info())
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
for col in df.columns:
    print(f"  - {col}")

# Rename columns for easier handling (based on UCI description)
column_mapping = {
    'no': 'id',
    'x1 transaction date': 'transaction_date',
    'x2 house age': 'house_age',
    'x3 distance to the nearest mrt station': 'distance_to_mrt',
    'x4 number of convenience stores': 'convenience_stores',
    'x5 latitude': 'latitude',
    'x6 longitude': 'longitude',
    'y house price of unit area': 'price_per_unit'
}

df = df.rename(columns=column_mapping)

print("\n" + "="*50)
print("DATA ANALYSIS:")
print("="*50)
print(df.describe())

# Check for missing values
print(f"\nMissing values:\n{df.isnull().sum()}")

# Correlation analysis
print("\n" + "="*50)
print("CORRELATION WITH TARGET:")
print("="*50)
correlation_with_target = df.corr()['price_per_unit'].sort_values(ascending=False)
print(correlation_with_target)

# Select features for linear regression (using most correlated features)
features = ['convenience_stores', 'latitude', 'transaction_date', 'distance_to_mrt', 'house_age']
target = 'price_per_unit'

X = df[features]
y = df[target]

print(f"\nSelected features: {features}")
print(f"Target variable: {target}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and train linear regression model
print("\n" + "="*50)
print("TRAINING LINEAR REGRESSION MODEL:")
print("="*50)

linear_model = LinearRegression()
linear_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = linear_model.predict(X_test_scaled)

# Calculate metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE:")
print(f"R² Score: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")

# Display coefficients
print("\n" + "="*50)
print("MODEL COEFFICIENTS:")
print("="*50)
feature_importance = pd.DataFrame({
    'Feature': features,
    'Coefficient': linear_model.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

print(feature_importance)
print(f"\nIntercept: {linear_model.intercept_:.4f}")

# Interpretation
print("\n" + "="*50)
print("INTERPRETATION:")
print("="*50)
print("Positive coefficients increase house price")
print("Negative coefficients decrease house price")

# ESSENTIAL LINEAR REGRESSION VISUALIZATIONS - ONLY PLOTS 1 & 2
print("\n" + "="*50)
print("CREATING LINEAR REGRESSION VISUALIZATIONS...")
print("="*50)

# Create figure with ONLY the two essential linear regression plots
plt.figure(figsize=(15, 6))

# Plot 1: Actual vs Predicted - The main linear regression plot
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred, alpha=0.7, color='blue', s=50)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual House Price', fontsize=12)
plt.ylabel('Predicted House Price', fontsize=12)
plt.title('Linear Regression: Actual vs Predicted Prices', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()

# Add R² score to the plot
plt.text(0.05, 0.95, f'R² Score: {r2:.3f}', transform=plt.gca().transAxes, 
         fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

# Plot 2: Residuals Plot - Essential for linear regression assumptions
plt.subplot(1, 2, 2)
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, alpha=0.7, color='green', s=50)
plt.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero Residual Line')
plt.xlabel('Predicted House Price', fontsize=12)
plt.ylabel('Residuals (Actual - Predicted)', fontsize=12)
plt.title('Residual Analysis', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()

# Add residual statistics to the plot
residual_mean = residuals.mean()
residual_std = residuals.std()
plt.text(0.05, 0.95, f'Residual Mean: {residual_mean:.2f}\nResidual STD: {residual_std:.2f}', 
         transform=plt.gca().transAxes, fontsize=10,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

plt.tight_layout()
plt.show()

# Final summary
print("\n" + "="*60)
print("LINEAR REGRESSION SUMMARY")
print("="*60)
print(f"Model: Linear Regression")
print(f"Best R² Score: {r2:.4f}")
print(f"Most important feature: {feature_importance.iloc[0]['Feature']}")
print(f"Top 3 features: {list(feature_importance['Feature'].head(3))}")
print("="*60)

# Save model predictions
results_df = pd.DataFrame({
    'Actual_Price': y_test,
    'Predicted_Price': y_pred,
    'Residual': residuals
})

print(f"\nPredictions saved for {len(results_df)} test samples")
print("\nLinear regression analysis completed!")