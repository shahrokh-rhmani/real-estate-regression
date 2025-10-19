import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
import os

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== REAL ESTATE VALUATION - NONLINEAR REGRESSION ===")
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

# Clean column names
df.columns = df.columns.str.strip().str.lower()

# Rename columns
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

print(f"Dataset shape: {df.shape}")

# Feature engineering for nonlinear relationships
print("\n" + "="*50)
print("FEATURE ENGINEERING FOR NONLINEAR RELATIONSHIPS:")
print("="*50)

# Create nonlinear features
df['distance_to_mrt_squared'] = df['distance_to_mrt'] ** 2
df['distance_to_mrt_log'] = np.log1p(df['distance_to_mrt'])
df['house_age_squared'] = df['house_age'] ** 2
df['stores_squared'] = df['convenience_stores'] ** 2
df['location_score'] = df['latitude'] * df['longitude']
df['age_stores_interaction'] = df['house_age'] * df['convenience_stores']

print("Created nonlinear features:")
print("  - distance_to_mrt_squared (quadratic)")
print("  - distance_to_mrt_log (logarithmic)") 
print("  - house_age_squared (quadratic)")
print("  - stores_squared (quadratic)")
print("  - location_score (interaction)")
print("  - age_stores_interaction (interaction)")

# Select features for nonlinear models
features = [
    'transaction_date', 'house_age', 'distance_to_mrt', 'convenience_stores',
    'latitude', 'longitude', 'distance_to_mrt_squared', 'distance_to_mrt_log',
    'house_age_squared', 'stores_squared', 'location_score', 'age_stores_interaction'
]

target = 'price_per_unit'

X = df[features]
y = df[target]

print(f"\nUsing {len(features)} features for nonlinear models")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n" + "="*50)
print("TRAINING NONLINEAR MODELS:")
print("="*50)

# Initialize models
models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'SVM RBF': SVR(kernel='rbf', C=1.0),
    'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
    'Polynomial Regression (deg=3)': Pipeline([
        ('poly', PolynomialFeatures(degree=3)),
        ('linear', LinearRegression())
    ])
}

# Train and evaluate models
results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    if name == 'Polynomial Regression (deg=3)':
        # Polynomial regression doesn't need scaling in the pipeline
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    else:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'model': model,
        'predictions': y_pred,
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
        'mse': mse
    }
    
    print(f"  {name} - R²: {r2:.4f}, RMSE: {rmse:.4f}")

# Compare models
print("\n" + "="*50)
print("MODEL COMPARISON:")
print("="*50)

comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'R² Score': [results[name]['r2'] for name in results.keys()],
    'RMSE': [results[name]['rmse'] for name in results.keys()],
    'MAE': [results[name]['mae'] for name in results.keys()]
}).sort_values('R² Score', ascending=False)

print(comparison_df)

# Get best model
best_model_name = comparison_df.iloc[0]['Model']
best_model = results[best_model_name]['model']
best_predictions = results[best_model_name]['predictions']
best_r2 = results[best_model_name]['r2']

print(f"\nBest model: {best_model_name} (R² = {best_r2:.4f})")

# UNIQUE NONLINEAR REGRESSION VISUALIZATIONS - ONLY PLOTS 1 & 4
print("\n" + "="*50)
print("CREATING UNIQUE NONLINEAR REGRESSION VISUALIZATIONS...")
print("="*50)

# Create figure with ONLY plots 1 and 4
plt.figure(figsize=(15, 6))

# Plot 1: Nonlinear Relationships Comparison
plt.subplot(1, 2, 1)
# Show actual nonlinear patterns in data
x_range = np.linspace(df['distance_to_mrt'].min(), df['distance_to_mrt'].max(), 100)

# Fit polynomial to show nonlinear trend
z = np.polyfit(df['distance_to_mrt'], df['price_per_unit'], 3)
p = np.poly1d(z)

plt.scatter(df['distance_to_mrt'], df['price_per_unit'], alpha=0.6, color='blue', label='Actual Data')
plt.plot(x_range, p(x_range), 'r-', linewidth=3, label='Polynomial Trend (deg=3)')
plt.xlabel('Distance to MRT (meters)', fontsize=12)
plt.ylabel('Price per Unit', fontsize=12)
plt.title('Nonlinear Relationship: Distance to MRT vs Price', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# Add R² value for the polynomial fit
poly_r2 = np.corrcoef(df['distance_to_mrt'], p(df['distance_to_mrt']))[0,1]
plt.text(0.05, 0.95, f'Polynomial R²: {poly_r2:.3f}', transform=plt.gca().transAxes, 
         fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

# Plot 4: Nonlinear Prediction Surface (2D projection)
plt.subplot(1, 2, 2)
# Use two most important features for surface plot
if hasattr(best_model, 'feature_importances_'):
    importance_df = pd.DataFrame({'Feature': features, 'Importance': best_model.feature_importances_})
    top_features = importance_df.nlargest(2, 'Importance')['Feature'].values
else:
    top_features = ['convenience_stores', 'distance_to_mrt']

# Create scatter plot for the two top features
x1 = df[top_features[0]]
x2 = df[top_features[1]]
z_points = df[target]

scatter = plt.scatter(x1, x2, c=z_points, cmap='viridis', alpha=0.7, s=60)
plt.colorbar(scatter, label='House Price')
plt.xlabel(top_features[0], fontsize=12)
plt.ylabel(top_features[1], fontsize=12)
plt.title(f'Nonlinear Price Surface\n({top_features[0]} vs {top_features[1]})', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

# Add best model info
plt.text(0.05, 0.95, f'Best Model: {best_model_name}\nR²: {best_r2:.3f}', 
         transform=plt.gca().transAxes, fontsize=11,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

plt.tight_layout()
plt.show()

# Advanced nonlinear analysis
print("\n" + "="*50)
print("NONLINEAR PATTERN ANALYSIS:")
print("="*50)

# Analyze nonlinear relationships
print("Nonlinear Relationship Analysis:")
print(f"1. Distance to MRT - Price: Polynomial degree 3 fit (R² = {np.corrcoef(df['distance_to_mrt'], p(df['distance_to_mrt']))[0,1]:.3f})")
print(f"2. Best model captures complex feature interactions")
print(f"3. {len([f for f in features if 'squared' in f or 'log' in f or 'interaction' in f])} engineered nonlinear features used")

# Final summary
print("\n" + "="*60)
print("NONLINEAR REGRESSION SUMMARY")
print("="*60)
print(f"Best Model: {best_model_name}")
print(f"Best R² Score: {best_r2:.4f}")
print(f"Number of nonlinear features: {len(features)}")
print(f"Nonlinear techniques: Polynomial, RBF, Decision Trees, Feature Engineering")
print("="*60)

print("\nNonlinear regression analysis completed!")