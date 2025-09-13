import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import scipy.stats as stats
import joblib  # This is the key import for saving models
import os

# Set the file paths
train_path = r"D:\skillcraft\linear reg\train.csv"
test_path = r"D:\skillcraft\linear reg\test.csv"
model_save_path = r"D:\skillcraft\linear reg\house_price_model.joblib"  # Explicit path

# Load both training and test datasets
def load_data():
    try:
        train_data = pd.read_csv(train_path)
        test_data = pd.read_csv(test_path)
        print("Datasets loaded successfully!")
        print(f"Training data shape: {train_data.shape}")
        print(f"Test data shape: {test_data.shape}")
        return train_data, test_data
    except FileNotFoundError as e:
        print(f"File not found: {e}")
        return None, None

# Preprocess the data with log transformations
def preprocess_data(train_data, test_data):
    # Select relevant features
    features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
    target = 'SalePrice'
    
    # Prepare training data
    X_train = train_data[features].copy()
    y_train = train_data[target].copy()
    
    # Prepare test data
    X_test = test_data[features].copy()
    
    # Check for missing values
    print("\nMissing values in training data:")
    print(X_train.isnull().sum())
    
    print("\nMissing values in test data:")
    print(X_test.isnull().sum())
    
    # Handle missing values (if any)
    for column in features:
        if X_train[column].isnull().any():
            median_val = X_train[column].median()
            X_train[column].fillna(median_val, inplace=True)
        
        if X_test[column].isnull().any():
            median_val = X_train[column].median()  # Use training median for test data
            X_test[column].fillna(median_val, inplace=True)
    
    # Apply log transformation to GrLivArea and SalePrice
    X_train['GrLivArea'] = np.log1p(X_train['GrLivArea'])
    X_test['GrLivArea'] = np.log1p(X_test['GrLivArea'])
    y_train = np.log1p(y_train)
    
    return X_train, y_train, X_test, features, test_data

# Create polynomial features
def create_polynomial_features(X_train, X_test):
    # Create polynomial features (degree=2 includes squared terms and interactions)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    
    # Get feature names for polynomial features
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    
    # Create feature names
    feature_names = poly.get_feature_names_out(X_train.columns)
    
    print(f"\nNumber of polynomial features: {X_train_poly.shape[1]}")
    
    return X_train_poly, X_test_poly, feature_names, poly

# Build and evaluate the model with regularization
def build_model(X_train, y_train, X_test, feature_names):
    # Split the training data for validation
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_split)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Try different models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.1)
    }
    
    results = {}
    
    for name, model in models.items():
        # Train the model
        model.fit(X_train_scaled, y_train_split)
        
        # Make predictions
        y_pred_train = model.predict(X_train_scaled)
        y_pred_val = model.predict(X_val_scaled)
        
        # Convert predictions from log scale to original scale
        y_pred_train_orig = np.expm1(y_pred_train)
        y_pred_val_orig = np.expm1(y_pred_val)
        y_train_orig = np.expm1(y_train_split)
        y_val_orig = np.expm1(y_val)
        
        # Calculate metrics
        mse_train = mean_squared_error(y_train_orig, y_pred_train_orig)
        rmse_train = np.sqrt(mse_train)
        mae_train = mean_absolute_error(y_train_orig, y_pred_train_orig)
        r2_train = r2_score(y_train_orig, y_pred_train_orig)
        
        mse_val = mean_squared_error(y_val_orig, y_pred_val_orig)
        rmse_val = np.sqrt(mse_val)
        mae_val = mean_absolute_error(y_val_orig, y_pred_val_orig)
        r2_val = r2_score(y_val_orig, y_pred_val_orig)
        
        # Store results
        results[name] = {
            'model': model,
            'train_rmse': rmse_train,
            'val_rmse': rmse_val,
            'train_r2': r2_train,
            'val_r2': r2_val,
            'train_mae': mae_train,
            'val_mae': mae_val
        }
        
        print(f"\n=== {name.upper()} ===")
        print(f"Training RMSE: ${rmse_train:,.2f}")
        print(f"Validation RMSE: ${rmse_val:,.2f}")
        print(f"Training R²: {r2_train:.4f}")
        print(f"Validation R²: {r2_val:.4f}")
    
    # Find the best model based on validation RMSE
    best_model_name = min(results, key=lambda x: results[x]['val_rmse'])
    best_model = results[best_model_name]['model']
    
    print(f"\nBest model: {best_model_name} (Validation RMSE: ${results[best_model_name]['val_rmse']:,.2f})")
    
    return best_model, scaler, X_test_scaled, results

# Save the model and preprocessing components
def save_model_components(model, scaler, poly_transformer, save_path=model_save_path):
    # Create a dictionary with all components
    model_components = {
        'model': model,
        'scaler': scaler,
        'poly_transformer': poly_transformer
    }
    
    # Save to file
    joblib.dump(model_components, save_path)
    print(f"\nModel and preprocessing components saved to: {save_path}")
    
    # Verify the file was saved
    if os.path.exists(save_path):
        file_size = os.path.getsize(save_path)
        print(f"File size: {file_size} bytes")
    else:
        print("ERROR: Model file was not created!")

# Make predictions on the test set and prepare submission
def make_predictions(model, scaler, X_test_scaled, test_data, results):
    # Make predictions on the test set
    test_predictions_log = model.predict(X_test_scaled)
    
    # Convert from log scale to original scale
    test_predictions = np.expm1(test_predictions_log)
    
    # Create submission DataFrame
    submission = pd.DataFrame({
        'Id': test_data['Id'],
        'SalePrice': test_predictions
    })
    
    # Save submission file
    submission.to_csv('submission.csv', index=False)
    print("\nPredictions saved to 'submission.csv'")
    
    return submission

# Predict on new custom data
def predict_custom_data(model, scaler, poly_transformer):
    # Example: Predict price for different houses
    houses = [
        [2000, 3, 2],  # Average house
        [3500, 4, 3],  # Large house
        [1200, 2, 1]   # Small house
    ]
    
    print("\n=== PREDICTIONS FOR SAMPLE HOUSES ===")
    for i, house in enumerate(houses, 1):
        # --- NECESSARY FIX ---
        # Build DataFrame with same feature names, apply same log transform to GrLivArea,
        # then transform with the polynomial transformer and scaler before predicting.
        house_df = pd.DataFrame([house], columns=['GrLivArea', 'BedroomAbvGr', 'FullBath'])
        house_df['GrLivArea'] = np.log1p(house_df['GrLivArea'])
        
        # Transform to polynomial features
        house_poly = poly_transformer.transform(house_df)
        
        # Scale the features
        house_scaled = scaler.transform(house_poly)
        
        # Make prediction and convert from log scale
        predicted_price_log = model.predict(house_scaled)
        predicted_price = np.expm1(predicted_price_log)
        
        # Print using original (unlogged) sqft value for readability
        print(f"House {i} ({int(np.expm1(house_df['GrLivArea'].iloc[0]))} sqft, "
              f"{int(house_df['BedroomAbvGr'].iloc[0])} bed, "
              f"{int(house_df['FullBath'].iloc[0])} bath): ${predicted_price[0]:,.2f}")

# Main execution
if __name__ == "__main__":
    # Load data
    train_data, test_data = load_data()
    if train_data is None or test_data is None:
        exit()
    
    # Preprocess data with log transformations
    X_train, y_train, X_test, features, test_data = preprocess_data(train_data, test_data)
    
    # Create polynomial features
    X_train_poly, X_test_poly, poly_feature_names, poly_transformer = create_polynomial_features(X_train, X_test)
    
    # Build and evaluate model
    model, scaler, X_test_scaled, results = build_model(X_train_poly, y_train, X_test_poly, poly_feature_names)
    
    # Save the model and preprocessing components
    save_model_components(model, scaler, poly_transformer)
    
    # Make predictions on test set and prepare submission
    submission = make_predictions(model, scaler, X_test_scaled, test_data, results)
    
    # Make prediction on custom data
    predict_custom_data(model, scaler, poly_transformer)
    
    print("\nScript completed successfully!")
