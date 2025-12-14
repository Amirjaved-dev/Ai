"""
Create demo models for Age Prediction App
"""

import pickle
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import os

def create_sample_models():
    """Create simple demo models for testing"""
    print("Creating demo models for testing...")

    # Create demo training data
    np.random.seed(42)
    n_samples = 1000
    n_features = 50

    X = np.random.rand(n_samples, n_features)
    y = np.random.randint(1, 101, n_samples)  # Ages 1-100

    # Train Random Forest model
    rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
    rf_model.fit(X, y)

    # Train Linear Regression model
    lr_model = LinearRegression()
    lr_model.fit(X, y)

    # Save Random Forest model
    with open('age_prediction_model_random_forest.pkl', 'wb') as f:
        pickle.dump(rf_model, f)

    # Save Linear Regression model
    with open('age_prediction_model_linear.pkl', 'wb') as f:
        pickle.dump(lr_model, f)

    # Save feature names
    feature_names = [f'feature_{i}' for i in range(n_features)]
    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names, f)

    print("Demo models created successfully!")
    print("Files created:")
    print("- age_prediction_model_random_forest.pkl")
    print("- age_prediction_model_linear.pkl")
    print("- feature_names.pkl")

if __name__ == "__main__":
    create_sample_models()