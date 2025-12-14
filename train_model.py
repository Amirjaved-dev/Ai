"""
Train Age Prediction Model with Real Dataset
"""

import pandas as pd
import numpy as np
import cv2
import os
from PIL import Image
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Import feature extractor
from image_features_simple import create_simple_feature_extractor

def age_group_to_number(age_group):
    """Convert age group string to middle value"""
    if age_group == '18-20':
        return 19
    elif age_group == '21-30':
        return 25.5
    elif age_group == '31-40':
        return 35.5
    elif age_group == '41-50':
        return 45.5
    elif age_group == '51-60':
        return 55.5
    else:
        return 30  # default

def load_dataset(csv_path):
    """Load the dataset from CSV"""
    print("Loading dataset...")
    df = pd.read_csv(csv_path)
    print(f"Total samples: {len(df)}")
    print(f"Age groups: {df['age'].value_counts().to_dict()}")
    return df

def extract_features_for_dataset(df, base_path='dataset'):
    """Extract features for all images in the dataset"""
    print("Extracting features from images...")

    feature_extractor = create_simple_feature_extractor()
    features_list = []
    ages_list = []
    valid_count = 0

    for idx, row in df.iterrows():
        try:
            # Get image path
            img_path = os.path.join(base_path, row['file'])

            # Check if image exists
            if not os.path.exists(img_path):
                print(f"Image not found: {img_path}")
                continue

            # Extract features
            features = feature_extractor.extract_all_features(img_path)

            if features is not None:
                # Convert to vector
                feature_vector = feature_extractor.features_to_vector(features)
                features_list.append(feature_vector)

                # Convert age group to number
                age = age_group_to_number(row['age'])
                ages_list.append(age)

                valid_count += 1

                # Show progress
                if valid_count % 20 == 0:
                    print(f"Processed {valid_count} images...")

        except Exception as e:
            print(f"Error processing {row['file']}: {e}")
            continue

    print(f"Successfully processed {valid_count} images")

    return np.array(features_list), np.array(ages_list)

def train_model(X, y):
    """Train the Random Forest model"""
    print("\nTraining Random Forest model...")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # Train model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\nModel Performance:")
    print(f"Mean Absolute Error: {mae:.2f} years")
    print(f"R² Score: {r2:.3f}")

    # Show some predictions
    print("\nSample predictions:")
    for i in range(5):
        print(f"True: {y_test[i]:.1f}, Predicted: {y_pred[i]:.1f}")

    return model

def save_model(model, feature_names):
    """Save the trained model"""
    print("\nSaving model...")

    # Save Random Forest model
    with open('age_prediction_model_random_forest.pkl', 'wb') as f:
        pickle.dump(model, f)

    # Create a copy with linear regression name for compatibility
    with open('age_prediction_model_linear_regression.pkl', 'wb') as f:
        pickle.dump(model, f)

    # Save feature names
    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names, f)

    print("Model saved successfully!")

def main():
    """Main training function"""
    print("=" * 50)
    print("Age Prediction Model Training")
    print("=" * 50)

    # Load dataset
    csv_path = 'dataset/age_detection.csv'
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found!")
        return

    df = load_dataset(csv_path)

    # Extract features
    X, y = extract_features_for_dataset(df)

    if len(X) == 0:
        print("No valid images processed!")
        return

    # Create feature names
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]

    # Train model
    model = train_model(X, y)

    # Save model
    save_model(model, feature_names)

    print("\n" + "=" * 50)
    print("Training completed successfully!")
    print("You can now run the Streamlit app with the trained model.")
    print("=" * 50)

if __name__ == "__main__":
    main()