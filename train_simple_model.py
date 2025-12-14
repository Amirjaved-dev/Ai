"""
Simple training script for Age Prediction Model
"""

import pandas as pd
import numpy as np
import cv2
import os
from PIL import Image
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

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
        return 30

def extract_simple_features(img_path):
    """Extract simple features from image"""
    try:
        # Read image
        img = cv2.imread(img_path)
        if img is None:
            return None

        # Resize to standard size
        img = cv2.resize(img, (100, 100))

        # Convert to different color spaces
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Extract basic features
        features = []

        # Mean and std of RGB channels
        features.extend(np.mean(img, axis=(0, 1)))  # RGB means
        features.extend(np.std(img, axis=(0, 1)))   # RGB stds

        # Mean and std of HSV channels
        features.extend(np.mean(hsv, axis=(0, 1)))  # HSV means
        features.extend(np.std(hsv, axis=(0, 1)))   # HSV stds

        # Grayscale features
        features.append(np.mean(gray))
        features.append(np.std(gray))

        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        features.append(np.mean(edges))

        # Histogram features (simplified)
        hist = cv2.calcHist([gray], [0], None, [10], [0, 256])
        features.extend(hist.flatten())

        # Texture features using gradients
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        features.append(np.mean(np.abs(grad_x)))
        features.append(np.mean(np.abs(grad_y)))

        return np.array(features)

    except Exception as e:
        print(f"Error extracting features from {img_path}: {e}")
        return None

def main():
    print("=" * 50)
    print("Simple Age Prediction Model Training")
    print("=" * 50)

    # Load CSV
    csv_path = 'dataset/age_detection.csv'
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found!")
        return

    df = pd.read_csv(csv_path)
    print(f"Found {len(df)} images in dataset")

    # Process only training data
    train_df = df[df['split'] == 'train'].copy()
    print(f"Processing {len(train_df)} training images")

    # Extract features
    features_list = []
    ages_list = []
    processed = 0

    for idx, row in train_df.iterrows():
        img_path = os.path.join('dataset', row['file'])

        if os.path.exists(img_path):
            features = extract_simple_features(img_path)
            if features is not None:
                features_list.append(features)
                age = age_group_to_number(row['age'])
                ages_list.append(age)
                processed += 1

                if processed % 20 == 0:
                    print(f"Processed {processed} images...")

    if len(features_list) == 0:
        print("No images processed successfully!")
        return

    print(f"\nSuccessfully processed {len(features_list)} images")

    # Convert to arrays
    X = np.array(features_list)
    y = np.array(ages_list)

    print(f"Feature vector size: {X.shape[1]}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    print("\nTraining Random Forest model...")
    model = RandomForestRegressor(
        n_estimators=50,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"\nTraining completed!")
    print(f"Mean Absolute Error: {mae:.2f} years")

    # Show sample predictions
    print("\nSample predictions:")
    for i in range(min(5, len(y_test))):
        print(f"True: {y_test[i]:.1f}, Predicted: {y_pred[i]:.1f}")

    # Save model
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]

    with open('age_prediction_model_random_forest.pkl', 'wb') as f:
        pickle.dump(model, f)

    with open('age_prediction_model_linear_regression.pkl', 'wb') as f:
        pickle.dump(model, f)

    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names, f)

    print("\nModel saved successfully!")
    print("\nYou can now restart the Streamlit app to use the trained model.")

if __name__ == "__main__":
    main()