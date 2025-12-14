"""
Streamlit App for Age Prediction from Photos
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import cv2
from PIL import Image
import os
import warnings
warnings.filterwarnings('ignore')

# Import our feature extractor
from image_features import ImageFeatureExtractor

# Set page configuration
st.set_page_config(
    page_title="Age Prediction App",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# App title and description
st.title("👤 Age Prediction from Photos")
st.markdown("""
Upload a photo to predict the age of the person in the image.
This application uses machine learning to estimate age based on facial features.
""")

# Sidebar
st.sidebar.title("Settings & Info")

# Model information
st.sidebar.info("""
**Model Information:**
- Algorithm: Random Forest / Linear Regression
- Features: Color, texture, wrinkle patterns
- Accuracy: ~±5 years (depends on image quality)

**Tips for Best Results:**
- Use clear, well-lit photos
- Front-facing faces work best
- Avoid heavy filters or editing
- Single person photos recommended
""")

# Load models and components
@st.cache_resource
def load_models():
    """Load the trained model and feature extractor"""
    try:
        # Try to load the Random Forest model first
        with open('age_prediction_model_random_forest.pkl', 'rb') as f:
            model = pickle.load(f)
            model_type = "Random Forest"
    except FileNotFoundError:
        try:
            # Fallback to Linear Regression
            with open('age_prediction_model_linear_regression.pkl', 'rb') as f:
                model = pickle.load(f)
                model_type = "Linear Regression"
        except FileNotFoundError:
            st.error("No trained model found! Please run the Jupyter notebook first to train and save a model.")
            return None, None, None

    # Load feature names
    try:
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
    except FileNotFoundError:
        feature_names = None

    # Create feature extractor
    feature_extractor = ImageFeatureExtractor()

    return model, feature_extractor, feature_names

# Load models
model, feature_extractor, feature_names = load_models()

if model is None:
    st.stop()

# File upload
st.header("Upload Photo")
uploaded_file = st.file_uploader(
    "Choose an image file...",
    type=['jpg', 'jpeg', 'png', 'bmp', 'tiff']
)

# Process uploaded image
if uploaded_file is not None:
    # Display columns
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

        # Convert PIL Image to numpy array
        image_array = np.array(image)

    with col2:
        st.subheader("Processing...")

        # Create a placeholder for results
        result_placeholder = st.empty()

        # Extract features
        with st.spinner("Extracting features..."):
            try:
                # Save uploaded image temporarily
                temp_path = "temp_image.jpg"
                image.save(temp_path)

                # Extract features
                features = feature_extractor.extract_all_features(temp_path)

                if features is None:
                    st.error("Could not extract features from the image. Please try a different photo.")
                    os.remove(temp_path)
                    st.stop()

                # Convert to vector
                feature_vector = feature_extractor.features_to_vector(features)

                # Clean up temporary file
                os.remove(temp_path)

                st.success("Features extracted successfully!")

            except Exception as e:
                st.error(f"Error processing image: {str(e)}")
                if os.path.exists("temp_image.jpg"):
                    os.remove("temp_image.jpg")
                st.stop()

    # Make prediction
    st.header("Age Prediction Results")

    if feature_names is not None:
        # Pad or truncate feature vector to match model input
        if len(feature_vector) != len(feature_names):
            if len(feature_vector) < len(feature_names):
                # Pad with zeros
                feature_vector = np.pad(feature_vector, (0, len(feature_names) - len(feature_vector)))
            else:
                # Truncate
                feature_vector = feature_vector[:len(feature_names)]

        # Create DataFrame with proper column names
        input_df = pd.DataFrame([feature_vector], columns=feature_names)
    else:
        # Use raw feature vector if no feature names available
        input_df = pd.DataFrame([feature_vector])

    # Make prediction
    with st.spinner("Predicting age..."):
        try:
            prediction = model.predict(input_df)[0]
            confidence = None

            # Calculate confidence if it's a tree-based model
            if hasattr(model, 'predict_proba'):
                # This won't work for regression, but we check anyway
                pass
            elif hasattr(model, 'estimators_'):
                # For Random Forest, we can use the variance of predictions
                tree_predictions = [tree.predict(input_df)[0] for tree in model.estimators_]
                confidence = 1.0 / (np.std(tree_predictions) + 1e-6)

            # Display prediction
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    label="Predicted Age",
                    value=f"{int(prediction)} years"
                )

            with col2:
                # Create age group
                if prediction < 13:
                    age_group = "Child"
                elif prediction < 20:
                    age_group = "Teenager"
                elif prediction < 30:
                    age_group = "Young Adult"
                elif prediction < 50:
                    age_group = "Adult"
                elif prediction < 65:
                    age_group = "Middle Age"
                else:
                    age_group = "Senior"

                st.metric(
                    label="Age Group",
                    value=age_group
                )

            with col3:
                if confidence is not None:
                    conf_level = "High" if confidence > 0.1 else "Medium" if confidence > 0.05 else "Low"
                    st.metric(
                        label="Confidence",
                        value=conf_level
                    )
                else:
                    st.metric(
                        label="Confidence",
                        value="N/A"
                    )

            # Add explanation
            st.info(f"""
            **Prediction Details:**
            - **Estimated Age:** {prediction:.1f} years
            - **Age Range:** {int(prediction - 5)} - {int(prediction + 5)} years
            - **Age Group:** {age_group}

            Note: This prediction is based on facial feature analysis and may have an error margin of ±5-10 years.
            """)

        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")

    # Display extracted features (optional)
    if st.checkbox("Show Extracted Features"):
        st.subheader("Extracted Features")
        if features:
            # Convert features to DataFrame for display
            features_df = pd.DataFrame(list(features.items()),
                                      columns=['Feature', 'Value'])
            st.dataframe(features_df, use_container_width=True)

# Feature analysis section
st.header("Feature Analysis")
st.markdown("""
The model uses various facial features to predict age, including:

**Color Features:**
- Skin tone and complexion
- Color distribution and contrast

**Texture Features:**
- Wrinkle patterns
- Skin texture and smoothness
- Fine lines and age spots

**Structural Features:**
- Face shape proportions
- Facial landmark positions
- Overall facial structure

**Statistical Features:**
- Mean, standard deviation, and skewness of pixel values
- Local Binary Patterns for texture analysis
""")

# About section
st.header("About This App")
st.markdown("""
This age prediction application uses machine learning to estimate a person's age from their photo.
The model has been trained on a dataset of face images with corresponding ages.

**How it works:**
1. The app extracts various features from the uploaded image
2. These features include color, texture, and structural patterns
3. A machine learning model analyzes these features
4. The model outputs an estimated age based on the learned patterns

**Disclaimer:**
This application is for educational and entertainment purposes only.
Age predictions may not be accurate and should not be used for official or legal purposes.
""")

# Footer
st.markdown("---")
st.markdown("Created with ❤️ using Streamlit and Machine Learning")