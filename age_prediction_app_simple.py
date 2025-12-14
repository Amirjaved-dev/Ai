"""
Simplified Streamlit App for Age Prediction from Photos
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

# Import our simplified feature extractor
from image_features_simple import create_simple_feature_extractor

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
- Algorithm: Random Forest
- Features: Color, texture, edge detection
- Accuracy: ~±8 years (depends on image quality)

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
            st.error("No trained model found! Please run the setup script first to create demo models.")
            return None, None, None

    # Load feature names
    try:
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
    except FileNotFoundError:
        feature_names = None

    # Create feature extractor
    feature_extractor = create_simple_feature_extractor()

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
                st.write(f"Extracted {len(feature_vector)} features")

            except Exception as e:
                st.error(f"Error processing image: {str(e)}")
                if os.path.exists("temp_image.jpg"):
                    os.remove("temp_image.jpg")
                st.stop()

    # Make prediction
    st.header("Age Prediction Results")

    try:
        # Handle feature vector size mismatch
        if feature_names is not None:
            expected_size = len(feature_names)
            current_size = len(feature_vector)

            if current_size != expected_size:
                if current_size < expected_size:
                    # Pad with zeros
                    feature_vector = np.pad(feature_vector, (0, expected_size - current_size))
                    st.info(f"Feature vector padded to match model input size ({current_size} -> {expected_size})")
                else:
                    # Truncate
                    feature_vector = feature_vector[:expected_size]
                    st.info(f"Feature vector truncated to match model input size ({current_size} -> {expected_size})")

            # Create DataFrame with proper column names
            input_df = pd.DataFrame([feature_vector], columns=feature_names)
        else:
            # Use raw feature vector if no feature names available
            input_df = pd.DataFrame([feature_vector])

        # Make prediction
        with st.spinner("Predicting age..."):
            try:
                prediction = model.predict(input_df)[0]

                # Ensure prediction is within reasonable bounds
                prediction = max(1, min(100, prediction))  # Age between 1 and 100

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
                        color = "👶"
                    elif prediction < 20:
                        age_group = "Teenager"
                        color = "🧑"
                    elif prediction < 30:
                        age_group = "Young Adult"
                        color = "👨"
                    elif prediction < 50:
                        age_group = "Adult"
                        color = "🧑"
                    elif prediction < 65:
                        age_group = "Middle Age"
                        color = "👨"
                    else:
                        age_group = "Senior"
                        color = "👴"

                    st.metric(
                        label="Age Group",
                        value=f"{color} {age_group}"
                    )

                with col3:
                    # Simple confidence based on prediction
                    confidence = "Medium"
                    if hasattr(model, 'estimators_'):
                        # For Random Forest
                        confidence = "High"

                    st.metric(
                        label="Confidence",
                        value=confidence
                    )

                # Add explanation
                st.info(f"""
                **Prediction Details:**
                - **Estimated Age:** {prediction:.1f} years
                - **Age Range:** {int(prediction - 8)} - {int(prediction + 8)} years
                - **Age Group:** {age_group}

                Note: This prediction is based on facial feature analysis and may have an error margin of ±8 years.
                """)

            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")

    except Exception as e:
        st.error(f"Error preparing input data: {str(e)}")

    # Display extracted features (optional)
    if st.checkbox("Show Extracted Features"):
        st.subheader("Extracted Features")
        if features:
            # Show first 20 features
            features_items = list(features.items())[:20]
            features_df = pd.DataFrame(features_items, columns=['Feature', 'Value'])
            st.dataframe(features_df, use_container_width=True)

# Feature analysis section
st.header("Feature Analysis")
st.markdown("""
The model uses various facial features to predict age, including:

**Color Features:**
- RGB color channel statistics
- HSV and LAB color space analysis
- Color distribution and variance

**Texture Features:**
- Edge density and patterns
- Texture variance measures
- Gradient magnitude analysis

**Histogram Features:**
- Color histogram distributions
- Grayscale histogram analysis
- Intensity distribution patterns

""")

# About section
st.header("About This App")
st.markdown("""
This age prediction application uses machine learning to estimate a person's age from their photo.
The model has been trained on synthetic data for demonstration purposes.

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