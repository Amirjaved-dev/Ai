# Age Prediction Machine Learning Application

A comprehensive age prediction system that uses machine learning to estimate a person's age from their photo. The project includes both a Jupyter notebook for model training and a Streamlit web application for user interaction.

## 📁 Project Structure

```
age-prediction-project/
├── age_prediction_notebook.ipynb  # Jupyter notebook for training models
├── age_prediction_app.py          # Streamlit web application
├── image_features.py              # Image feature extraction module
├── setup_and_run.py               # Setup and installation script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🚀 Quick Start

### Method 1: Simple Setup (Recommended for Python 3.12)

1. Run the simple setup script:
```bash
python setup_simple.py
```

This script will:
- Check Python version compatibility
- Install basic required dependencies
- Create demo models for testing
- Launch the simplified Streamlit application

### Method 2: Original Setup

1. Run the original setup script:
```bash
python setup_and_run.py
```

### Method 3: Manual Setup

1. **Install Python 3.7+** (if not already installed)

2. **For Python 3.12** (recommended):
```bash
pip install streamlit pandas numpy opencv-python Pillow scikit-learn matplotlib seaborn
```

3. **For older Python versions**:
```bash
pip install -r requirements.txt
```

4. **Run the simplified application**:
```bash
streamlit run age_prediction_app_simple.py
```

5. **Or run the full application** (if all dependencies installed):
```bash
streamlit run age_prediction_app.py
```

## 📊 Model Training

### Using Your Dataset

To use your own age dataset:

1. **Prepare your dataset**:
   - Create a folder with face images
   - Create a CSV file with image filenames and corresponding ages
   - Example CSV format:
   ```
   filename,age
   image001.jpg,25
   image002.jpg,42
   ...
   ```

2. **Update the notebook**:
   - Open `age_prediction_notebook.ipynb`
   - Modify the `load_age_dataset()` function to load your data
   - Run all cells to train the model

### Synthetic Dataset (Demo)

The notebook includes synthetic data generation for demonstration purposes. This allows you to test the system even without a real dataset.

## 🎯 Features

### Machine Learning Models
- **Random Forest Regressor**: Primary model for age prediction
- **Linear Regression**: Baseline model for comparison
- **Deep Learning Template**: Ready for CNN implementation with actual images

### Image Feature Extraction
- **Color Features**: HSV, LAB color space analysis
- **Texture Features**: Local Binary Patterns, Gabor filters
- **Wrinkle Detection**: Texture analysis for age estimation
- **Skin Features**: Skin tone and contrast analysis

### Web Application Features
- **Photo Upload**: Support for JPG, PNG, BMP, TIFF formats
- **Real-time Prediction**: Instant age estimation
- **Age Grouping**: Categorizes ages (Child, Teen, Adult, etc.)
- **Confidence Metrics**: Prediction confidence levels
- **Feature Analysis**: View extracted features
- **Responsive Design**: Works on desktop and mobile

## 🛠️ Technical Details

### Dependencies
- **streamlit**: Web application framework
- **opencv-python**: Image processing
- **scikit-learn**: Machine learning algorithms
- **pandas**: Data manipulation
- **numpy**: Numerical operations
- **Pillow**: Image handling
- **scikit-image**: Advanced image processing
- **tensorflow**: Deep learning (optional)

### Model Performance
- **Expected Accuracy**: ±5-10 years (depends on dataset quality)
- **Training Time**: 1-5 minutes (depends on dataset size)
- **Prediction Time**: <1 second per image

## 📱 How to Use the App

1. **Launch the app** using one of the methods above
2. **Upload a photo** using the file uploader
3. **Wait for processing** (feature extraction and prediction)
4. **View results**:
   - Predicted age
   - Age group
   - Confidence level
   - Detailed explanation

## 🎨 Customization

### Adding New Features
To add custom features:
1. Modify `image_features.py`
2. Add new feature extraction methods
3. Update the feature vector creation

### Improving Model Accuracy
1. **Use a larger, diverse dataset**
2. **Preprocess images consistently**
3. **Feature engineering and selection**
4. **Hyperparameter tuning**
5. **Ensemble methods**

### Changing the UI
Modify `age_prediction_app.py` to:
- Change the layout and styling
- Add new features or metrics
- Customize the user experience

## ⚠️ Limitations and Considerations

### Model Limitations
- Accuracy depends on dataset quality and diversity
- Works best with clear, front-facing photos
- May struggle with:
  - Heavy filters or makeup
  - Extreme lighting conditions
  - Multiple faces in one image
  - Non-frontal poses

### Ethical Considerations
- This tool is for educational/entertainment purposes only
- Not suitable for official or legal age verification
- Be mindful of privacy when uploading photos
- Results may have inherent biases from the training data

## 🔧 Troubleshooting

### Common Issues

1. **ImportError: No module named 'dlib'**
   - Solution: Install dlib separately: `pip install dlib`
   - Note: dlib may require CMake and C++ compiler

2. **Face detection not working**
   - The app falls back to OpenCV face detection
   - Try photos with clearer, more visible faces

3. **Model not found**
   - Run the setup script to create demo models
   - Or train your own model using the notebook

4. **Streamlit not running**
   - Ensure you're using Python 3.7+
   - Check all dependencies are installed

### Performance Tips

1. **For better predictions**:
   - Use high-quality, well-lit photos
   - Ensure the face is clearly visible
   - Avoid heavy filters or editing

2. **For faster processing**:
   - Use smaller image files (<1MB)
   - Ensure good internet connection for dependencies

## 📈 Future Improvements

- **Real-time camera support**
- **Batch processing for multiple images**
- **More sophisticated deep learning models**
- **Gender prediction alongside age**
- **Emotion detection**
- **Mobile app version**

## 👥 Contributing

Feel free to:
- Report issues and bugs
- Suggest improvements
- Submit pull requests
- Share your own datasets and models

## 📄 License

This project is open source and available under the MIT License.

## 📞 Support

For questions or issues:
1. Check the troubleshooting section above
2. Review the code comments and documentation
3. Open an issue on the project repository

---

**Created with ❤️ for learning and demonstration purposes**