"""
Simple Setup script for Age Prediction App - handles Python 3.12 compatibility
"""

import os
import subprocess
import sys

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print("❌ Python 3.7 or higher is required!")
        print(f"Current version: Python {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def install_basic_requirements():
    """Install basic packages with compatible versions"""
    print("\n📦 Installing basic packages...")

    basic_packages = [
        "streamlit",
        "pandas",
        "numpy",
        "opencv-python",
        "Pillow",
        "scikit-learn",
        "matplotlib",
        "seaborn"
    ]

    for package in basic_packages:
        try:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package} installed")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")
            return False

    print("✅ All basic packages installed successfully!")
    return True

def create_demo_models():
    """Create simple demo models for testing"""
    print("\n🤖 Creating demo models for testing...")
    try:
        import pickle
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor

        # Create demo training data
        np.random.seed(42)
        n_samples = 1000
        n_features = 50

        X = np.random.rand(n_samples, n_features)
        y = np.random.randint(1, 101, n_samples)  # Ages 1-100

        # Train Random Forest model
        rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
        rf_model.fit(X, y)

        # Save Random Forest model
        with open('age_prediction_model_random_forest.pkl', 'wb') as f:
            pickle.dump(rf_model, f)

        # Save feature names
        feature_names = [f'feature_{i}' for i in range(n_features)]
        with open('feature_names.pkl', 'wb') as f:
            pickle.dump(feature_names, f)

        print("✅ Demo models created successfully!")
        return True

    except Exception as e:
        print(f"❌ Error creating demo models: {e}")
        return False

def run_simple_app():
    """Run the simplified Streamlit application"""
    print("\n🚀 Starting simplified Streamlit app...")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "age_prediction_app_simple.py"])
    except KeyboardInterrupt:
        print("\n👋 App stopped by user")
    except Exception as e:
        print(f"❌ Error running app: {e}")

def main():
    """Main setup function"""
    print("Age Prediction App Setup (Simple Version)")
    print("=" * 50)

    # Check Python version
    if not check_python_version():
        return

    # Install basic requirements
    if not install_basic_requirements():
        print("\n⚠️  Package installation failed.")
        print("You can try installing manually:")
        for package in ["streamlit", "pandas", "opencv-python", "scikit-learn"]:
            print(f"pip install {package}")
        return

    # Check if models exist, create demo models if not
    if not os.path.exists('age_prediction_model_random_forest.pkl'):
        if not create_demo_models():
            print("\n⚠️  Demo model creation failed.")
            return
    else:
        print("✅ Existing models found")

    print("\n✅ Setup completed successfully!")
    print("\n📝 Features:")
    print("- Simple image processing (no complex dependencies)")
    print("- Face detection using OpenCV")
    print("- Age prediction with Random Forest")
    print("- Web interface with Streamlit")

    print("\n📝 Next Steps:")
    print("1. The app will start automatically")
    print("2. Open your browser to the provided URL (usually http://localhost:8501)")
    print("3. Upload a photo to get age predictions")

    # Ask user if they want to run the app
    try:
        user_input = input("\n🚀 Start the Streamlit app now? (y/n): ").lower().strip()
        if user_input in ['y', 'yes']:
            run_simple_app()
        else:
            print("\n💡 To run the app later, use: streamlit run age_prediction_app_simple.py")
    except:
        print("\n💡 To run the app, use: streamlit run age_prediction_app_simple.py")

if __name__ == "__main__":
    main()