"""
Setup script for Age Prediction App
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

def install_requirements():
    """Install required packages"""
    print("\n📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        return False

def create_sample_models():
    """Create simple demo models for testing"""
    print("\n🤖 Creating demo models for testing...")
    try:
        import pickle
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression

        # Create demo training data
        np.random.seed(42)
        n_samples = 1000
        n_features = 50

        X = np.random.rand(n_samples, n_features)
        y = np.random.randint(1, 101, n_samples)  # Ages 1-100

        # Train models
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

def run_streamlit_app():
    """Run the Streamlit application"""
    print("\n🚀 Starting Streamlit app...")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "age_prediction_app.py"])
    except KeyboardInterrupt:
        print("\n👋 App stopped by user")
    except Exception as e:
        print(f"❌ Error running app: {e}")

def main():
    """Main setup function"""
    print("🔧 Age Prediction App Setup")
    print("=" * 40)

    # Check Python version
    if not check_python_version():
        return

    # Install requirements
    if not install_requirements():
        print("\n⚠️  Package installation failed. You may need to install manually:")
        print("pip install -r requirements.txt")
        return

    # Check if models exist, create demo models if not
    if not os.path.exists('age_prediction_model_random_forest.pkl'):
        if not create_sample_models():
            print("\n⚠️  Demo model creation failed. You may need to run the Jupyter notebook first.")
            return
    else:
        print("✅ Existing models found")

    print("\n✅ Setup completed successfully!")
    print("\n📝 Next Steps:")
    print("1. For better accuracy, run the Jupyter notebook with your dataset")
    print("2. The app will start automatically")
    print("3. Open your browser to the provided URL (usually http://localhost:8501)")

    # Ask user if they want to run the app
    try:
        user_input = input("\n🚀 Start the Streamlit app now? (y/n): ").lower().strip()
        if user_input in ['y', 'yes']:
            run_streamlit_app()
        else:
            print("\n💡 To run the app later, use: streamlit run age_prediction_app.py")
    except:
        print("\n💡 To run the app, use: streamlit run age_prediction_app.py")

if __name__ == "__main__":
    main()