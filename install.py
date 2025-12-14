"""
Installation script for Age Prediction App - Python 3.12 compatible
"""

import os
import subprocess
import sys

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print("Python 3.7 or higher is required!")
        print(f"Current version: Python {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def install_packages():
    """Install required packages"""
    print("\nInstalling required packages...")

    packages = [
        "streamlit",
        "pandas",
        "numpy",
        "opencv-python",
        "Pillow",
        "scikit-learn",
        "matplotlib",
        "seaborn"
    ]

    success_count = 0
    for package in packages:
        try:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[OK] {package} installed")
            success_count += 1
        except subprocess.CalledProcessError:
            print(f"[FAILED] Could not install {package}")

    if success_count == len(packages):
        print(f"\nAll {success_count} packages installed successfully!")
        return True
    else:
        print(f"\nInstalled {success_count}/{len(packages)} packages")
        return success_count >= 6  # At least 6 packages needed

def create_demo_models():
    """Create demo models for testing"""
    print("\nCreating demo models...")
    try:
        import pickle
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor

        # Create demo training data
        np.random.seed(42)
        n_samples = 1000
        n_features = 50

        X = np.random.rand(n_samples, n_features)
        y = np.random.randint(1, 101, n_samples)

        # Train model
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(X, y)

        # Save model
        with open('age_prediction_model_random_forest.pkl', 'wb') as f:
            pickle.dump(model, f)

        # Save feature names
        feature_names = [f'feature_{i}' for i in range(n_features)]
        with open('feature_names.pkl', 'wb') as f:
            pickle.dump(feature_names, f)

        print("Demo models created successfully!")
        return True

    except Exception as e:
        print(f"Error creating models: {e}")
        return False

def main():
    """Main installation function"""
    print("=" * 50)
    print("Age Prediction App - Installation")
    print("=" * 50)

    # Check Python version
    if not check_python_version():
        input("\nPress Enter to exit...")
        return

    # Install packages
    if not install_packages():
        print("\nInstallation failed. Please try manual installation:")
        for package in ["streamlit", "pandas", "opencv-python", "scikit-learn"]:
            print(f"pip install {package}")
        input("\nPress Enter to exit...")
        return

    # Create demo models
    if not create_demo_models():
        print("\nCould not create demo models.")
        input("\nPress Enter to exit...")
        return

    print("\n" + "=" * 50)
    print("Installation completed successfully!")
    print("=" * 50)
    print("\nTo run the app:")
    print("streamlit run age_prediction_app_simple.py")
    print("\nOr use Python:")
    print("python -m streamlit run age_prediction_app_simple.py")

    # Ask to run app
    try:
        choice = input("\nStart the app now? (y/n): ").lower().strip()
        if choice in ['y', 'yes']:
            print("\nStarting Streamlit app...")
            subprocess.run([sys.executable, "-m", "streamlit", "run", "age_prediction_app_simple.py"])
    except KeyboardInterrupt:
        print("\nInstallation completed. Run the app manually to start.")
    except Exception as e:
        print(f"Error starting app: {e}")

if __name__ == "__main__":
    main()