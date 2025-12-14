"""
Simplified Image feature extraction for age prediction (no external dependencies beyond opencv)
"""

import cv2
import numpy as np
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

class SimpleImageFeatureExtractor:
    """
    Extract features from face images for age prediction (simplified version)
    """

    def __init__(self):
        # Initialize face detector using OpenCV
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def load_image(self, image_path):
        """Load and preprocess image"""
        try:
            # Load image
            if isinstance(image_path, str):
                img = cv2.imread(image_path)
            else:
                # Handle PIL Image or numpy array
                img = np.array(image_path)
                if len(img.shape) == 3 and img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            if img is None:
                raise ValueError("Could not load image")

            return img
        except Exception as e:
            print(f"Error loading image: {e}")
            return None

    def detect_face(self, img):
        """Detect face in image"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) == 0:
            return None

        # Return the largest detected face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        return largest_face

    def extract_color_features(self, img):
        """Extract color-based features"""
        # Convert to different color spaces
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

        features = {}

        # Basic color statistics
        for i, (color_space, channel) in enumerate([
            ('gray', gray),
            ('hsv', hsv[:, :, 0]),  # Hue channel
            ('lab', lab[:, :, 0])   # Lightness channel
        ]):
            features[f'{color_space}_mean'] = np.mean(channel)
            features[f'{color_space}_std'] = np.std(channel)
            features[f'{color_space}_min'] = np.min(channel)
            features[f'{color_space}_max'] = np.max(channel)

        # RGB channel statistics
        for i, color in enumerate(['Blue', 'Green', 'Red']):
            channel = img[:, :, i]
            features[f'rgb_{color.lower()}_mean'] = np.mean(channel)
            features[f'rgb_{color.lower()}_std'] = np.std(channel)

        return features

    def extract_texture_features(self, gray_img):
        """Extract texture features using simple methods"""
        features = {}

        # Edge detection
        edges = cv2.Canny(gray_img, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features['edge_mean'] = np.mean(edges)
        features['edge_std'] = np.std(edges)

        # Simple texture measure using variance filter
        kernel = np.ones((3, 3), np.float32) / 9
        blurred = cv2.filter2D(gray_img, -1, kernel)
        texture_map = cv2.absdiff(gray_img, blurred)
        features['texture_variance'] = np.var(texture_map)
        features['texture_mean'] = np.mean(texture_map)

        # Gradient features
        grad_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        features['gradient_mean'] = np.mean(gradient_magnitude)
        features['gradient_std'] = np.std(gradient_magnitude)

        return features

    def extract_histogram_features(self, img):
        """Extract histogram-based features"""
        features = {}

        # Color histograms
        for i, color in enumerate(['blue', 'green', 'red']):
            hist = cv2.calcHist([img], [i], None, [16], [0, 256])
            hist = hist.flatten() / hist.sum()  # Normalize
            for j, val in enumerate(hist):
                features[f'hist_{color}_{j}'] = val

        # Grayscale histogram
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
        gray_hist = gray_hist.flatten() / gray_hist.sum()
        for j, val in enumerate(gray_hist):
            features[f'hist_gray_{j}'] = val

        return features

    def extract_all_features(self, image_path):
        """Extract all features from an image"""
        # Load image
        img = self.load_image(image_path)
        if img is None:
            return None

        # Detect face
        face_coords = self.detect_face(img)
        if face_coords is None:
            # If no face detected, use the entire image
            face_img = img
            gray_face = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            x, y, w, h = face_coords
            face_img = img[y:y+h, x:x+w]
            gray_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

        # Extract all feature types
        all_features = {}

        # Color features
        color_features = self.extract_color_features(face_img)
        all_features.update(color_features)

        # Texture features
        texture_features = self.extract_texture_features(gray_face)
        all_features.update(texture_features)

        # Histogram features
        hist_features = self.extract_histogram_features(face_img)
        all_features.update(hist_features)

        return all_features

    def features_to_vector(self, features):
        """Convert features dictionary to vector format"""
        if features is None:
            return np.zeros(50)  # Return zero vector if no features

        # Sort features by name for consistent ordering
        feature_names = sorted(features.keys())
        feature_vector = [features[name] for name in feature_names]

        return np.array(feature_vector)

def create_simple_feature_extractor():
    """Create and return a simple feature extractor instance"""
    return SimpleImageFeatureExtractor()