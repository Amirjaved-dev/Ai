"""
Image feature extraction for age prediction
"""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
import dlib
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

class ImageFeatureExtractor:
    """
    Extract features from face images for age prediction
    """

    def __init__(self):
        # Initialize face detector
        try:
            self.face_detector = dlib.get_frontal_face_detector()
            self.shape_predictor = None  # Optional: for facial landmark detection
        except:
            print("Warning: dlib not available. Using OpenCV face detection.")
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.use_dlib = False
        else:
            self.use_dlib = True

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

        if self.use_dlib:
            faces = self.face_detector(gray, 1)
            if len(faces) == 0:
                return None
            # Return the first detected face
            face = faces[0]
            return (face.left(), face.top(), face.right() - face.left(), face.bottom() - face.top())
        else:
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) == 0:
                return None
            # Return the first detected face
            return faces[0]

    def extract_basic_features(self, img):
        """Extract basic image features"""
        # Convert to different color spaces
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

        features = {}

        # Basic color statistics
        for i, color_space in enumerate(['gray', 'hsv', 'lab']):
            if color_space == 'gray':
                channel = gray
            elif color_space == 'hsv':
                channel = hsv[:, :, 0]  # Hue channel
            else:
                channel = lab[:, :, 0]  # Lightness channel

            features[f'{color_space}_mean'] = np.mean(channel)
            features[f'{color_space}_std'] = np.std(channel)
            features[f'{color_space}_skew'] = float(self._skewness(channel))
            features[f'{color_space}_kurtosis'] = float(self._kurtosis(channel))

        # Texture features using LBP
        lbp = local_binary_pattern(gray, 24, 8, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=10)
        lbp_hist = lbp_hist.astype(float)
        lbp_hist /= (lbp_hist.sum() + 1e-7)  # Normalize

        for i, val in enumerate(lbp_hist):
            features[f'lbp_hist_{i}'] = val

        # Edge detection features
        edges = cv2.Canny(gray, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])

        return features

    def extract_wrinkle_features(self, face_img):
        """Extract wrinkle-related features from face region"""
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

        # Gabor filters for texture analysis
        features = {}

        # Apply multiple Gabor filters
        for theta in [0, 30, 60, 90, 120, 150]:
            for frequency in [0.1, 0.3, 0.5]:
                real, _ = cv2.getGaborKernel((15, 15), 3, np.radians(theta),
                                            2*np.pi*frequency, 0.5, 0, ktype=cv2.CV_32F)
                filtered = cv2.filter2D(gray, cv2.CV_8UC3, real)
                features[f'gabor_{theta}_{frequency}_mean'] = np.mean(filtered)
                features[f'gabor_{theta}_{frequency}_std'] = np.std(filtered)

        return features

    def extract_skin_features(self, face_img):
        """Extract skin-related features"""
        # Convert to different color spaces for skin analysis
        hsv = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(face_img, cv2.COLOR_BGR2LAB)

        features = {}

        # Skin color statistics in HSV
        features['skin_hue_mean'] = np.mean(hsv[:, :, 0])
        features['skin_saturation_mean'] = np.mean(hsv[:, :, 1])
        features['skin_value_mean'] = np.mean(hsv[:, :, 2])

        # Skin luminance in LAB
        features['skin_luminance_mean'] = np.mean(lab[:, :, 0])
        features['skin_luminance_std'] = np.std(lab[:, :, 0])

        # Contrast features
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        contrast = gray.std()
        features['skin_contrast'] = contrast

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
        else:
            x, y, w, h = face_coords
            face_img = img[y:y+h, x:x+w]

        # Extract all feature types
        all_features = {}

        # Basic features
        basic_features = self.extract_basic_features(face_img)
        all_features.update(basic_features)

        # Wrinkle features (if face detected)
        if face_coords is not None:
            wrinkle_features = self.extract_wrinkle_features(face_img)
            all_features.update(wrinkle_features)

            # Skin features
            skin_features = self.extract_skin_features(face_img)
            all_features.update(skin_features)

        return all_features

    def features_to_vector(self, features):
        """Convert features dictionary to vector format"""
        if features is None:
            return np.zeros(100)  # Return zero vector if no features

        # Sort features by name for consistent ordering
        feature_names = sorted(features.keys())
        feature_vector = [features[name] for name in feature_names]

        return np.array(feature_vector)

    def _skewness(self, data):
        """Calculate skewness"""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 3)

    def _kurtosis(self, data):
        """Calculate kurtosis"""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 4)

def create_feature_extractor():
    """Create and return a feature extractor instance"""
    return ImageFeatureExtractor()