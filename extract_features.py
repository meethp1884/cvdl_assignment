"""
Feature Extraction and FAISS Index Builder
===========================================
This script extracts deep features from training images using a pre-trained CNN
and builds a FAISS index for fast similarity search.

No annotations needed - works with raw images only!
"""

import os
import numpy as np
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import faiss
import pickle
from tqdm import tqdm

# Configuration
TRAIN_DIR = '../data/train'
OUTPUT_DIR = '../faiss_index'
FEATURE_MODEL = 'resnet50'  # Options: resnet50, resnet101, efficientnet_b0
FEATURE_DIM = 2048  # ResNet50 output dimension (change for other models)
INDEX_TYPE = 'L2'  # L2 (Euclidean) or IP (Inner Product/Cosine)

class FeatureExtractor:
    """Extract deep features from images using pre-trained CNN."""
    
    def __init__(self, model_name='resnet50', use_gpu=False):
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load pre-trained model
        if model_name == 'resnet50':
            self.model = models.resnet50(pretrained=True)
            self.model = torch.nn.Sequential(*list(self.model.children())[:-1])  # Remove FC layer
            self.feature_dim = 2048
        elif model_name == 'resnet101':
            self.model = models.resnet101(pretrained=True)
            self.model = torch.nn.Sequential(*list(self.model.children())[:-1])
            self.feature_dim = 2048
        elif model_name == 'efficientnet_b0':
            self.model = models.efficientnet_b0(pretrained=True)
            self.model.classifier = torch.nn.Identity()  # Remove classifier
            self.feature_dim = 1280
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def extract(self, image_path):
        """Extract feature vector from a single image."""
        try:
            # Load image
            img = Image.open(image_path).convert('RGB')
            
            # Preprocess
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.model(img_tensor)
            
            # Flatten and convert to numpy
            features = features.squeeze().cpu().numpy()
            
            # Normalize features (important for similarity search)
            features = features / np.linalg.norm(features)
            
            return features
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            return None

def build_faiss_index(features, index_type='L2'):
    """
    Build FAISS index from feature vectors.
    
    Args:
        features: numpy array of shape (N, D) where N=num_images, D=feature_dim
        index_type: 'L2' for Euclidean distance, 'IP' for Inner Product
    
    Returns:
        FAISS index object
    """
    dimension = features.shape[1]
    
    if index_type == 'L2':
        # L2 (Euclidean) distance
        index = faiss.IndexFlatL2(dimension)
    elif index_type == 'IP':
        # Inner Product (cosine similarity after normalization)
        index = faiss.IndexFlatIP(dimension)
    else:
        raise ValueError(f"Unknown index type: {index_type}")
    
    # Add features to index
    index.add(features.astype('float32'))
    
    print(f"FAISS index built: {index.ntotal} vectors, dimension {dimension}")
    return index

def process_train_images(train_dir, extractor, output_dir):
    """Process all training images and build FAISS index."""
    
    # Get all image files
    image_files = []
    supported_formats = ['.jpg', '.jpeg', '.png']
    
    for filename in os.listdir(train_dir):
        if any(filename.lower().endswith(fmt) for fmt in supported_formats):
            image_files.append(filename)
    
    if not image_files:
        print(f"No images found in {train_dir}")
        return None, None, None
    
    print(f"Found {len(image_files)} training images")
    
    # Extract features
    features_list = []
    valid_files = []
    
    print("Extracting features from training images...")
    for filename in tqdm(image_files, desc="Processing"):
        image_path = os.path.join(train_dir, filename)
        features = extractor.extract(image_path)
        
        if features is not None:
            features_list.append(features)
            valid_files.append(filename)
    
    if not features_list:
        print("No features extracted!")
        return None, None, None
    
    # Convert to numpy array
    features_array = np.vstack(features_list)
    print(f"Feature matrix shape: {features_array.shape}")
    
    # Build FAISS index
    print(f"Building FAISS index (type: {INDEX_TYPE})...")
    index = build_faiss_index(features_array, INDEX_TYPE)
    
    return index, features_array, valid_files

def save_index_and_metadata(index, features, filenames, output_dir):
    """Save FAISS index and metadata to disk."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save FAISS index
    index_path = os.path.join(output_dir, 'train.index')
    faiss.write_index(index, index_path)
    print(f"FAISS index saved to: {index_path}")
    
    # Save features (optional, for analysis)
    features_path = os.path.join(output_dir, 'train_features.npy')
    np.save(features_path, features)
    print(f"Features saved to: {features_path}")
    
    # Save filename mapping
    metadata_path = os.path.join(output_dir, 'train_filenames.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(filenames, f)
    print(f"Filenames saved to: {metadata_path}")
    
    # Save configuration
    config = {
        'model': FEATURE_MODEL,
        'feature_dim': FEATURE_DIM,
        'index_type': INDEX_TYPE,
        'num_images': len(filenames)
    }
    config_path = os.path.join(output_dir, 'config.pkl')
    with open(config_path, 'wb') as f:
        pickle.dump(config, f)
    print(f"Config saved to: {config_path}")

def main():
    """Main function to extract features and build index."""
    print("="*60)
    print("Feature Extraction & FAISS Index Builder")
    print("="*60)
    
    # Get absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    train_dir = os.path.join(script_dir, TRAIN_DIR)
    output_dir = os.path.join(script_dir, OUTPUT_DIR)
    
    if not os.path.exists(train_dir):
        print(f"Error: Training directory not found: {train_dir}")
        return
    
    # Check for GPU
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        print("✓ GPU available - using CUDA for feature extraction")
    else:
        print("⚠ No GPU found - using CPU (slower)")
    
    # Initialize feature extractor
    print(f"\nLoading pre-trained model: {FEATURE_MODEL}...")
    extractor = FeatureExtractor(model_name=FEATURE_MODEL, use_gpu=use_gpu)
    
    # Process images and build index
    print(f"\nProcessing images from: {train_dir}")
    index, features, filenames = process_train_images(train_dir, extractor, output_dir)
    
    if index is None:
        print("Failed to build index!")
        return
    
    # Save everything
    print("\nSaving index and metadata...")
    save_index_and_metadata(index, features, filenames, output_dir)
    
    print("\n" + "="*60)
    print("Feature Extraction Complete!")
    print("="*60)
    print(f"Total images indexed: {len(filenames)}")
    print(f"Feature dimension: {features.shape[1]}")
    print(f"Index type: {INDEX_TYPE}")
    print(f"\nOutput directory: {output_dir}")
    print("\nNext step: Run search_similar_images.py to query test images")

if __name__ == "__main__":
    main()
