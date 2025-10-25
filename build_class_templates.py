"""
Build Class Templates from Sample Annotations
==============================================
This script extracts object patches from annotated samples to create
FAISS-searchable templates for each class.
"""

import os
import json
import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from shapely.geometry import shape, box as shapely_box
import faiss
import pickle
from tqdm import tqdm

# Configuration
SAMPLES_DIR = '../data/samples'
OUTPUT_DIR = '../class_templates'
FEATURE_MODEL = 'resnet50'
MIN_PATCH_SIZE = 32  # Minimum object size to extract

class FeatureExtractor:
    """Extract deep features using pre-trained CNN."""
    
    def __init__(self, model_name='resnet50', use_gpu=False):
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained model
        if model_name == 'resnet50':
            self.model = models.resnet50(pretrained=True)
            self.model = torch.nn.Sequential(*list(self.model.children())[:-1])
            self.feature_dim = 2048
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def extract(self, image_patch):
        """Extract feature vector from image patch (numpy array)."""
        try:
            # Convert to PIL Image
            if len(image_patch.shape) == 2:  # Grayscale
                image_patch = cv2.cvtColor(image_patch, cv2.COLOR_GRAY2RGB)
            elif image_patch.shape[2] == 4:  # RGBA
                image_patch = cv2.cvtColor(image_patch, cv2.COLOR_RGBA2RGB)
            
            img = Image.fromarray(image_patch)
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                features = self.model(img_tensor)
            
            features = features.squeeze().cpu().numpy()
            features = features / np.linalg.norm(features)  # Normalize
            
            return features
        except Exception as e:
            print(f"Error extracting features: {str(e)}")
            return None

def extract_bbox_from_geometry(geom, img_width, img_height):
    """Extract bounding box from geometry."""
    bounds = geom.bounds  # (minx, miny, maxx, maxy)
    
    x_min = int(max(0, bounds[0]))
    y_min = int(max(0, bounds[1]))
    x_max = int(min(img_width, bounds[2]))
    y_max = int(min(img_height, bounds[3]))
    
    return x_min, y_min, x_max, y_max

def process_annotated_samples(samples_dir, extractor):
    """Process all annotated samples and extract object patches."""
    
    class_templates = {}  # {class_name: [features]}
    class_patches = {}    # {class_name: [patch_images]} for visualization
    class_stats = {}      # {class_name: count}
    
    print("Processing annotated samples...")
    
    # Walk through samples directory
    for root, dirs, files in os.walk(samples_dir):
        if 'images' in root or 'labels' in root:
            continue
        
        json_files = [f for f in files if f.endswith('.json')]
        
        for json_file in tqdm(json_files, desc="Processing samples"):
            json_path = os.path.join(root, json_file)
            base_name = json_file.replace('.json', '')
            
            # Find corresponding image
            image_path = None
            for ext in ['.jpg', '.jpeg', '.png', '.tif', '.tiff']:
                img_candidate = os.path.join(root, base_name + ext)
                if os.path.exists(img_candidate):
                    image_path = img_candidate
                    break
            
            if not image_path:
                continue
            
            # Read image
            img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            
            # Handle different channel counts
            if len(img.shape) == 2:  # Grayscale
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:  # RGBA
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            elif img.shape[2] == 1:  # Single channel
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            img_height, img_width = img.shape[:2]
            
            # Read JSON
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
            except:
                continue
            
            features = data.get('features', [])
            
            for feature in features:
                class_name = feature.get('properties', {}).get('Class Name', 'unknown')
                geometry = shape(feature['geometry'])
                
                # Get bounding box
                x_min, y_min, x_max, y_max = extract_bbox_from_geometry(geometry, img_width, img_height)
                
                # Skip too small patches
                if (x_max - x_min) < MIN_PATCH_SIZE or (y_max - y_min) < MIN_PATCH_SIZE:
                    continue
                
                # Extract patch
                patch = img[y_min:y_max, x_min:x_max]
                
                if patch.size == 0:
                    continue
                
                # Extract features
                patch_features = extractor.extract(patch)
                
                if patch_features is not None:
                    if class_name not in class_templates:
                        class_templates[class_name] = []
                        class_patches[class_name] = []
                        class_stats[class_name] = 0
                    
                    class_templates[class_name].append(patch_features)
                    class_patches[class_name].append(patch)
                    class_stats[class_name] += 1
    
    return class_templates, class_patches, class_stats

def build_class_indices(class_templates):
    """Build FAISS index for each class."""
    
    class_indices = {}
    
    for class_name, features_list in class_templates.items():
        if not features_list:
            continue
        
        # Convert to numpy array
        features_array = np.vstack(features_list).astype('float32')
        
        # Build FAISS index
        dimension = features_array.shape[1]
        index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity)
        index.add(features_array)
        
        class_indices[class_name] = index
        
        print(f"✓ Built index for '{class_name}': {index.ntotal} templates")
    
    return class_indices

def save_templates(class_indices, class_templates, class_stats, output_dir):
    """Save class templates and indices."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save FAISS indices
    for class_name, index in class_indices.items():
        index_path = os.path.join(output_dir, f'{class_name}.index')
        faiss.write_index(index, index_path)
    
    # Save metadata
    metadata = {
        'classes': list(class_indices.keys()),
        'class_stats': class_stats,
        'feature_dim': 2048
    }
    
    metadata_path = os.path.join(output_dir, 'metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"\n✓ Saved templates to: {output_dir}")

def main():
    """Main function."""
    print("="*60)
    print("Building Class Templates from Annotated Samples")
    print("="*60)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    samples_dir = os.path.join(script_dir, SAMPLES_DIR)
    output_dir = os.path.join(script_dir, OUTPUT_DIR)
    
    if not os.path.exists(samples_dir):
        print(f"Error: Samples directory not found: {samples_dir}")
        return
    
    # Initialize feature extractor
    print("\nInitializing feature extractor...")
    use_gpu = torch.cuda.is_available()
    extractor = FeatureExtractor(model_name=FEATURE_MODEL, use_gpu=use_gpu)
    
    # Process samples
    print("\nExtracting object patches from annotated samples...")
    class_templates, class_patches, class_stats = process_annotated_samples(samples_dir, extractor)
    
    if not class_templates:
        print("No templates extracted!")
        return
    
    # Build indices
    print("\nBuilding FAISS indices for each class...")
    class_indices = build_class_indices(class_templates)
    
    # Save
    save_templates(class_indices, class_templates, class_stats, output_dir)
    
    # Summary
    print("\n" + "="*60)
    print("Template Building Complete!")
    print("="*60)
    print(f"Total classes: {len(class_indices)}")
    for class_name, count in class_stats.items():
        print(f"  - {class_name}: {count} templates")
    print(f"\nTemplates saved to: {output_dir}")
    print("\nNext: Run detect_objects_faiss.py to detect objects in images")

if __name__ == "__main__":
    main()
