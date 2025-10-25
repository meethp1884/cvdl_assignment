"""
FAISS-Based Object Detection with Sliding Window
=================================================
This script detects objects in images using:
1. Class templates from annotated samples
2. Sliding window (chipping) approach
3. FAISS similarity search for classification
"""

import os
import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import faiss
import pickle
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Configuration
TRAIN_DIR = '../data/train'
TEST_DIR = '../data/test'
TEMPLATES_DIR = '../class_templates'
OUTPUT_CSV = '../detection_results.csv'

# Detection parameters
WINDOW_SIZES = [64, 128, 256]  # Multiple scales
STRIDE = 32  # Sliding window stride
SIMILARITY_THRESHOLD = 0.6  # Minimum similarity to consider as detection
NMS_THRESHOLD = 0.3  # Non-maximum suppression threshold

class FeatureExtractor:
    """Extract deep features using pre-trained CNN."""
    
    def __init__(self, model_name='resnet50', use_gpu=False):
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained model
        self.model = models.resnet50(pretrained=True)
        self.model = torch.nn.Sequential(*list(self.model.children())[:-1])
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
        """Extract feature vector from image patch."""
        try:
            # Handle different channel counts
            if len(image_patch.shape) == 2:  # Grayscale
                image_patch = cv2.cvtColor(image_patch, cv2.COLOR_GRAY2RGB)
            elif image_patch.shape[2] == 4:  # RGBA
                image_patch = cv2.cvtColor(image_patch, cv2.COLOR_RGBA2RGB)
            elif image_patch.shape[2] == 1:  # Single channel
                image_patch = cv2.cvtColor(image_patch, cv2.COLOR_GRAY2RGB)
            
            img = Image.fromarray(image_patch)
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                features = self.model(img_tensor)
            
            features = features.squeeze().cpu().numpy()
            features = features / np.linalg.norm(features)  # Normalize
            
            return features
        except Exception as e:
            return None

def load_class_templates(templates_dir):
    """Load class templates and FAISS indices."""
    
    metadata_path = os.path.join(templates_dir, 'metadata.pkl')
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")
    
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    class_indices = {}
    for class_name in metadata['classes']:
        index_path = os.path.join(templates_dir, f'{class_name}.index')
        if os.path.exists(index_path):
            class_indices[class_name] = faiss.read_index(index_path)
    
    print(f"✓ Loaded {len(class_indices)} class templates")
    return class_indices, metadata

def read_image_robust(image_path):
    """Read image and convert to RGB regardless of format.
    For 4-channel TIF (RGB+NIR), we keep all 4 channels for better feature extraction.
    """
    
    # Try reading with different flags
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    
    if img is None:
        return None
    
    # Handle different channel counts
    if len(img.shape) == 2:  # Grayscale
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif len(img.shape) == 3:
        if img.shape[2] == 1:  # Single channel
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:  # RGBA or RGB+NIR
            # For satellite imagery, 4th channel is often NIR (Near-Infrared)
            # We convert to RGB for CNN (ResNet expects 3 channels)
            # But we could also use NIR for better detection
            # Option 1: Use RGB only (standard)
            # img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            
            # Option 2: Use RGB + NIR by creating false color composite
            # Replace Blue with NIR for better vegetation/object detection
            rgb = img[:, :, :3]  # RGB channels
            nir = img[:, :, 3]   # NIR channel
            # Create false color: NIR-R-G (common for satellite imagery)
            img = np.stack([nir, rgb[:,:,0], rgb[:,:,1]], axis=2)
        # else: already BGR (3 channels)
    
    return img

def sliding_window_detect(image, extractor, class_indices, window_sizes, stride, threshold):
    """Detect objects using sliding window approach."""
    
    detections = []  # List of (x_min, y_min, x_max, y_max, class_name, confidence)
    
    img_height, img_width = image.shape[:2]
    
    # Try multiple window sizes
    for window_size in window_sizes:
        # Sliding window
        for y in range(0, img_height - window_size + 1, stride):
            for x in range(0, img_width - window_size + 1, stride):
                # Extract patch
                patch = image[y:y+window_size, x:x+window_size]
                
                if patch.size == 0:
                    continue
                
                # Extract features
                patch_features = extractor.extract(patch)
                
                if patch_features is None:
                    continue
                
                # Query each class index
                best_class = None
                best_similarity = 0.0
                
                for class_name, index in class_indices.items():
                    # Search FAISS index
                    query = patch_features.reshape(1, -1).astype('float32')
                    distances, indices = index.search(query, k=1)
                    
                    # Convert distance to similarity (for inner product)
                    similarity = distances[0][0]
                    
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_class = class_name
                
                # Add detection if above threshold
                if best_similarity >= threshold and best_class is not None:
                    detections.append({
                        'x_min': x,
                        'y_min': y,
                        'x_max': x + window_size,
                        'y_max': y + window_size,
                        'class': best_class,
                        'confidence': float(best_similarity)
                    })
    
    return detections

def non_maximum_suppression(detections, nms_threshold=0.3):
    """Apply NMS to remove overlapping detections."""
    
    if not detections:
        return []
    
    # Convert to numpy arrays
    boxes = np.array([[d['x_min'], d['y_min'], d['x_max'], d['y_max']] for d in detections])
    scores = np.array([d['confidence'] for d in detections])
    
    # Compute areas
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    
    # Sort by confidence
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        # Compute IoU with remaining boxes
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        
        # Keep only boxes with IoU below threshold
        inds = np.where(iou <= nms_threshold)[0]
        order = order[inds + 1]
    
    return [detections[i] for i in keep]

def process_image(image_path, filename, extractor, class_indices):
    """Process a single image and detect objects."""
    
    # Read image
    img = read_image_robust(image_path)
    
    if img is None:
        return []
    
    # Detect objects with sliding window
    detections = sliding_window_detect(
        img, extractor, class_indices, 
        WINDOW_SIZES, STRIDE, SIMILARITY_THRESHOLD
    )
    
    # Apply NMS
    detections = non_maximum_suppression(detections, NMS_THRESHOLD)
    
    # Add filename to each detection
    for det in detections:
        det['target_imagery_file_name'] = filename
    
    return detections

def process_directory(dir_path, dir_name, extractor, class_indices):
    """Process all images in a directory.
    Now processes TIF files and merges with JPG when both exist.
    """
    
    if not os.path.exists(dir_path):
        print(f"Directory not found: {dir_path}")
        return []
    
    # Get all image files (including TIF)
    all_files = os.listdir(dir_path)
    
    # Group files by base name (without extension)
    image_groups = {}
    for filename in all_files:
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff')):
            base_name = os.path.splitext(filename)[0]
            ext = os.path.splitext(filename)[1].lower()
            
            if base_name not in image_groups:
                image_groups[base_name] = {}
            image_groups[base_name][ext] = filename
    
    if not image_groups:
        print(f"No images found in {dir_path}")
        return []
    
    print(f"\nProcessing {len(image_groups)} unique images from {dir_name}...")
    print(f"(Processing TIF files with 4-channel NIR data when available)")
    
    all_detections = []
    
    for base_name, files in tqdm(image_groups.items(), desc=f"Detecting in {dir_name}"):
        # Prefer TIF (has NIR band) over JPG
        if '.tif' in files:
            filename = files['.tif']
        elif '.tiff' in files:
            filename = files['.tiff']
        elif '.jpg' in files:
            filename = files['.jpg']
        elif '.jpeg' in files:
            filename = files['.jpeg']
        elif '.png' in files:
            filename = files['.png']
        else:
            continue
        
        image_path = os.path.join(dir_path, filename)
        detections = process_image(image_path, filename, extractor, class_indices)
        all_detections.extend(detections)
    
    return all_detections

def export_to_csv(detections, output_path):
    """Export detections to CSV in required format."""
    
    # Required columns: x_min,y_min,x_max,y_max,searched_object_name,target_imagery_file_name,confidence_score
    
    rows = []
    for det in detections:
        rows.append({
            'x_min': det['x_min'],
            'y_min': det['y_min'],
            'x_max': det['x_max'],
            'y_max': det['y_max'],
            'searched_object_name': det['class'],
            'target_imagery_file_name': det['target_imagery_file_name'],
            'confidence_score': det['confidence']
        })
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    
    print(f"\n✓ Results saved to: {output_path}")
    print(f"Total detections: {len(df)}")
    
    # Print summary
    if not df.empty:
        print("\nDetection Summary:")
        print(df.groupby('searched_object_name').size().to_string())
        print(f"\nAverage confidence: {df['confidence_score'].mean():.3f}")
        print(f"Images with detections: {df['target_imagery_file_name'].nunique()}")

def main():
    """Main detection function."""
    print("="*60)
    print("FAISS-Based Object Detection")
    print("="*60)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    train_dir = os.path.join(script_dir, TRAIN_DIR)
    test_dir = os.path.join(script_dir, TEST_DIR)
    templates_dir = os.path.join(script_dir, TEMPLATES_DIR)
    output_csv = os.path.join(script_dir, OUTPUT_CSV)
    
    # Check if templates exist
    if not os.path.exists(templates_dir):
        print(f"Error: Templates not found: {templates_dir}")
        print("Please run build_class_templates.py first!")
        return
    
    # Load class templates
    print("\nLoading class templates...")
    class_indices, metadata = load_class_templates(templates_dir)
    
    if not class_indices:
        print("No class templates loaded!")
        return
    
    print(f"Loaded classes: {', '.join(metadata['classes'])}")
    
    # Initialize feature extractor
    print("\nInitializing feature extractor...")
    use_gpu = torch.cuda.is_available()
    print(f"Using device: {'GPU' if use_gpu else 'CPU'}")
    extractor = FeatureExtractor(use_gpu=use_gpu)
    
    # Process train directory
    print(f"\nProcessing training images...")
    train_detections = process_directory(train_dir, 'train', extractor, class_indices)
    
    # Process test directory
    print(f"\nProcessing test images...")
    test_detections = process_directory(test_dir, 'test', extractor, class_indices)
    
    # Combine all detections
    all_detections = train_detections + test_detections
    
    if not all_detections:
        print("\n⚠️ No objects detected!")
        print("Try lowering SIMILARITY_THRESHOLD or checking your templates.")
        return
    
    # Export to CSV
    export_to_csv(all_detections, output_csv)
    
    print("\n" + "="*60)
    print("Detection Complete!")
    print("="*60)
    print(f"\nOutput: {output_csv}")
    print("Format: x_min,y_min,x_max,y_max,searched_object_name,target_imagery_file_name,confidence_score")

if __name__ == "__main__":
    main()
