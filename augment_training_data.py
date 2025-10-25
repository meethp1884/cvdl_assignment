"""
Data Augmentation Script for Object Detection
==============================================
This script creates augmented copies of your training images to increase dataset size.
Augmentation techniques: flip, rotate, brightness, contrast, etc.
"""

import os
import cv2
import numpy as np
import json
import shutil
from shapely.geometry import shape, mapping, box as shapely_box
from shapely.affinity import rotate as shapely_rotate, scale as shapely_scale

# Configuration
SAMPLES_DIR = '../data/samples'
OUTPUT_DIR = '../data/samples_augmented'
AUGMENTATIONS_PER_IMAGE = 5  # Create 5 variations per image

def augment_image_and_boxes(image, geometries, aug_type):
    """
    Augment image and corresponding bounding boxes.
    
    Args:
        image: numpy array (H, W, 3)
        geometries: list of shapely geometries
        aug_type: type of augmentation to apply
    
    Returns:
        augmented_image, augmented_geometries
    """
    h, w = image.shape[:2]
    aug_geometries = []
    
    if aug_type == 'flip_horizontal':
        # Flip image horizontally
        aug_image = cv2.flip(image, 1)
        # Flip geometries
        for geom in geometries:
            coords = list(geom.exterior.coords)
            flipped_coords = [(w - x, y) for x, y in coords]
            aug_geometries.append(type(geom)(flipped_coords))
    
    elif aug_type == 'flip_vertical':
        # Flip image vertically
        aug_image = cv2.flip(image, 0)
        # Flip geometries
        for geom in geometries:
            coords = list(geom.exterior.coords)
            flipped_coords = [(x, h - y) for x, y in coords]
            aug_geometries.append(type(geom)(flipped_coords))
    
    elif aug_type == 'brightness_increase':
        # Increase brightness
        aug_image = cv2.convertScaleAbs(image, alpha=1.2, beta=30)
        aug_geometries = geometries.copy()
    
    elif aug_type == 'brightness_decrease':
        # Decrease brightness
        aug_image = cv2.convertScaleAbs(image, alpha=0.8, beta=-30)
        aug_geometries = geometries.copy()
    
    elif aug_type == 'blur':
        # Apply Gaussian blur
        aug_image = cv2.GaussianBlur(image, (5, 5), 0)
        aug_geometries = geometries.copy()
    
    else:
        aug_image = image
        aug_geometries = geometries.copy()
    
    return aug_image, aug_geometries

def process_sample(image_path, json_path, output_folder, base_name):
    """Process a single image-json pair and create augmented versions."""
    
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read {image_path}")
        return 0
    
    # Read JSON
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Extract geometries
    features = data.get('features', [])
    if not features:
        print(f"No features in {json_path}")
        return 0
    
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Copy original
    orig_img_out = os.path.join(output_folder, f"{base_name}_orig.jpg")
    orig_json_out = os.path.join(output_folder, f"{base_name}_orig.json")
    cv2.imwrite(orig_img_out, image)
    shutil.copy2(json_path, orig_json_out)
    
    count = 1
    
    # Create augmentations
    aug_types = ['flip_horizontal', 'flip_vertical', 'brightness_increase', 'brightness_decrease', 'blur']
    
    for aug_idx, aug_type in enumerate(aug_types[:AUGMENTATIONS_PER_IMAGE]):
        # Extract geometries from features
        geometries = []
        for feature in features:
            geom = shape(feature['geometry'])
            geometries.append(geom)
        
        # Augment
        aug_image, aug_geometries = augment_image_and_boxes(image, geometries, aug_type)
        
        # Save augmented image
        aug_img_path = os.path.join(output_folder, f"{base_name}_aug{aug_idx+1}.jpg")
        cv2.imwrite(aug_img_path, aug_image)
        
        # Update JSON with augmented geometries
        aug_data = data.copy()
        aug_features = []
        for i, feature in enumerate(features):
            aug_feature = feature.copy()
            if i < len(aug_geometries):
                aug_feature['geometry'] = mapping(aug_geometries[i])
            aug_features.append(aug_feature)
        
        aug_data['features'] = aug_features
        
        # Save augmented JSON
        aug_json_path = os.path.join(output_folder, f"{base_name}_aug{aug_idx+1}.json")
        with open(aug_json_path, 'w') as f:
            json.dump(aug_data, f, indent=2)
        
        count += 1
        print(f"  Created: {base_name}_aug{aug_idx+1}")
    
    return count

def main():
    """Main augmentation function."""
    print("="*60)
    print("Data Augmentation for Object Detection")
    print("="*60)
    
    samples_dir = os.path.join(os.path.dirname(__file__), SAMPLES_DIR)
    output_dir = os.path.join(os.path.dirname(__file__), OUTPUT_DIR)
    
    if not os.path.exists(samples_dir):
        print(f"Error: Samples directory not found: {samples_dir}")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    total_original = 0
    total_augmented = 0
    
    # Walk through subdirectories
    for root, dirs, files in os.walk(samples_dir):
        # Skip output directories
        if 'augmented' in root or 'images' in root or 'labels' in root:
            continue
        
        json_files = [f for f in files if f.endswith('.json')]
        
        for json_file in json_files:
            json_path = os.path.join(root, json_file)
            base_name = json_file.replace('.json', '')
            
            # Find corresponding image
            image_path = None
            for ext in ['.jpg', '.jpeg', '.png']:
                img_candidate = os.path.join(root, base_name + ext)
                if os.path.exists(img_candidate):
                    image_path = img_candidate
                    break
            
            if not image_path:
                print(f"Warning: No image found for {json_file}")
                continue
            
            # Get class folder name
            class_folder = os.path.basename(root)
            if class_folder == 'samples':
                class_folder = 'unknown'
            
            # Create class subfolder in output
            output_class_folder = os.path.join(output_dir, class_folder)
            
            print(f"\nProcessing: {class_folder}/{base_name}")
            count = process_sample(image_path, json_path, output_class_folder, base_name)
            
            total_original += 1
            total_augmented += count
    
    print("\n" + "="*60)
    print("Augmentation Complete!")
    print("="*60)
    print(f"Original images: {total_original}")
    print(f"Total images (orig + augmented): {total_augmented}")
    print(f"Augmentation factor: {total_augmented / total_original if total_original > 0 else 0:.1f}x")
    print(f"\nAugmented data saved to: {output_dir}")
    print("\nNext steps:")
    print("1. Run: python convert_json_to_yolo.py (on augmented data)")
    print("2. Run: python train_yolo.py")
    print("3. Run: python detect_and_export_csv.py")

if __name__ == "__main__":
    main()
