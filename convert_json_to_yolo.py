import os
import json
import cv2
import shutil
from shapely.geometry import shape, MultiPolygon
import numpy as np

# Define the base data directory (relative to script location)
DATA_DIR = '../data/samples'
IMAGES_DIR = '../data/samples/images'  # Directory to copy/organize images
LABELS_DIR = '../data/samples/labels'  # Directory to save YOLO .txt files

# Create output directories if they don't exist
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)

# Class mapping: Update this based on your actual class names from JSON
class_names = {}  # e.g., {'building': 0, 'vehicle': 1}
next_class_id = 0

def get_image_size(image_path):
    """Get image width and height using OpenCV."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    h, w = img.shape[:2]
    return w, h

def polygon_to_bbox(polygon, img_width, img_height):
    """Convert Shapely Polygon or MultiPolygon to YOLO format bounding box."""
    if isinstance(polygon, MultiPolygon):
        # For MultiPolygon, use the bounding box of the entire multi-polygon
        minx, miny, maxx, maxy = polygon.bounds
    else:
        minx, miny, maxx, maxy = polygon.bounds

    # Convert to center, width, height (normalized)
    x_center = (minx + maxx) / 2 / img_width
    y_center = (miny + maxy) / 2 / img_height
    width = (maxx - minx) / img_width
    height = (maxy - miny) / img_height

    return x_center, y_center, width, height

def process_json(json_path, image_path):
    """Process a single JSON file and corresponding image."""
    global next_class_id

    with open(json_path, 'r') as f:
        data = json.load(f)

    # Get image dimensions
    img_width, img_height = get_image_size(image_path)

    # Prepare YOLO annotation lines
    annotations = []

    # Assume data is a FeatureCollection
    features = data.get('features', [])
    for feature in features:
        properties = feature.get('properties', {})
        class_name = properties.get('Class Name', 'unknown')
        if class_name == 'unknown':
            print(f"Warning: No 'Class Name' found in {json_path}. Skipping feature.")
            continue

        # Assign class ID
        if class_name not in class_names:
            class_names[class_name] = next_class_id
            next_class_id += 1

        class_id = class_names[class_name]

        # Get geometry
        geom = feature.get('geometry', {})
        geom_type = geom.get('type', '')

        if geom_type == 'MultiPolygon':
            polygon = shape(geom)
            x_center, y_center, width, height = polygon_to_bbox(polygon, img_width, img_height)
            annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        elif geom_type == 'Polygon':
            polygon = shape(geom)
            x_center, y_center, width, height = polygon_to_bbox(polygon, img_width, img_height)
            annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        else:
            print(f"Unsupported geometry type: {geom_type} in {json_path}")

    # Write to .txt file
    txt_filename = os.path.basename(image_path).rsplit('.', 1)[0] + '.txt'
    txt_path = os.path.join(LABELS_DIR, txt_filename)
    with open(txt_path, 'w') as f:
        f.write('\n'.join(annotations))
    print(f"Processed {json_path} -> {txt_path}")
    
    # Copy image to images directory if not already there
    dest_image = os.path.join(IMAGES_DIR, os.path.basename(image_path))
    if not os.path.exists(dest_image):
        shutil.copy2(image_path, dest_image)
        print(f"Copied image: {image_path} -> {dest_image}")

def main():
    """Main function to process all JSON files in the samples directory and subdirectories."""
    samples_dir = os.path.join(os.path.dirname(__file__), DATA_DIR)
    if not os.path.exists(samples_dir):
        print(f"Error: Samples directory not found: {samples_dir}")
        return

    processed_count = 0
    image_extensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff']
    
    # Walk through all subdirectories
    for root, dirs, files in os.walk(samples_dir):
        # Skip the images and labels directories we create
        if 'images' in root or 'labels' in root:
            continue
            
        for filename in files:
            if filename.endswith('.json'):
                json_path = os.path.join(root, filename)
                base_name = filename.replace('.json', '')
                
                # Try to find corresponding image with any supported extension
                image_path = None
                for ext in image_extensions:
                    potential_image = os.path.join(root, base_name + ext)
                    if os.path.exists(potential_image):
                        image_path = potential_image
                        break
                
                if image_path:
                    try:
                        process_json(json_path, image_path)
                        processed_count += 1
                    except Exception as e:
                        print(f"Error processing {json_path}: {str(e)}")
                else:
                    print(f"Warning: No image found for {json_path}")

    # Print class mapping
    print("\nClass Mapping:")
    for name, id in class_names.items():
        print(f"{id}: {name}")
    
    # Save class mapping to a file for training
    class_file = os.path.join(os.path.dirname(__file__), '../data/classes.txt')
    with open(class_file, 'w') as f:
        for name, id in sorted(class_names.items(), key=lambda x: x[1]):
            f.write(f"{name}\n")
    print(f"\nClass names saved to: {class_file}")

    print(f"\nConversion complete!")
    print(f"Processed {processed_count} images")
    print(f"Images copied to: {IMAGES_DIR}")
    print(f"Labels saved to: {LABELS_DIR}")

if __name__ == "__main__":
    main()
