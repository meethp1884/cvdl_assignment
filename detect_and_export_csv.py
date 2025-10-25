import os
import csv
from ultralytics import YOLO
import cv2

# Configuration
MODEL_PATH = '../runs/detect/yolo_train/weights/best.pt'  # Path to trained model
TRAIN_DIR = '../data/train'  # Relative to scripts
TEST_DIR = '../data/test'
OUTPUT_CSV = '../predictions.csv'
CLASSES_FILE = '../data/classes.txt'

def load_classes():
    """Load class names from classes.txt file."""
    if not os.path.exists(CLASSES_FILE):
        print(f"Error: {CLASSES_FILE} not found.")
        return {}
    
    with open(CLASSES_FILE, 'r') as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]
    
    # Create id to name mapping
    return {i: name for i, name in enumerate(classes)}

# Load class names
class_id_to_name = load_classes()

def run_inference(model, image_path, conf_threshold=0.15):
    """Run inference on a single image and return results."""
    # Lower confidence threshold to detect more objects
    # Default YOLOv8 conf=0.25, we use 0.15 for better recall
    results = model(image_path, conf=conf_threshold, iou=0.45, max_det=300)
    return results[0]  # Assuming single image

def convert_to_pixel(bbox, img_width, img_height):
    """Convert normalized YOLO bbox to pixel coordinates."""
    x_center, y_center, width, height = bbox
    x_min = int((x_center - width / 2) * img_width)
    y_min = int((y_center - height / 2) * img_height)
    x_max = int((x_center + width / 2) * img_width)
    y_max = int((y_center + height / 2) * img_height)
    return x_min, y_min, x_max, y_max

def process_directory(model, dir_path, writer, dir_name=''):
    """Process all images in a directory and write detections to CSV."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dir_full_path = os.path.join(script_dir, dir_path)
    
    if not os.path.exists(dir_full_path):
        print(f"Directory not found: {dir_full_path}")
        return 0

    # Skip .tif files as they're often grayscale duplicates of .jpg files
    image_files = [f for f in os.listdir(dir_full_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    total = len(image_files)
    
    if total == 0:
        print(f"No images found in {dir_full_path}")
        return 0
    
    print(f"\nProcessing {total} images from {dir_name}...")
    processed = 0
    
    for idx, filename in enumerate(image_files, 1):
        image_path = os.path.join(dir_full_path, filename)
        print(f"[{idx}/{total}] Processing {filename}...", end=' ')

        # Get image dimensions
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Could not read image")
            continue
        
        # Convert grayscale to RGB if needed
        if len(img.shape) == 2:  # Grayscale
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 1:  # Single channel
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        img_height, img_width = img.shape[:2]

        # Run inference
        try:
            result = run_inference(model, image_path)
            boxes = result.boxes
            detection_count = len(boxes)
            
            # Extract detections
            for box in boxes:
                cls_id = int(box.cls.item())
                conf = box.conf.item()
                bbox = box.xywhn[0].tolist()  # Normalized xywh

                # Convert to pixel
                x_min, y_min, x_max, y_max = convert_to_pixel(bbox, img_width, img_height)

                # Get class name
                class_name = class_id_to_name.get(cls_id, 'unknown')

                # Write to CSV
                writer.writerow([
                    x_min, y_min, x_max, y_max,
                    class_name, filename, conf
                ])
            
            print(f"✓ Found {detection_count} objects")
            processed += 1
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
    
    return processed

def main():
    """Main function to run inference and export CSV."""
    print("="*60)
    print("YOLOv8 Object Detection Inference")
    print("="*60)
    
    # Check if model exists
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_full_path = os.path.join(script_dir, MODEL_PATH)
    
    if not os.path.exists(model_full_path):
        print(f"\n❌ Error: Model not found at {model_full_path}")
        print("Please train the model first by running train_yolo.py")
        return

    print(f"\nLoading model from: {model_full_path}")
    model = YOLO(model_full_path)
    print("✓ Model loaded successfully")
    
    print(f"\nClasses available: {list(class_id_to_name.values())}")

    # Open CSV for writing
    csv_full_path = os.path.join(script_dir, OUTPUT_CSV)
    with open(csv_full_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x_min', 'y_min', 'x_max', 'y_max', 'searched_object_name', 'target_imagery_file_name', 'confidence_score'])

        # Process train directory
        train_processed = process_directory(model, TRAIN_DIR, writer, 'train')

        # Process test directory
        test_processed = process_directory(model, TEST_DIR, writer, 'test')

    print("\n" + "="*60)
    print("Inference Complete!")
    print("="*60)
    print(f"Train images processed: {train_processed}")
    print(f"Test images processed: {test_processed}")
    print(f"Total images processed: {train_processed + test_processed}")
    print(f"\nResults saved to: {csv_full_path}")
    print("\nYou can now open predictions.csv to view all detections.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
