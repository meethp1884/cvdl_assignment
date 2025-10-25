from ultralytics import YOLO
import yaml
import os

# Configuration
CLASSES_FILE = '../data/classes.txt'
DATA_YAML_PATH = '../data/data.yaml'
SAMPLES_PATH = '../data/samples'
MODEL_NAME = 'yolov8n.pt'  # Can use yolov8n.pt, yolov8s.pt, yolov8m.pt, etc.
EPOCHS = 50
IMGSZ = 640
BATCH = 16

def load_classes():
    """Load class names from classes.txt file."""
    if not os.path.exists(CLASSES_FILE):
        print(f"Error: {CLASSES_FILE} not found. Run convert_json_to_yolo.py first.")
        exit(1)
    
    with open(CLASSES_FILE, 'r') as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]
    
    return classes

def create_data_yaml(classes):
    """Create data.yaml configuration file for YOLO training."""
    # Get absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    samples_abs = os.path.abspath(os.path.join(script_dir, SAMPLES_PATH))
    
    data_dict = {
        'path': samples_abs,
        'train': 'images',
        'val': 'images',  # Using same for validation (can split if needed)
        'nc': len(classes),
        'names': {i: name for i, name in enumerate(classes)}
    }
    
    yaml_path = os.path.join(script_dir, DATA_YAML_PATH)
    with open(yaml_path, 'w') as f:
        yaml.dump(data_dict, f, default_flow_style=False)
    
    print(f"Data configuration saved to: {yaml_path}")
    print(f"Number of classes: {len(classes)}")
    print(f"Classes: {classes}")
    
    return yaml_path

def main():
    """Main training function."""
    print("="*60)
    print("YOLOv8 Object Detection Training")
    print("="*60)
    
    # Load classes
    print("\nLoading class names...")
    classes = load_classes()
    
    # Create data.yaml
    print("\nCreating data configuration...")
    data_yaml_path = create_data_yaml(classes)
    
    # Check if images and labels directories exist
    script_dir = os.path.dirname(os.path.abspath(__file__))
    images_dir = os.path.join(script_dir, SAMPLES_PATH, 'images')
    labels_dir = os.path.join(script_dir, SAMPLES_PATH, 'labels')
    
    if not os.path.exists(images_dir) or not os.listdir(images_dir):
        print(f"Error: No images found in {images_dir}")
        print("Run convert_json_to_yolo.py first to prepare the dataset.")
        exit(1)
    
    if not os.path.exists(labels_dir) or not os.listdir(labels_dir):
        print(f"Error: No labels found in {labels_dir}")
        print("Run convert_json_to_yolo.py first to prepare the dataset.")
        exit(1)
    
    print(f"\nImages directory: {images_dir}")
    print(f"Labels directory: {labels_dir}")
    print(f"Number of images: {len([f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png'))])}")
    print(f"Number of labels: {len([f for f in os.listdir(labels_dir) if f.endswith('.txt')])}")
    
    # Load pretrained model
    print(f"\nLoading model: {MODEL_NAME}")
    model = YOLO(MODEL_NAME)
    
    # Train the model
    print("\nStarting training...")
    print(f"Epochs: {EPOCHS}")
    print(f"Image size: {IMGSZ}")
    print(f"Batch size: {BATCH}")
    print("\nThis may take a while. Check the progress below:\n")
    
    try:
        results = model.train(
            data=data_yaml_path,
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=BATCH,
            name='yolo_train',
            project='../runs/detect',
            patience=10,  # Early stopping
            save=True,
            plots=True
        )
        
        print("\n" + "="*60)
        print("Training complete!")
        print("="*60)
        print(f"\nModel saved in: ../runs/detect/yolo_train/weights/")
        print(f"Best model: ../runs/detect/yolo_train/weights/best.pt")
        print(f"Last model: ../runs/detect/yolo_train/weights/last.pt")
        print("\nYou can now run detect_and_export_csv.py for inference.")
        
    except Exception as e:
        print(f"\nError during training: {str(e)}")
        print("\nTroubleshooting tips:")
        print("1. Check if images and labels are properly formatted")
        print("2. Reduce batch size if you're running out of memory")
        print("3. Ensure label files contain valid YOLO format annotations")
        exit(1)

if __name__ == "__main__":
    main()
