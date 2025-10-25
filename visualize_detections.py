from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import os

# Paths
MODEL_PATH = '../runs/detect/yolo_train/weights/best.pt'
SAMPLES_DIR = '../../data/samples'  # Adjust if needed
NUM_SAMPLES = 5  # Number of samples to visualize

# Load class names (update if needed)
class_names = {0: 'object'}  # Update based on your classes

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found: {MODEL_PATH}. Train the model first.")
        return

    model = YOLO(MODEL_PATH)

    # Get sample images
    images = [f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith(('.jpg', '.png'))][:NUM_SAMPLES]

    for img_name in images:
        img_path = os.path.join(SAMPLES_DIR, img_name)
        print(f"Visualizing {img_path}")

        # Load image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # Run inference
        results = model(img_path)
        result = results[0]

        # Plot
        fig, ax = plt.subplots(1)
        ax.imshow(img)

        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf = box.conf.item()
            bbox = box.xyxy[0].tolist()  # xyxy format

            # Draw rectangle
            rect = patches.Rectangle((bbox[0], bbox[1]), bbox[2] - bbox[0], bbox[3] - bbox[1],
                                     linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)

            # Add label
            label = f"{class_names.get(cls_id, 'unknown')} {conf:.2f}"
            ax.text(bbox[0], bbox[1] - 10, label, color='red', fontsize=12, weight='bold')

        plt.title(f"Detections for {img_name}")
        plt.axis('off')
        plt.show()

    print("Visualization complete.")

if __name__ == "__main__":
    main()
