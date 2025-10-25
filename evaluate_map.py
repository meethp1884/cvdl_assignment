from ultralytics import YOLO
import yaml
import os

# Paths
MODEL_PATH = '../runs/detect/yolo_train/weights/best.pt'
DATA_YAML = '../data/data.yaml'  # Should point to train/test if labels exist

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found: {MODEL_PATH}. Train the model first.")
        return

    if not os.path.exists(DATA_YAML):
        print(f"Data YAML not found: {DATA_YAML}. Ensure labels are generated for evaluation.")
        return

    model = YOLO(MODEL_PATH)

    print("Running validation for mAP calculation...")
    # Run validation
    metrics = model.val(data=DATA_YAML)

    print("Validation complete.")
    print(f"mAP@0.5: {metrics.box.map50}")
    print(f"mAP@0.5:0.95: {metrics.box.map}")
    print(f"Precision: {metrics.box.p}")
    print(f"Recall: {metrics.box.r}")

if __name__ == "__main__":
    main()
