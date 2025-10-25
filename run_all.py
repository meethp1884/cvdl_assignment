"""
Complete YOLOv8 Object Detection Workflow
==========================================
This script runs the entire pipeline:
1. Fix file extensions (if needed)
2. Convert JSON to YOLO format
3. Train the model
4. Run inference and export predictions

Run this from the scripts/ directory: python run_all.py
"""

import os
import sys
import subprocess

def run_script(script_name, description):
    """Run a Python script and handle errors."""
    print("\n" + "="*60)
    print(f"{description}")
    print("="*60)
    
    try:
        result = subprocess.run([sys.executable, script_name], check=True)
        print(f"\n✓ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error in {description}")
        print(f"Error code: {e.returncode}")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        return False

def main():
    """Run the complete workflow."""
    print("="*60)
    print("YOLOv8 Object Detection - Complete Workflow")
    print("="*60)
    print("\nThis script will:")
    print("1. Fix file extensions")
    print("2. Convert JSON annotations to YOLO format")
    print("3. Train the YOLOv8 model")
    print("4. Run inference and export predictions to CSV")
    print("\n" + "="*60)
    
    # Get user confirmation
    response = input("\nDo you want to continue? (y/n): ")
    if response.lower() != 'y':
        print("Aborted by user.")
        return
    
    # Step 1: Fix extensions
    if os.path.exists('fix_extensions.py'):
        if not run_script('fix_extensions.py', 'Step 1: Fixing File Extensions'):
            print("\n⚠️ Warning: Extension fix failed, but continuing...")
    
    # Step 2: Convert JSON to YOLO
    if not run_script('convert_json_to_yolo.py', 'Step 2: Converting JSON to YOLO Format'):
        print("\n❌ Conversion failed. Cannot proceed with training.")
        return
    
    # Step 3: Train model
    print("\n" + "="*60)
    print("Step 3: Training YOLOv8 Model")
    print("="*60)
    print("\n⚠️ Training may take a long time depending on your hardware.")
    response = input("Do you want to train now? (y/n): ")
    if response.lower() == 'y':
        if not run_script('train_yolo.py', 'Step 3: Training Model'):
            print("\n❌ Training failed. Cannot proceed with inference.")
            return
    else:
        print("\n⚠️ Skipping training. You'll need to train before inference.")
        return
    
    # Step 4: Run inference
    print("\n" + "="*60)
    print("Step 4: Running Inference")
    print("="*60)
    response = input("\nDo you want to run inference now? (y/n): ")
    if response.lower() == 'y':
        run_script('detect_and_export_csv.py', 'Step 4: Running Inference')
    else:
        print("\n⚠️ Skipping inference. You can run it later with: python detect_and_export_csv.py")
    
    print("\n" + "="*60)
    print("Workflow Complete!")
    print("="*60)

if __name__ == "__main__":
    # Ensure we're in the scripts directory
    if not os.path.exists('convert_json_to_yolo.py'):
        print("❌ Error: Please run this script from the scripts/ directory")
        print("Example: cd scripts && python run_all.py")
        sys.exit(1)
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Process interrupted by user.")
        sys.exit(0)
