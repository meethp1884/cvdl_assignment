"""
Complete FAISS-Based Object Detection Pipeline
===============================================
Runs the complete workflow:
1. Build class templates from annotated samples
2. Detect objects in train and test images
3. Export results to CSV
"""

import subprocess
import sys
import os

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
    """Run the complete detection pipeline."""
    print("="*60)
    print("FAISS Object Detection - Complete Pipeline")
    print("="*60)
    print("\nThis pipeline will:")
    print("1. Extract object patches from annotated samples")
    print("2. Build FAISS indices for each class")
    print("3. Detect objects in train images (300 images)")
    print("4. Detect objects in test images (80 images)")
    print("5. Export results to detection_results.csv")
    print("\nOutput format: x_min,y_min,x_max,y_max,searched_object_name,target_imagery_file_name,confidence_score")
    print("\n" + "="*60)
    
    # Get user confirmation
    response = input("\nDo you want to continue? (y/n): ")
    if response.lower() != 'y':
        print("Aborted by user.")
        return
    
    # Step 1: Build class templates
    print("\n🔬 STEP 1: Building Class Templates")
    print("This will extract object patches from annotated samples...")
    print("Estimated time: 2-5 minutes")
    
    if not run_script('build_class_templates.py', 'Step 1: Build Class Templates'):
        print("\n❌ Pipeline failed at Step 1")
        return
    
    # Step 2: Detect objects
    print("\n🔍 STEP 2: Object Detection")
    print("This will detect objects in train and test images...")
    print("Estimated time: 10-30 minutes (depends on image count)")
    print("\nUsing sliding window with multiple scales...")
    
    if not run_script('detect_objects_faiss.py', 'Step 2: Object Detection'):
        print("\n❌ Pipeline failed at Step 2")
        return
    
    # Summary
    print("\n" + "="*60)
    print("🎉 Pipeline Complete!")
    print("="*60)
    print("\n✅ Results saved to: detection_results.csv")
    print("✅ Class templates saved to: class_templates/")
    
    print("\n📊 Output Format:")
    print("x_min,y_min,x_max,y_max,searched_object_name,target_imagery_file_name,confidence_score")
    
    print("\n📁 Next steps:")
    print("1. Open detection_results.csv to view all detections")
    print("2. Check class_templates/ for saved templates")
    print("3. Adjust thresholds if needed (see DETECTION_CONFIG.txt)")
    
    print("\n" + "="*60)
    print("Thank you for using FAISS Object Detection!")
    print("="*60)

if __name__ == "__main__":
    # Ensure we're in the scripts directory
    if not os.path.exists('build_class_templates.py'):
        print("❌ Error: Please run this script from the scripts/ directory")
        print("Example: cd scripts && python run_detection_pipeline.py")
        sys.exit(1)
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Process interrupted by user.")
        sys.exit(0)
