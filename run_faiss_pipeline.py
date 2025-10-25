"""
Complete FAISS Image Similarity Pipeline
=========================================
Run this script to execute the complete workflow:
1. Extract features and build FAISS index
2. Search for similar images
3. Visualize results (optional)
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
    """Run the complete FAISS pipeline."""
    print("="*60)
    print("FAISS Image Similarity - Complete Pipeline")
    print("="*60)
    print("\nThis will:")
    print("1. Extract features from train images (300 images)")
    print("2. Build FAISS index for fast search")
    print("3. Query test images and find similar matches")
    print("4. Export results to similarity_results.csv")
    print("5. Optionally create visualizations")
    print("\n" + "="*60)
    
    # Get user confirmation
    response = input("\nDo you want to continue? (y/n): ")
    if response.lower() != 'y':
        print("Aborted by user.")
        return
    
    # Step 1: Extract features and build index
    print("\n🔬 STEP 1: Feature Extraction & Index Building")
    print("This will process 300 training images...")
    print("Estimated time: 5-10 minutes on CPU, 1-2 minutes on GPU")
    
    if not run_script('extract_features.py', 'Step 1: Feature Extraction'):
        print("\n❌ Pipeline failed at Step 1")
        return
    
    # Step 2: Search similar images
    print("\n🔍 STEP 2: Similarity Search")
    print("This will query 80 test images against the index...")
    print("Estimated time: 2-3 minutes")
    
    if not run_script('search_similar_images.py', 'Step 2: Similarity Search'):
        print("\n❌ Pipeline failed at Step 2")
        return
    
    # Step 3: Visualize (optional)
    print("\n🎨 STEP 3: Visualization (Optional)")
    response = input("Do you want to create visualizations? (y/n): ")
    
    if response.lower() == 'y':
        print("Creating visual comparisons...")
        run_script('visualize_similar.py', 'Step 3: Visualization')
    else:
        print("Skipping visualization.")
    
    # Summary
    print("\n" + "="*60)
    print("🎉 Pipeline Complete!")
    print("="*60)
    print("\n✅ Results saved to: similarity_results.csv")
    print("✅ FAISS index saved to: faiss_index/")
    if response.lower() == 'y':
        print("✅ Visualizations saved to: visualizations/")
    
    print("\n📊 Next steps:")
    print("1. Open similarity_results.csv to view matches")
    print("2. Check visualizations/ folder for visual comparisons")
    print("3. Use the CSV for further analysis")
    
    print("\n" + "="*60)
    print("Thank you for using FAISS Image Similarity!")
    print("="*60)

if __name__ == "__main__":
    # Ensure we're in the scripts directory
    if not os.path.exists('extract_features.py'):
        print("❌ Error: Please run this script from the scripts/ directory")
        print("Example: cd scripts && python run_faiss_pipeline.py")
        sys.exit(1)
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Process interrupted by user.")
        sys.exit(0)
