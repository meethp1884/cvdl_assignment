"""
Visualize Similar Images
=========================
This script creates visual comparisons between test images and their most similar
training images found by FAISS search.
"""

import os
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Configuration
TEST_DIR = '../data/test'
TRAIN_DIR = '../data/train'
RESULTS_CSV = '../similarity_results.csv'
OUTPUT_DIR = '../visualizations'
NUM_SAMPLES = 10  # Number of test images to visualize
TOP_K = 5  # Show top K similar images

def load_and_display_image(image_path, ax, title):
    """Load and display an image on a matplotlib axis."""
    img = cv2.imread(image_path)
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    else:
        ax.text(0.5, 0.5, 'Image\nNot Found', ha='center', va='center')
        ax.axis('off')

def visualize_results(results_df, test_dir, train_dir, output_dir, num_samples=10, top_k=5):
    """Create visualization grids comparing test images with similar training images."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get unique test images
    test_images = results_df['test_image'].unique()[:num_samples]
    
    print(f"Creating visualizations for {len(test_images)} test images...")
    
    for test_img in test_images:
        # Get top K similar images for this test image
        test_results = results_df[results_df['test_image'] == test_img].head(top_k)
        
        # Create figure
        fig = plt.figure(figsize=(15, 3))
        gs = gridspec.GridSpec(1, top_k + 1, figure=fig)
        
        # Display test image
        ax_test = fig.add_subplot(gs[0, 0])
        test_path = os.path.join(test_dir, test_img)
        load_and_display_image(test_path, ax_test, f'Test: {test_img}')
        
        # Display similar training images
        for idx, (_, row) in enumerate(test_results.iterrows()):
            ax_train = fig.add_subplot(gs[0, idx + 1])
            train_img = row['similar_train_image']
            similarity = row['similarity_score']
            train_path = os.path.join(train_dir, train_img)
            
            title = f"Rank {idx+1}\n{train_img}\nSim: {similarity:.3f}"
            load_and_display_image(train_path, ax_train, title)
        
        plt.tight_layout()
        
        # Save figure
        output_path = os.path.join(output_dir, f'similar_{test_img}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved: {output_path}")
    
    print(f"\n✓ All visualizations saved to: {output_dir}")

def main():
    """Main visualization function."""
    print("="*60)
    print("Image Similarity Visualization")
    print("="*60)
    
    # Get absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    test_dir = os.path.join(script_dir, TEST_DIR)
    train_dir = os.path.join(script_dir, TRAIN_DIR)
    results_csv = os.path.join(script_dir, RESULTS_CSV)
    output_dir = os.path.join(script_dir, OUTPUT_DIR)
    
    # Check if results exist
    if not os.path.exists(results_csv):
        print(f"Error: Results file not found: {results_csv}")
        print("Please run search_similar_images.py first!")
        return
    
    # Load results
    print(f"\nLoading results from: {results_csv}")
    df = pd.read_csv(results_csv)
    print(f"✓ Loaded {len(df)} similarity matches")
    
    # Create visualizations
    print(f"\nCreating visualizations...")
    visualize_results(df, test_dir, train_dir, output_dir, NUM_SAMPLES, TOP_K)
    
    print("\n" + "="*60)
    print("Visualization Complete!")
    print("="*60)
    print(f"Check the '{output_dir}' folder for visual comparisons")

if __name__ == "__main__":
    main()
