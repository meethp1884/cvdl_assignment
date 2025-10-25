"""
FAISS Image Similarity Search
==============================
This script queries test images against the FAISS index built from training images
and finds the most similar images.

Outputs results to CSV with similarity scores.
"""

import os
import numpy as np
import faiss
import pickle
import pandas as pd
from tqdm import tqdm
from extract_features import FeatureExtractor

# Configuration
TEST_DIR = '../data/test'
INDEX_DIR = '../faiss_index'
OUTPUT_CSV = '../similarity_results.csv'
TOP_K = 5  # Number of similar images to retrieve per query

def load_index_and_metadata(index_dir):
    """Load FAISS index and associated metadata."""
    
    # Load FAISS index
    index_path = os.path.join(index_dir, 'train.index')
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Index not found: {index_path}")
    index = faiss.read_index(index_path)
    print(f"✓ Loaded FAISS index: {index.ntotal} vectors")
    
    # Load filenames
    metadata_path = os.path.join(index_dir, 'train_filenames.pkl')
    with open(metadata_path, 'rb') as f:
        filenames = pickle.load(f)
    print(f"✓ Loaded {len(filenames)} training image names")
    
    # Load config
    config_path = os.path.join(index_dir, 'config.pkl')
    with open(config_path, 'rb') as f:
        config = pickle.load(f)
    print(f"✓ Loaded config: model={config['model']}, index_type={config['index_type']}")
    
    return index, filenames, config

def search_similar(query_features, index, train_filenames, top_k=5):
    """
    Search for similar images in the index.
    
    Args:
        query_features: Feature vector of query image (1, D)
        index: FAISS index
        train_filenames: List of training image filenames
        top_k: Number of nearest neighbors to return
    
    Returns:
        List of tuples: (filename, distance/similarity)
    """
    # Ensure query is 2D
    if query_features.ndim == 1:
        query_features = query_features.reshape(1, -1)
    
    # Search
    distances, indices = index.search(query_features.astype('float32'), top_k)
    
    # Convert to results
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < len(train_filenames):
            filename = train_filenames[idx]
            # Convert distance to similarity score (0-1 scale)
            # For L2: smaller distance = more similar
            # We convert to similarity: similarity = 1 / (1 + distance)
            similarity = 1.0 / (1.0 + dist)
            results.append((filename, similarity, dist))
    
    return results

def process_test_images(test_dir, index, train_filenames, extractor, top_k=5):
    """Process all test images and find similar training images."""
    
    # Get all test image files
    test_files = []
    supported_formats = ['.jpg', '.jpeg', '.png']
    
    for filename in os.listdir(test_dir):
        if any(filename.lower().endswith(fmt) for fmt in supported_formats):
            test_files.append(filename)
    
    if not test_files:
        print(f"No test images found in {test_dir}")
        return None
    
    print(f"Found {len(test_files)} test images")
    
    # Process each test image
    results_data = []
    
    print("\nSearching for similar images...")
    for test_filename in tqdm(test_files, desc="Querying"):
        test_path = os.path.join(test_dir, test_filename)
        
        # Extract features
        query_features = extractor.extract(test_path)
        if query_features is None:
            continue
        
        # Search for similar images
        similar_images = search_similar(query_features, index, train_filenames, top_k)
        
        # Store results
        for rank, (train_filename, similarity, distance) in enumerate(similar_images, 1):
            results_data.append({
                'test_image': test_filename,
                'rank': rank,
                'similar_train_image': train_filename,
                'similarity_score': similarity,
                'distance': distance
            })
    
    return results_data

def export_to_csv(results_data, output_path):
    """Export results to CSV file."""
    df = pd.DataFrame(results_data)
    df.to_csv(output_path, index=False)
    print(f"\n✓ Results saved to: {output_path}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("Summary Statistics")
    print("="*60)
    print(f"Total test images: {df['test_image'].nunique()}")
    print(f"Total matches: {len(df)}")
    print(f"Average similarity score: {df['similarity_score'].mean():.4f}")
    print(f"Median similarity score: {df['similarity_score'].median():.4f}")
    print(f"Min similarity: {df['similarity_score'].min():.4f}")
    print(f"Max similarity: {df['similarity_score'].max():.4f}")
    
    # Show sample results
    print("\n" + "="*60)
    print("Sample Results (First 10 rows)")
    print("="*60)
    print(df.head(10).to_string())

def main():
    """Main function for similarity search."""
    print("="*60)
    print("FAISS Image Similarity Search")
    print("="*60)
    
    # Get absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    test_dir = os.path.join(script_dir, TEST_DIR)
    index_dir = os.path.join(script_dir, INDEX_DIR)
    output_csv = os.path.join(script_dir, OUTPUT_CSV)
    
    # Check directories
    if not os.path.exists(test_dir):
        print(f"Error: Test directory not found: {test_dir}")
        return
    
    if not os.path.exists(index_dir):
        print(f"Error: Index directory not found: {index_dir}")
        print("Please run extract_features.py first to build the index!")
        return
    
    # Load index and metadata
    print("\nLoading FAISS index and metadata...")
    index, train_filenames, config = load_index_and_metadata(index_dir)
    
    # Initialize feature extractor with same model as training
    print(f"\nInitializing feature extractor ({config['model']})...")
    use_gpu = False  # Set to True if you have GPU
    extractor = FeatureExtractor(model_name=config['model'], use_gpu=use_gpu)
    
    # Process test images
    print(f"\nProcessing test images from: {test_dir}")
    results_data = process_test_images(test_dir, index, train_filenames, extractor, top_k=TOP_K)
    
    if not results_data:
        print("No results generated!")
        return
    
    # Export results
    export_to_csv(results_data, output_csv)
    
    print("\n" + "="*60)
    print("Search Complete!")
    print("="*60)
    print(f"Results saved to: {output_csv}")
    print("\nYou can now:")
    print("1. Open similarity_results.csv to view results")
    print("2. Run visualize_similar.py to see visual comparisons")

if __name__ == "__main__":
    main()
