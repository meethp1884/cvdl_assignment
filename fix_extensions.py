import os

"""
This script fixes filenames that lost their extensions during sanitization.
It adds back the dot before the extension (e.g., file.jpg instead of filejpg).
"""

DATA_DIR = '../data/samples'

def fix_extensions_in_directory(base_dir):
    """Add back dots to file extensions in all subdirectories."""
    fixed_count = 0
    
    for root, dirs, files in os.walk(base_dir):
        for filename in files:
            old_path = os.path.join(root, filename)
            
            # Check if file needs extension fix (no dot in name)
            if '.' not in filename:
                # Determine extension from end of filename
                if filename.endswith('jpg') and not filename.endswith('.jpg'):
                    new_name = filename[:-3] + '.jpg'
                elif filename.endswith('jpeg') and not filename.endswith('.jpeg'):
                    new_name = filename[:-4] + '.jpeg'
                elif filename.endswith('png') and not filename.endswith('.png'):
                    new_name = filename[:-3] + '.png'
                elif filename.endswith('json') and not filename.endswith('.json'):
                    new_name = filename[:-4] + '.json'
                elif filename.endswith('tif') and not filename.endswith('.tif'):
                    new_name = filename[:-3] + '.tif'
                elif filename.endswith('tiff') and not filename.endswith('.tiff'):
                    new_name = filename[:-4] + '.tiff'
                else:
                    continue  # Skip files we can't identify
                
                new_path = os.path.join(root, new_name)
                os.rename(old_path, new_path)
                print(f"Fixed: {old_path} -> {new_path}")
                fixed_count += 1
    
    return fixed_count

def main():
    samples_dir = os.path.join(os.path.dirname(__file__), DATA_DIR)
    if not os.path.exists(samples_dir):
        print(f"Error: Samples directory not found: {samples_dir}")
        return
    
    print("Fixing file extensions...")
    fixed = fix_extensions_in_directory(samples_dir)
    print(f"\nFixed {fixed} files.")

if __name__ == "__main__":
    main()
