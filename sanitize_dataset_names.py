import os
import shutil
import json
import csv
import re
from datetime import datetime

# Configuration
DATA_DIR = '../data/samples'  # Path to the samples directory
BACKUP_DIR = '../data/samples_backup'  # Base backup directory
NAME_MAP_CSV = '../data/name_map.csv'  # Output CSV for name mapping
ANNOTATIONS_DIR = '../data/annotations_raw'  # Alternative directory for GeoJSON (if used)

# Sanitization settings
CONVERT_TO_LOWERCASE = True  # Set to False if you don't want lowercase conversion
ALLOWED_CHARS = re.compile(r'[^A-Za-z0-9_-]')  # Regex to remove disallowed characters

def sanitize_name(name):
    """
    Sanitize a name according to the rules:
    - Replace spaces with underscores.
    - Replace & with _and_.
    - Replace commas with underscores.
    - Remove any characters except [A-Za-z0-9_-].
    - Optionally convert to lowercase.
    - Preserve file extensions (e.g., .jpg, .json).
    """
    # Split name and extension
    if '.' in name:
        base_name, extension = name.rsplit('.', 1)
        extension = '.' + extension  # Keep the dot
    else:
        base_name = name
        extension = ''
    
    # Replace specific characters in base name
    base_name = base_name.replace(' ', '_')
    base_name = base_name.replace('&', '_and_')
    base_name = base_name.replace(',', '_')
    
    # Remove disallowed characters from base name
    base_name = ALLOWED_CHARS.sub('', base_name)
    
    # Convert to lowercase if enabled
    if CONVERT_TO_LOWERCASE:
        base_name = base_name.lower()
        extension = extension.lower()
    
    return base_name + extension

def backup_directory(source, base_backup):
    """
    Create a timestamped backup of the source directory.
    Returns the backup path.
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_path = f"{base_backup}_{timestamp}"
    shutil.copytree(source, backup_path)
    return backup_path

def rename_folders_and_files(base_dir):
    """
    Rename subfolders and files in the base directory.
    Returns a dictionary mapping original to sanitized names.
    """
    name_map = {}
    
    # Get all subfolders
    for root, dirs, files in os.walk(base_dir):
        for dir_name in dirs:
            original_path = os.path.join(root, dir_name)
            sanitized_dir = sanitize_name(dir_name)
            
            # Only rename if different
            if dir_name != sanitized_dir:
                sanitized_path = os.path.join(root, sanitized_dir)
                os.rename(original_path, sanitized_path)
                name_map[dir_name] = sanitized_dir
                print(f"Renamed folder: {original_path} -> {sanitized_path}")
            
            # Rename files inside the folder
            parent_dir = sanitized_path if dir_name != sanitized_dir else original_path
            for file in os.listdir(parent_dir):
                original_file_path = os.path.join(parent_dir, file)
                sanitized_file = sanitize_name(file)
                sanitized_file_path = os.path.join(parent_dir, sanitized_file)
                
                if file != sanitized_file:
                    os.rename(original_file_path, sanitized_file_path)
                    print(f"Renamed file: {original_file_path} -> {sanitized_file_path}")
                    # Update name map for files
                    if dir_name not in name_map:
                        name_map[dir_name] = sanitize_name(dir_name) if dir_name != sanitize_name(dir_name) else dir_name
                    name_map[f"{dir_name}/{file}"] = f"{name_map[dir_name]}/{sanitized_file}"
    
    return name_map

def update_geojson_files(base_dir, name_map):
    """
    Update GeoJSON files in the directory (and annotations_raw if exists).
    Update class names and file names based on sanitized names.
    """
    geojson_dirs = [base_dir]
    if os.path.exists(ANNOTATIONS_DIR):
        geojson_dirs.append(ANNOTATIONS_DIR)
    
    updated_count = 0
    for g_dir in geojson_dirs:
        for root, _, files in os.walk(g_dir):
            for file in files:
                if file.endswith('.json'):
                    file_path = os.path.join(root, file)
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                    
                    updated = False
                    if 'features' in data:
                        for feature in data['features']:
                            if 'properties' in feature:
                                props = feature['properties']
                                if 'Class Name' in props:
                                    original_class = props['Class Name']
                                    sanitized_class = sanitize_name(original_class)
                                    if original_class != sanitized_class:
                                        props['orig_class_name'] = original_class
                                        props['Class Name'] = sanitized_class
                                        updated = True
                                        print(f"Updated GeoJSON class: {original_class} -> {sanitized_class} in {file_path}")
                    
                    if updated:
                        with open(file_path, 'w') as f:
                            json.dump(data, f, indent=4)
                        updated_count += 1
                    
                    # If the file name contains old class names, rename the file
                    sanitized_file = sanitize_name(file)
                    if file != sanitized_file:
                        new_file_path = os.path.join(root, sanitized_file)
                        os.rename(file_path, new_file_path)
                        print(f"Renamed GeoJSON file: {file_path} -> {new_file_path}")

    return updated_count

def generate_name_map_csv(name_map, csv_path):
    """
    Generate the CSV file with name mappings.
    """
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['original_folder', 'sanitized_folder', 'original_file', 'sanitized_file'])
        for key, value in name_map.items():
            if '/' in key:
                original_folder, original_file = key.rsplit('/', 1)
                sanitized_folder = name_map.get(original_folder, original_folder)
                writer.writerow([original_folder, sanitized_folder, original_file, value.split('/', 1)[-1]])
            else:
                writer.writerow([key, value, '', ''])

def main():
    """
    Main function to sanitize the dataset.
    """
    if not os.path.exists(DATA_DIR):
        print(f"Error: {DATA_DIR} does not exist.")
        return
    
    # Create backup
    backup_path = backup_directory(DATA_DIR, BACKUP_DIR)
    print(f"Backup created: {backup_path}")
    
    # Rename folders and files
    name_map = rename_folders_and_files(DATA_DIR)
    folders_renamed = len([k for k in name_map if '/' not in k])
    files_renamed = len([k for k in name_map if '/' in k])
    
    # Update GeoJSON files
    geojson_updated = update_geojson_files(DATA_DIR, name_map)
    
    # Generate CSV
    os.makedirs(os.path.dirname(NAME_MAP_CSV), exist_ok=True)
    generate_name_map_csv(name_map, NAME_MAP_CSV)
    print(f"Name map CSV created: {NAME_MAP_CSV}")
    
    # Print summary
    print("\nSummary:")
    print(f"Folders renamed: {folders_renamed}")
    print(f"Files renamed: {files_renamed}")
    print(f"GeoJSON files updated: {geojson_updated}")
    print(f"Backup location: {backup_path}")
    print(f"Name map location: {NAME_MAP_CSV}")

if __name__ == "__main__":
    # Usage: Run this script from the scripts/ directory or adjust paths accordingly.
    # Example: python sanitize_dataset_names.py
    main()
