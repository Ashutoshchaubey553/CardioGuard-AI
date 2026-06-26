import os
import zipfile

def zip_project():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    zip_name = os.path.join(root_dir, "CardioGuard_AI_Project.zip")
    
    # Exclude directories that are auto-generated, heavy, or contain IDE configs
    exclude_dirs = {
        "node_modules",
        "__pycache__",
        ".git",
        ".github",
        ".agents",
        ".gemini",
        ".idea",
        ".vscode",
        "dist"
    }
    
    # Exclude the output zip itself to avoid recursive packing
    exclude_files = {
        "CardioGuard_AI_Project.zip"
    }
    
    print(f"Creating project zip archive: {zip_name}...")
    
    file_count = 0
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(root_dir):
            # Modify dirs in-place to prevent os.walk from descending into excluded folders
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            
            for file in files:
                if file in exclude_files:
                    continue
                
                # Check for hidden files or lock files that shouldn't be packaged
                if file.startswith('.') and file != '.gitignore':
                    continue
                
                full_path = os.path.join(root, file)
                # Compute relative path for ZIP storage
                rel_path = os.path.relpath(full_path, root_dir)
                
                # Double-check against excluded path elements
                parts = rel_path.split(os.sep)
                if any(part in exclude_dirs for part in parts):
                    continue
                
                zipf.write(full_path, rel_path)
                file_count += 1
                
    print("\n" + "="*50)
    print(f" SUCCESS: Zip Archive Created!")
    print(f" Location: {zip_name}")
    print(f" Files archived: {file_count}")
    print(f" Size: {os.path.getsize(zip_name) / 1024:.2f} KB")
    print("="*50 + "\n")

if __name__ == "__main__":
    zip_project()
