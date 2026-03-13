import os
import glob

def remove_graphs():
    # Targets all pngs inside the outputs folder
    files = glob.glob(os.path.join("outputs", "*.png"))
    for f in files:
        os.remove(f)
    print(f"Cleaned up {len(files)} files from {OUTPUT_DIR}/")