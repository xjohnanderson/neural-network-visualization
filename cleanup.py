import os
import glob

def remove_graphs():
    files = glob.glob("step_*.png")
    for f in files:
        os.remove(f)
    print(f"Cleaned up {len(files)} graph files.")

if __name__ == "__main__":
    remove_graphs()