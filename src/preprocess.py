import os
import glob
import shutil
import random

def create_dataset_split(raw_data_dir, processed_dir, val_ratio=0.15, test_ratio=0.15):
    """
    Creates a well-balanced train/val/test split from the dataset.
    """
    if os.path.exists(processed_dir):
        print(f"Processed directory '{processed_dir}' already exists.")
        return processed_dir

    print("Initializing train/val/test dataset split...")
    
    # Grab all sharp and blur images and pair them up
    sharp_imgs = sorted(glob.glob(os.path.join(raw_data_dir, "sharp/images", "*.*")))
    blur_imgs = sorted(glob.glob(os.path.join(raw_data_dir, "blur/images", "*.*")))
    
    if not sharp_imgs or not blur_imgs:
        raise ValueError(f"No images found in {raw_data_dir}. Please check your path.")
        
    pairs = list(zip(sharp_imgs, blur_imgs))
    
    # Shuffle pairs with a fixed seed for reproducibility
    random.seed(42)
    random.shuffle(pairs)
    
    # Calculate split sizes
    total = len(pairs)
    test_size = int(total * test_ratio)
    val_size = int(total * val_ratio)
    train_size = total - val_size - test_size
    
    splits = {
        "test": pairs[:test_size],
        "val": pairs[test_size:test_size + val_size],
        "train": pairs[test_size + val_size:]
    }
    
    # Copy files to their new train/val/test directories
    for split_name, split_pairs in splits.items():
        sharp_dest_dir = os.path.join(processed_dir, split_name, "sharp")
        blur_dest_dir = os.path.join(processed_dir, split_name, "blur")
        os.makedirs(sharp_dest_dir, exist_ok=True)
        os.makedirs(blur_dest_dir, exist_ok=True)
        
        for sharp_src, blur_src in split_pairs:
            shutil.copy(sharp_src, os.path.join(sharp_dest_dir, os.path.basename(sharp_src)))
            shutil.copy(blur_src, os.path.join(blur_dest_dir, os.path.basename(blur_src)))
            
    print(f"Split complete! Train: {train_size} | Val: {val_size} | Test: {test_size}")
    return processed_dir


if __name__ == "__main__":
    processed_path = create_dataset_split(raw_data_dir="data/gopro_deblur", processed_dir="data/processed")