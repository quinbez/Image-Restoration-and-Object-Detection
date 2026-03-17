import os
import glob
import cv2
import csv
import numpy as np
import shutil
import random
from src.deblur import generate_motion_psf, apply_wiener_filter, apply_rl_filter
from src.utils import calculate_metrics, evaluate_filter
from src.detect import run_object_detection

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

def run_automated_pipeline(processed_dir="data/processed", output_csv="pipeline_results.csv", num_samples=10):
    """
    Runs the pipeline on a small subset of the test dataset and exports to CSV.
    """
    print(f"Gathering {num_samples} samples from the test set for evaluation...")
    sharp_imgs = sorted(glob.glob(os.path.join(processed_dir, "test", "sharp", "*.*")))
    blur_imgs = sorted(glob.glob(os.path.join(processed_dir, "test", "blur", "*.*")))
    
    pairs = list(zip(sharp_imgs[:num_samples], blur_imgs[:num_samples]))
    
    headers = [
        "Filename", 
        "Blur_YOLO_Objs", "Blur_YOLO_Conf", 
        "Wiener_Time(s)", "Wiener_PSNR", "Wiener_SSIM", "Wiener_YOLO_Objs",
        "RL_Time(s)", "RL_PSNR", "RL_SSIM", "RL_YOLO_Objs"
    ]
    
    with open(output_csv, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        
        psf = generate_motion_psf(size=30, angle=45)
        
        for sharp_path, blur_path in pairs:
            filename = os.path.basename(sharp_path)
            print(f"Processing: {filename}")
            
            sharp_img = cv2.cvtColor(cv2.imread(sharp_path), cv2.COLOR_BGR2RGB)
            blur_img = cv2.cvtColor(cv2.imread(blur_path), cv2.COLOR_BGR2RGB)
            
            _, blur_stats = run_object_detection(blur_img)
            
            wiener_img, w_time = evaluate_filter(apply_wiener_filter, blur_img, psf, balance=0.01)
            w_metrics = calculate_metrics(sharp_img, wiener_img)
            wiener_uint8 = (np.clip(wiener_img, 0, 1) * 255).astype(np.uint8)
            _, w_stats = run_object_detection(wiener_uint8)
            
            rl_img, rl_time = evaluate_filter(apply_rl_filter, blur_img, psf, iterations=15)
            rl_metrics = calculate_metrics(sharp_img, rl_img)
            rl_uint8 = (np.clip(rl_img, 0, 1) * 255).astype(np.uint8)
            _, rl_stats = run_object_detection(rl_uint8)
            
            row = [
                filename,
                blur_stats['count'], round(blur_stats['avg_confidence'], 3),
                round(w_time, 2), round(w_metrics['psnr'], 2), round(w_metrics['ssim'], 4), w_stats['count'],
                round(rl_time, 2), round(rl_metrics['psnr'], 2), round(rl_metrics['ssim'], 4), rl_stats['count']
            ]
            writer.writerow(row)
            
    print(f"\nPipeline complete! Results saved to {output_csv}")