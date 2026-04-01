import os
import json
from collections import defaultdict
import glob
import cv2
import csv
import numpy as np
import shutil
import random
from src.deblur import generate_motion_psf, apply_wiener_filter, apply_rl_filter
from src.utils import calculate_metrics, evaluate_filter
from src.detect import run_object_detection, get_detection_metrics

def create_dataset_split(raw_data_dir, processed_dir, val_ratio=0.15, test_ratio=0.15):
    """
    Creates a well-balanced train/val/test split from the dataset.
    """
    if os.path.exists(processed_dir):
        print(f"Processed directory '{processed_dir}' already exists.")
        return processed_dir

    print("Initializing train/val/test dataset split...")
    
    # Load the COCO Annotations
    ann_file = os.path.join(raw_data_dir, "annotations", "instances_val2017.json")
    with open(ann_file, 'r') as f:
        coco_data = json.load(f)
    
    # Map images to their categories to find the primary category
    image_categories = defaultdict(list)
    for ann in coco_data['annotations']:
        image_categories[ann['image_id']].append(ann['category_id'])
    
    # Group images by their most frequent category
    stratified_groups = defaultdict(list)
    
    # Get all valid blurred images
    blur_dir = os.path.join(raw_data_dir, "val2017_blurred_deterministic")
    valid_filenames = set(os.listdir(blur_dir))
    
    for img_meta in coco_data['images']:
        filename = img_meta['file_name']
        if filename not in valid_filenames:
            continue 
            
        img_id = img_meta['id']
        cats = image_categories.get(img_id, [])
        
        if cats:
            # The primary category is the one that appears the most in the image
            primary_cat = max(set(cats), key=cats.count)
        else:
            primary_cat = 0 
            
        stratified_groups[primary_cat].append(filename)
        
    # Perform the Split per Category
    random.seed(42)
    splits = {"train": [], "val": [], "test": []}

    for cat, filenames in stratified_groups.items():
        random.shuffle(filenames)
        total = len(filenames)
        test_size = int(total * test_ratio)
        val_size = int(total * val_ratio)
        
        splits["test"].extend(filenames[:test_size])
        splits["val"].extend(filenames[test_size:test_size + val_size])
        splits["train"].extend(filenames[test_size + val_size:])
    
    # Copy the files to their new path
    print("Copying files into train/val/test folders...")
    for split_name, filenames in splits.items():
        sharp_dest = os.path.join(processed_dir, split_name, "sharp")
        blur_dest = os.path.join(processed_dir, split_name, "blur")
        os.makedirs(sharp_dest, exist_ok=True)
        os.makedirs(blur_dest, exist_ok=True)
        
        for filename in filenames:
            sharp_src = os.path.join(raw_data_dir, "val2017", filename)
            blur_src = os.path.join(raw_data_dir, "val2017_blurred_deterministic", filename)
            
            if os.path.exists(sharp_src) and os.path.exists(blur_src):
                shutil.copy(sharp_src, os.path.join(sharp_dest, filename))
                shutil.copy(blur_src, os.path.join(blur_dest, filename))
            else:
                print(f"Warning: Missing file match for {filename}. Skipping.")
        
    print(f"Train: {len(splits['train'])} | Val: {len(splits['val'])} | Test: {len(splits['test'])}")
    print(f"Dataset Split complete!")
    return processed_dir

def run_automated_pipeline(processed_dir="data/processed", output_csv="pipeline_results.csv", num_samples=10):
    """
    Runs the full restoration and detection pipeline on a sampled dataset,
    incorporating PSF Grid Search and Precision/Recall metrics.
    """
    print(f"\nStarting automated batch evaluation on {num_samples} samples from the test set...")
    sharp_imgs = sorted(glob.glob(os.path.join(processed_dir, "test", "sharp", "*.*")))
    blur_imgs = sorted(glob.glob(os.path.join(processed_dir, "test", "blur", "*.*")))
    
    if not sharp_imgs or not blur_imgs:
        print("Error: Could not find test images. Did you run the split first?")
        return
    
    pairs = list(zip(sharp_imgs[:num_samples], blur_imgs[:num_samples]))
    
    headers = [
        "Filename", "Best_PSF_Size", "Best_PSF_Angle",
        "Blur_YOLO_Objs", "Blur_Precision", "Blur_Recall",
        "Wiener_Time(s)", "Wiener_PSNR", "Wiener_SSIM", "Wiener_YOLO_Objs", "Wiener_Precision", "Wiener_Recall"
        "RL_Time(s)", "RL_PSNR", "RL_SSIM", "RL_YOLO_Objs", "RL_Precision", "RL_Recall"
    ]
    
    with open(output_csv, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(headers)
                
        for sharp_path, blur_path in pairs:
            filename = os.path.basename(sharp_path)
            print(f"\nProcessing: {filename}")
            
            sharp_img = cv2.cvtColor(cv2.imread(sharp_path), cv2.COLOR_BGR2RGB)
            blur_img = cv2.cvtColor(cv2.imread(blur_path), cv2.COLOR_BGR2RGB)
            
            # Get Pseudo-Ground Truth from Sharp Image
            _, sharp_stats = run_object_detection(sharp_img)
            truth_boxes = sharp_stats['raw_boxes']
            
            # Baseline: Blurred Image Detection
            _, blur_stats = run_object_detection(blur_img)
            blur_metrics = get_detection_metrics(truth_boxes, blur_stats['raw_boxes'])
            
            # PSF Grid Search 
            best_ssim = -1
            best_psf = None
            best_size = 0
            best_angle = 0
            
            print("  Running PSF Grid Search...")
            for size in [15, 30, 45]:
                for angle in [0, 45, 90, 135]:
                    test_psf = generate_motion_psf(size=size, angle=angle)
                    test_img, _ = evaluate_filter(apply_wiener_filter, blur_img, test_psf, balance=0.01)
                    metrics = calculate_metrics(sharp_img, test_img)
                    
                    if metrics['ssim'] > best_ssim:
                        best_ssim = metrics['ssim']
                        best_psf = test_psf
                        best_size = size
                        best_angle = angle
                        
            print(f"  Best PSF found: Size={best_size}, Angle={best_angle} (SSIM={best_ssim:.4f})")
            
            # Final Evaluation with Best PSF
            wiener_img, w_time = evaluate_filter(apply_wiener_filter, blur_img, best_psf, balance=0.01)
            w_metrics = calculate_metrics(sharp_img, wiener_img)
            wiener_uint8 = (np.clip(wiener_img, 0, 1) * 255).astype(np.uint8)
            _, w_stats = run_object_detection(wiener_uint8)
            w_det_metrics = get_detection_metrics(truth_boxes, w_stats['raw_boxes'])
            
            rl_img, rl_time = evaluate_filter(apply_rl_filter, blur_img, best_psf, iterations=15)
            rl_metrics = calculate_metrics(sharp_img, rl_img)
            rl_uint8 = (np.clip(rl_img, 0, 1) * 255).astype(np.uint8)
            _, rl_stats = run_object_detection(rl_uint8)
            rl_det_metrics = get_detection_metrics(truth_boxes, rl_stats['raw_boxes'])
            
            # pLog to CSV
            row = [
                filename, best_size, best_angle,
                blur_stats['count'], round(blur_metrics['precision'], 3), round(blur_metrics['recall'], 3),
                round(w_time, 2), round(w_metrics['psnr'], 2), round(w_metrics['ssim'], 4), 
                w_stats['count'], round(w_det_metrics['precision'], 3), round(w_det_metrics['recall'], 3),
                round(rl_time, 2), round(rl_metrics['psnr'], 2), round(rl_metrics['ssim'], 4), 
                rl_stats['count'], round(rl_det_metrics['precision'], 3), round(rl_det_metrics['recall'], 3)
            ]
            writer.writerow(row)
            
    print(f"\nPipeline complete! Results saved to {output_csv}")
    
if __name__ == "__main__":
    create_dataset_split("data/coco", "data/processed", val_ratio=0.15, test_ratio=0.15)