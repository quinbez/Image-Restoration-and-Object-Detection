import os
import cv2
import numpy as np
import argparse
import glob
from src.deblur import generate_motion_psf, apply_wiener_filter, apply_rl_filter
from src.utils import calculate_metrics, evaluate_filter, plot_results
from src.detect import run_object_detection
from src.preprocess import create_dataset_split, run_automated_pipeline

def run_visualizer():    
    base_dir = "data/gopro_deblur/"
    blur_path = os.path.join(base_dir, "blur/images", "000001.png")
    sharp_path = os.path.join(base_dir, "sharp/images", "000001.png")
    
    if not os.path.exists(blur_path) or not os.path.exists(sharp_path):
        print(f"Error: Could not find images at {blur_path} or {sharp_path}")
        print("Please update the 'base_dir' variable to point to a valid scene folder.")
        return

    # Load images 
    print("Loading images...")
    blurred_img = cv2.cvtColor(cv2.imread(blur_path), cv2.COLOR_BGR2RGB)
    sharp_img = cv2.cvtColor(cv2.imread(sharp_path), cv2.COLOR_BGR2RGB)
    
    # Generate Motion Blur PSF
    psf_size = 30  
    psf_angle = 45 
    psf = generate_motion_psf(psf_size, psf_angle)
    
    print("Applying Filters...")
    # Apply Wiener Filter
    wiener_restored, wiener_time = evaluate_filter(apply_wiener_filter, blurred_img, psf, balance=0.01)
    wiener_metrics = calculate_metrics(sharp_img, wiener_restored)
    
    # Apply Richardson-Lucy Filter
    rl_restored, rl_time = evaluate_filter(apply_rl_filter, blurred_img, psf, iterations=15)
    rl_metrics = calculate_metrics(sharp_img, rl_restored)
    
    print("\n--- Performance Analysis ---")
    print(f"Wiener Filter: Runtime = {wiener_time:.2f}s | PSNR = {wiener_metrics['psnr']:.2f} | SSIM = {wiener_metrics['ssim']:.4f}")
    print(f"RL Filter:     Runtime = {rl_time:.2f}s | PSNR = {rl_metrics['psnr']:.2f} | SSIM = {rl_metrics['ssim']:.4f}")
    
    print("\nRunning YOLOv8 Object Detection...")

    images_to_test = {
        "Ground Truth": sharp_img,
        "Blurred": blurred_img,
        "Wiener Restored": (np.clip(wiener_restored, 0, 1) * 255).astype(np.uint8),
        "RL Restored": (np.clip(rl_restored, 0, 1) * 255).astype(np.uint8)
    }

    annotated_images = []
    detection_titles = []

    print("\n--- Detection Analysis ---")
    for name, img in images_to_test.items():
        annotated_img, stats = run_object_detection(img)
        annotated_images.append(annotated_img)
        
        count = stats['count']
        conf = stats['avg_confidence']
        print(f"{name}: Found {count} objects (Avg Conf: {conf:.2f})")
        
        # Create a title with the metrics for the plot
        detection_titles.append(f"{name}\nObjs: {count} | Conf: {conf:.2f}")
    
    # Visualize Results
    restoration_images = [sharp_img, blurred_img, wiener_restored, rl_restored]
    restoration_titles = [
        "Ground Truth (Sharp)",
        "Original Blurred",
        f"Wiener (PSNR: {wiener_metrics['psnr']:.1f}, {wiener_time:.1f}s)",
        f"Richardson-Lucy (PSNR: {rl_metrics['psnr']:.1f}, {rl_time:.1f}s)"
    ]
    
    print("\nLaunching visualization windows (Close the first one to see the second)...")
    
    # First, plot the restoration results
    plot_results(restoration_images, restoration_titles, figsize=(20, 5))
    
    # Second, plot the YOLOv8 detection results
    plot_results(annotated_images, detection_titles, figsize=(20, 5))

def run_batch_pipeline():
    """Runs automated dataset splitting and batch evaluation."""
    print("Starting Automated Batch Pipeline...")
    processed_path = create_dataset_split(raw_data_dir="data/gopro_deblur", processed_dir="data/processed")
    run_automated_pipeline(processed_dir=processed_path, num_samples=10)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Image Restoration and Object Detection Pipeline")
    parser.add_argument(
        '--mode', 
        type=str, 
        choices=['visualize', 'batch'], 
        required=True,
        help="'visualize' runs a single image popup. 'batch' runs the automated CSV pipeline."
    )
    
    args = parser.parse_args()
    
    if args.mode == 'batch':
        run_batch_pipeline()
    elif args.mode == 'visualize':
        run_visualizer()