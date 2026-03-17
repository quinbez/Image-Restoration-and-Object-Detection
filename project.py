import os
import cv2
from src.deblur import generate_motion_psf, apply_wiener_filter, apply_rl_filter
from src.utils import calculate_metrics, evaluate_filter, plot_results

def main():    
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
    
    # Apply Wiener Filter
    print("Applying Wiener Filter...")
    wiener_restored, wiener_time = evaluate_filter(apply_wiener_filter, blurred_img, psf, balance=0.01)
    wiener_metrics = calculate_metrics(sharp_img, wiener_restored)
    
    # Apply Richardson-Lucy Filter
    print("Applying Richardson-Lucy Filter...")
    rl_restored, rl_time = evaluate_filter(apply_rl_filter, blurred_img, psf, iterations=15)
    rl_metrics = calculate_metrics(sharp_img, rl_restored)
    
    print("\n--- Performance Analysis ---")
    print(f"Wiener Filter: Runtime = {wiener_time:.2f}s | PSNR = {wiener_metrics['psnr']:.2f} | SSIM = {wiener_metrics['ssim']:.4f}")
    print(f"RL Filter:     Runtime = {rl_time:.2f}s | PSNR = {rl_metrics['psnr']:.2f} | SSIM = {rl_metrics['ssim']:.4f}")
    
    # Visualize Results
    images = [sharp_img, blurred_img, wiener_restored, rl_restored]
    titles = [
        "Ground Truth (Sharp)",
        "Original Blurred",
        f"Wiener (PSNR: {wiener_metrics['psnr']:.1f}, {wiener_time:.1f}s)",
        f"Richardson-Lucy (PSNR: {rl_metrics['psnr']:.1f}, {rl_time:.1f}s)"
    ]
    
    print("Launching visualization window...")
    plot_results(images, titles, figsize=(20, 5))

if __name__ == "__main__":
    main()