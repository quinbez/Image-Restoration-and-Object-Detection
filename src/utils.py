import time
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage import img_as_float

def calculate_metrics(true_image, test_image):
    """
    Calculates PSNR and SSIM between a ground truth image and a test image.
    Both images are converted to float (0.0 to 1.0) for consistent evaluation.
    """
    true_float = img_as_float(true_image)
    test_float = img_as_float(test_image)
    
    # Calculate PSNR
    psnr_value = psnr(true_float, test_float, data_range=1.0)
    
    # Calculate SSIM
    ssim_value = ssim(
        true_float, 
        test_float, 
        data_range=1.0, 
        channel_axis=-1 if len(true_float.shape) == 3 else None
    )
    
    return {"psnr": psnr_value, "ssim": ssim_value}

def evaluate_filter(filter_func, *args, **kwargs):
    """
    Wraps a filter function to measure its execution time.
    This tracks the 'runtime' metric required for the performance analysis.
    """
    start_time = time.time()
    restored_image = filter_func(*args, **kwargs)
    end_time = time.time()
    
    execution_time = end_time - start_time
    return restored_image, execution_time

def plot_results(images, titles, figsize=(15, 5)):
    """
    Plots a list of images side-by-side with titles.
    Perfect for visual comparisons in the final report.
    """
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    
    # Handle the case where there is only one image
    if n == 1:
        axes = [axes]
        
    for ax, img, title in zip(axes, images, titles):
        # Clip values to [0, 1] just in case to avoid matplotlib warnings
        display_img = np.clip(img_as_float(img), 0, 1)
        
        # If grayscale, use gray colormap
        if len(display_img.shape) == 2:
            ax.imshow(display_img, cmap='gray')
        else:
            ax.imshow(display_img)
            
        ax.set_title(title)
        ax.axis('off')
        
    plt.tight_layout()
    plt.show()