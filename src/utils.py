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
