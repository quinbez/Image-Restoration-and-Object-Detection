import numpy as np
import cv2
from skimage import restoration, img_as_float

def generate_motion_psf(size, angle):
    """
    Generates a linear motion blur Point Spread Function (PSF).
    """
    kernel = np.zeros((size, size))
    center = size // 2
    cv2.line(kernel, (0, center), (size, center), 1, thickness=1)
    
    rotation_matrix = cv2.getRotationMatrix2D((center, center), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rotation_matrix, (size, size))
    
    # Normalize so it sums to 1 to maintain image brightness
    return kernel / np.sum(kernel)

def apply_wiener_filter(image, psf, balance=0.01):
    """
    Applies a mathematically stable Wiener filter to deblur an image.
    The 'balance' parameter acts as the noise-to-signal ratio to prevent division by zero.
    """
    img_float = img_as_float(image)
    
    if len(img_float.shape) == 2:
        deblurred = restoration.wiener(img_float, psf, balance)
    else:
        deblurred = np.zeros_like(img_float)
        for i in range(3):
            deblurred[:, :, i] = restoration.wiener(img_float[:, :, i], psf, balance)
            
    return np.clip(deblurred, 0, 1)

def apply_rl_filter(image, psf, iterations=30):
    """
    Applies the iterative Richardson-Lucy algorithm with edge-padding to reduce ringing artifacts.
    """
    img_float = img_as_float(image)
    
    # Pad the image to handle edge artifacts
    pad_size = psf.shape[0]
    
    if len(img_float.shape) == 2:
        img_padded = np.pad(img_float, pad_size, mode='reflect')
        deblurred_padded = restoration.richardson_lucy(img_padded, psf, num_iter=iterations)
        # Crop back to original size
        deblurred = deblurred_padded[pad_size:-pad_size, pad_size:-pad_size]
    else:
        deblurred = np.zeros_like(img_float)
        for i in range(3):
            # Pad each channel
            channel_padded = np.pad(img_float[:, :, i], pad_size, mode='reflect')
            deblurred_padded = restoration.richardson_lucy(channel_padded, psf, num_iter=iterations)
            # Crop each channel back
            deblurred[:, :, i] = deblurred_padded[pad_size:-pad_size, pad_size:-pad_size]
            
    return np.clip(deblurred, 0, 1)