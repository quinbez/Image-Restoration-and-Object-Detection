import numpy as np
import cv2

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