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