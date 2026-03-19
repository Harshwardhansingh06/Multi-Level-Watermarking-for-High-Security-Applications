import pywt
import cv2
import numpy as np

def embed_dwt(image):

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Discrete Wavelet Transform
    coeffs = pywt.dwt2(gray, 'haar')

    # Split coefficients
    LL, (LH, HL, HH) = coeffs

    # Modify LH band to embed watermark
    LH = LH + 2

    # Reconstruct the image
    watermarked = pywt.idwt2((LL, (LH, HL, HH)), 'haar')

    # Convert back to valid image format
    watermarked = np.clip(watermarked, 0, 255)
    watermarked = np.uint8(watermarked)

    return watermarked