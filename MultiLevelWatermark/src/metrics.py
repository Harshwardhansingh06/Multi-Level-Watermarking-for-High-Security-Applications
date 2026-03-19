import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim

def psnr(original, watermarked):

    # convert both images to grayscale
    if len(original.shape) == 3:
        original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    if len(watermarked.shape) == 3:
        watermarked = cv2.cvtColor(watermarked, cv2.COLOR_BGR2GRAY)

    # resize watermarked image if size mismatch
    watermarked = cv2.resize(watermarked,(original.shape[1],original.shape[0]))

    mse = np.mean((original - watermarked) ** 2)

    if mse == 0:
        return 100

    max_pixel = 255.0

    psnr_value = 20 * np.log10(max_pixel / np.sqrt(mse))

    return psnr_value


def calculate_ssim(original, watermarked):

    if len(original.shape) == 3:
        original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    if len(watermarked.shape) == 3:
        watermarked = cv2.cvtColor(watermarked, cv2.COLOR_BGR2GRAY)

    watermarked = cv2.resize(watermarked,(original.shape[1],original.shape[0]))

    score,_ = ssim(original, watermarked, full=True)

    return score