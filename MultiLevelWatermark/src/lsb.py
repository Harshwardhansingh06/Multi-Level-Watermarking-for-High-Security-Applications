import numpy as np
import cv2

def embed_lsb(image, watermark):

    h,w = watermark.shape

    watermarked = image.copy()

    for i in range(h):
        for j in range(w):

            bit = watermark[i,j] // 255

            watermarked[i,j,0] = (watermarked[i,j,0] & 254) | bit

    return watermarked



def extract_lsb(image):

    if len(image.shape) == 2:
        channel = image
    else:
        channel = image[:,:,0]

    h,w = channel.shape

    watermark = np.zeros((h,w),dtype=np.uint8)

    for i in range(h):
        for j in range(w):

            watermark[i,j] = channel[i,j] & 1

    watermark = watermark * 255

    return watermark