import numpy as np
import cv2

def add_noise(image):

    noise = np.random.normal(0,10,image.shape)

    noisy_image = image + noise

    noisy_image = np.clip(noisy_image,0,255)

    return noisy_image.astype('uint8')