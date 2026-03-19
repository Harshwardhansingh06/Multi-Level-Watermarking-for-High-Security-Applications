import cv2

from src.lsb import embed_lsb, extract_lsb
from src.dwt import embed_dwt
from src.metrics import psnr, calculate_ssim
from src.encryption import xor_encrypt, xor_decrypt
from src.attack import add_noise

print("Program started")

print("Loading images...")

original = cv2.imread("images/original.png")
watermark = cv2.imread("images/watermark.png",0)

if original is None:
    print("Original image not found")
    exit()

if watermark is None:
    print("Watermark image not found")
    exit()

print("Encrypting watermark...")

encrypted_watermark = xor_encrypt(watermark)

print("Applying LSB watermark...")

lsb_image = embed_lsb(original, encrypted_watermark)

print("Applying DWT watermark layer...")

final_image = embed_dwt(lsb_image)

cv2.imwrite("output/watermarked.png",final_image)

print("Watermarked image saved in output folder")

print("Applying attack (noise)...")

attacked_image = add_noise(final_image)

cv2.imwrite("output/attacked.png",attacked_image)

print("Extracting watermark...")

extracted = extract_lsb(attacked_image)

decrypted = xor_decrypt(extracted)

cv2.imwrite("output/extracted_watermark.png",decrypted)

quality_psnr = psnr(original, final_image)

import cv2

# convert original if needed
if len(original.shape) == 3:
    original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
else:
    original_gray = original

# convert final image if needed
if len(final_image.shape) == 3:
    final_gray = cv2.cvtColor(final_image, cv2.COLOR_BGR2GRAY)
else:
    final_gray = final_image

quality_ssim = calculate_ssim(original_gray, final_gray)

print("PSNR Value:",quality_psnr)

print("SSIM Value:",quality_ssim)
cv2.imshow("Original Image", original)
cv2.imshow("Watermarked Image", final_image)
cv2.imshow("Attacked Image", attacked_image)
cv2.imshow("Extracted Watermark", decrypted)

cv2.waitKey(0)
cv2.destroyAllWindows()