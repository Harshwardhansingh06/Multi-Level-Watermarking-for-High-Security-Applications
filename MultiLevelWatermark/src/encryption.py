import numpy as np

def xor_encrypt(image, key=123):
    encrypted = np.bitwise_xor(image, key)
    return encrypted

def xor_decrypt(image, key=123):
    decrypted = np.bitwise_xor(image, key)
    return decrypted