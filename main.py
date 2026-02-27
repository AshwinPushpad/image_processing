import cv2
import os
import numpy as np
def exp_laplacian(image):
    image = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    laplacian_var = cv2.Laplacian(image, cv2.CV_64F).var()

    print(f"Sharpness score: {laplacian_var:.2f}")
    print("Blurry" if laplacian_var < 100 else "Sharp")


def tenengrad(image, ksize=3):
    # Calculate Sobel in x and y directions
    Gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=ksize)
    Gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=ksize)
    # Sum of squared gradients
    FM = Gx**2 + Gy**2
    return np.mean(FM)

if __name__ == '__main__':
    for img in os.listdir("sample_images"):
        print(img)
        tenengrad(f"sample_images/{img}")
        print('-----------------------')
