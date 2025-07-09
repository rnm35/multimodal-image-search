import cv2
import os

def resize_image(input_path, output_path, size=(224, 224)):
    image = cv2.imread(input_path)

    if image is None:
        raise ValueError(f"Failed to load image at: {input_path}")

    resized = cv2.resize(image, size)

    cv2.imwrite(output_path, resized)
    print(f"Saved resized image to {output_path}")
