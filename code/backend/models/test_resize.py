import os
from models.preprocess import resize_image

input_path = os.path.join("..", "data", "raw", "0.jpg")
output_path = os.path.join("..", "data", "processed", "0_resized.jpg")

resize_image(input_path, output_path)
