from models.extract import extract_features

image_path = "../data/processed/0_resized.jpg"

features = extract_features(image_path)

print("Feature vector shape:", features.shape)
print("First 10 values:", features[:10])
