import torch
from torchvision import models, transforms
from PIL import Image

#load resnet50 model
resnet = models.resnet50(pretrained=True)
resnet = torch.nn.Sequential(*list(resnet.children())[:-1]) #remove classification layer
resnet.eval() #evaluation mode disables dropout and batch normalisation

#image preprocessing for resnet
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
    ])

def extract_features(image_path):
    image = Image.open(image_path).convert('RGB')
    image = preprocess(image).unsqueeze(0) #add batch dimension
    with torch.no_grad():
        features = resnet(tensor).squeeze().numpy()
    return features.numpy()
    

#test
from models.extract import extract_features

path = "code/data/processed/example_resized.jpg"
embeddings = extract_features(path)
#output shape and first 10 features
print("Shape: ", embeddings.shape)
print("First 10: ", embeddings[:10])
#INTEGRATE WITH UPLOAD ROUTE