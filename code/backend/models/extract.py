import torch
from torchvision import models, transforms
from PIL import Image

#load resnet50 model
resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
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
        features = resnet(image).squeeze().numpy()
    return features
    