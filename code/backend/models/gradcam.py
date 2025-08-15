import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn.functional as F
from torch.autograd import Variable
import logging

#configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GradCAM:
    #gradcam implementation for resnet50 feature explanation

    def __init__(self, model_name='resnet50', target_layer_name='layer4', device=None):
        #initialize gradcam with resnet model
        self.model_name = model_name
        self.target_layer_name = target_layer_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        
        #initialize storage for gradients and activations
        self.gradients = None
        self.activations = None
        
        #load and prepare model
        self.model = self._load_model()
        self.target_layer = self._get_target_layer()
        
        #register hooks for gradient capture
        self._register_hooks()
        
        #image preprocessing pipeline (same as extract.py)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        logger.info(f"GradCAM initialized with {model_name} on {self.device}")
        logger.info(f"Target layer: {target_layer_name}")
    
    def _load_model(self):
        #load pre-trained resnet50 model
        try:
            model = models.resnet50(pretrained=True)
            model = model.to(self.device)
            model.eval()
            return model
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _get_target_layer(self):
        #get target layer for gradient extraction
        if self.target_layer_name == 'layer4':
            return self.model.layer4[-1]  #;ast block of layer4
        elif self.target_layer_name == 'layer3':
            return self.model.layer3[-1]
        elif self.target_layer_name == 'layer2':
            return self.model.layer2[-1]
        else:
            raise ValueError(f"Unsupported target layer: {self.target_layer_name}")
    
    def _register_hooks(self):
        #Register forward and backward hooks to capture gradients and activations
        
        def forward_hook(module, input, output):
            self.activations = output
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        #register hooks
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)
    
    def generate_cam(self, image_path, save_path=None, return_heatmap=True):
        #generate gradcam heatmap for an image
        try:
            #load and preprocess image
            original_image = Image.open(image_path).convert('RGB')
            input_tensor = self.transform(original_image).unsqueeze(0).to(self.device)
            input_tensor.requires_grad_()
            
            #frward pass
            self.model.zero_grad()
            output = self.model(input_tensor)
            
            #get the feature vector (before final classification layer)
            # global average pooled features for resnet50
            features = F.adaptive_avg_pool2d(self.activations, (1, 1))
            features = features.view(features.size(0), -1)
            
            # calculate gradients of feature vector
            #L2 norm of features as target for backprop
            target_score = torch.norm(features, p=2, dim=1)
            target_score.backward()
            
            #generate cam 
            gradients = self.gradients
            activations = self.activations
            
            # pool gradients across spatial dimensions
            pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
            
            # weight activations with gradients
            for i in range(activations.size(1)):
                activations[0, i, :, :] *= pooled_gradients[i]
            
            # create heatmap
            heatmap = torch.mean(activations, dim=1).squeeze()
            heatmap = F.relu(heatmap)  # ReLU to keep positive values
            heatmap = heatmap.cpu().detach().numpy()
            
            # normalise heatmap
            if heatmap.max() > 0:
                heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
            
            #create overlay and save if requested
            overlay_path = None
            if save_path:
                overlay_path = self._create_overlay(original_image, heatmap, save_path)
            
            # clculate confidence score based on heatmap intensity
            confidence = float(np.mean(heatmap)) if heatmap.size > 0 else 0.0
            
            result = {
                'heatmap': heatmap.tolist() if return_heatmap else None,
                'overlay_path': overlay_path,
                'confidence': confidence,
                'target_layer': self.target_layer_name,
                'heatmap_shape': heatmap.shape
            }
            
            logger.info(f"Generated Grad-CAM for {image_path}")
            logger.info(f"Heatmap shape: {heatmap.shape}, Confidence: {confidence:.3f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating Grad-CAM for {image_path}: {e}")
            return {'error': str(e)}
    
    def _create_overlay(self, original_image, heatmap, save_path):
        #create and save heatmap overlay on original image
        try:
            # convert PIL image to numpy array
            img_array = np.array(original_image)
            height, width = img_array.shape[:2]
            
            #resize heatmap to match image dimensions
            heatmap_resized = cv2.resize(heatmap, (width, height))
            
            #apply colourmap
            heatmap_colored = cm.jet(heatmap_resized)[:, :, :3] * 255
            heatmap_colored = heatmap_colored.astype(np.uint8)
            
            #create overlay by blending original image with heatmap
            alpha = 0.4  # transparency factor - customisable later?
            overlay = cv2.addWeighted(img_array, 1-alpha, heatmap_colored, alpha, 0)
            
            #save overlay
            overlay_pil = Image.fromarray(overlay)
            overlay_pil.save(save_path)
            
            logger.info(f"Saved Grad-CAM overlay to {save_path}")
            return save_path
            
        except Exception as e:
            logger.error(f"Error creating overlay: {e}")
            return None
    
    def generate_multiple_cams(self, image_paths, output_dir):
        #generate gradcam visualizations for multiple images
        os.makedirs(output_dir, exist_ok=True)
        results = {}
        
        for image_path in image_paths:
            try:
                filename = os.path.basename(image_path)
                name, ext = os.path.splitext(filename)
                save_path = os.path.join(output_dir, f"{name}_gradcam{ext}")
                
                result = self.generate_cam(image_path, save_path=save_path)
                results[image_path] = result
                
            except Exception as e:
                logger.error(f"Error processing {image_path}: {e}")
                results[image_path] = {'error': str(e)}
        
        return results


#global instance for reuse
_gradcam_instance = None

def get_gradcam():
    #get singleton gradcam instance
    global _gradcam_instance
    if _gradcam_instance is None:
        _gradcam_instance = GradCAM()
    return _gradcam_instance

def generate_gradcam(image_path, save_path=None):
    #convenience function to generate gradcam for a single image

    gradcam = get_gradcam()
    return gradcam.generate_cam(image_path, save_path)

def explain_similarity_search(query_image_path, similar_image_paths, output_dir):
    #generate gradcam explanations for similarity search results

    gradcam = get_gradcam()
    
    #create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    results = {
        'query_image': query_image_path,
        'explanations': {}
    }
    
    #generate explanation for query image
    query_filename = os.path.basename(query_image_path)
    query_name = os.path.splitext(query_filename)[0]
    query_save_path = os.path.join(output_dir, f"{query_name}_query_gradcam.jpg")
    
    query_result = gradcam.generate_cam(query_image_path, save_path=query_save_path)
    results['explanations']['query'] = query_result
    
    #generate explanations for similar images
    for i, similar_path in enumerate(similar_image_paths):
        similar_filename = os.path.basename(similar_path)
        similar_name = os.path.splitext(similar_filename)[0]
        similar_save_path = os.path.join(output_dir, f"{similar_name}_similar_{i+1}_gradcam.jpg")
        
        similar_result = gradcam.generate_cam(similar_path, save_path=similar_save_path)
        results['explanations'][f'similar_{i+1}'] = similar_result
    
    logger.info(f"Generated similarity explanations in {output_dir}")
    return results


if __name__ == "__main__":
    # test functionality
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python gradcam.py <image_path> [output_path]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "gradcam_output.jpg"
    
    result = generate_gradcam(image_path, output_path)
    print(f"Grad-CAM result: {result}")

