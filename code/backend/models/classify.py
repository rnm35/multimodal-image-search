import torch
# import clip  # Temporarily disabled - install clip-by-openai if needed
try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    clip = None
from PIL import Image
import logging
import os
import json
import numpy as np

#configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageClassifier:
    #clip-based image classification system for automatic tagging and categorization
    
    def __init__(self, model_name="ViT-B/32", device=None):
        #initialize clip model for image classification
        
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.preprocess = None
        
        #predefined category sets for classification
        self.category_sets = {
            'general': [
                'a photo of a person', 'a photo of an animal', 'a photo of a vehicle',
                'a photo of nature', 'a photo of food', 'a photo of a building',
                'a photo of an object', 'a photo of art', 'a photo of sports',
                'a photo of technology'
            ],
            'detailed': [
                'a photo of a dog', 'a photo of a cat', 'a photo of a bird',
                'a photo of a car', 'a photo of a landscape', 'a photo of a portrait',
                'a photo of a flower', 'a photo of a tree', 'a photo of the ocean',
                'a photo of a building', 'a photo of food', 'a photo of a sunset',
                'a photo of a mountain', 'a photo of a city', 'a photo of artwork'
            ],
            'activity': [
                'people playing sports', 'people eating', 'people working',
                'people relaxing', 'people traveling', 'people celebrating',
                'outdoor activities', 'indoor activities', 'exercise',
                'entertainment'
            ]
        }
        
        logger.info(f"initializing clip classifier with model: {model_name}")
        logger.info(f"target device: {self.device}")
        
        self._load_model()
    
    def _load_model(self):
        #load clip model and preprocessing pipeline
        try:
            logger.info("loading clip model...")
            self.model, self.preprocess = clip.load(self.model_name, device=self.device)
            logger.info(f"clip model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"failed to load clip model: {e}")
            if self.device == "cuda":
                logger.info("falling back to cpu...")
                self.device = "cpu"
                self._load_model()  #recursive fallback to cpu
            else:
                raise RuntimeError(f"failed to load clip model on cpu: {e}")
    
    def classify_image(self, image_path, categories=None, top_k=3):
        #classify image into predefined categories using clip
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"image not found: {image_path}")
        
        #use default general categories if none provided
        if categories is None:
            categories = self.category_sets['general']
        elif isinstance(categories, str) and categories in self.category_sets:
            categories = self.category_sets[categories]
        
        try:
            logger.debug(f"classifying image: {image_path}")
            
            #load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            
            #encode text categories
            text_inputs = clip.tokenize(categories).to(self.device)
            
            #compute features
            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
                text_features = self.model.encode_text(text_inputs)
                
                #calculate similarities
                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)
                
                similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
                values, indices = similarity[0].topk(min(top_k, len(categories)))
            
            #prepare results
            results = []
            for i, (value, idx) in enumerate(zip(values, indices)):
                category = categories[idx.item()].replace('a photo of ', '').replace('a photo of a ', '')
                confidence = value.item()
                results.append({
                    'category': category,
                    'confidence': confidence,
                    'rank': i + 1
                })
            
            #determine primary category (highest confidence)
            primary_category = results[0]['category'] if results else 'unknown'
            
            logger.debug(f"classification results: {results}")
            
            return {
                'primary_category': primary_category,
                'classifications': results,
                'confidence_score': results[0]['confidence'] if results else 0.0
            }
            
        except Exception as e:
            logger.error(f"classification failed for {image_path}: {e}")
            raise Exception(f"failed to classify image: {str(e)}")
    
    def generate_tags(self, image_path, tag_prompts=None, threshold=0.3):
        #generate descriptive tags for an image using custom prompts
        
        if tag_prompts is None:
            tag_prompts = [
                'indoor', 'outdoor', 'daytime', 'nighttime', 'sunny', 'cloudy',
                'colorful', 'black and white', 'close-up', 'wide shot',
                'people', 'animals', 'nature', 'urban', 'rural',
                'vintage', 'modern', 'artistic', 'documentary style'
            ]
        
        try:
            logger.debug(f"generating tags for: {image_path}")
            
            #load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            
            #create text prompts for binary classification
            text_prompts = [f"this image shows {tag}" for tag in tag_prompts]
            text_inputs = clip.tokenize(text_prompts).to(self.device)
            
            #compute features
            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
                text_features = self.model.encode_text(text_inputs)
                
                #calculate similarities
                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)
                
                similarities = (100.0 * image_features @ text_features.T).softmax(dim=-1)[0]
            
            #filter tags above threshold
            relevant_tags = []
            for tag, similarity in zip(tag_prompts, similarities):
                confidence = similarity.item()
                if confidence > threshold:
                    relevant_tags.append({
                        'tag': tag,
                        'confidence': confidence
                    })
            
            #sort by confidence
            relevant_tags.sort(key=lambda x: x['confidence'], reverse=True)
            
            logger.debug(f"generated {len(relevant_tags)} tags above threshold {threshold}")
            
            return relevant_tags
            
        except Exception as e:
            logger.error(f"tag generation failed for {image_path}: {e}")
            raise Exception(f"failed to generate tags: {str(e)}")
    
    def batch_classify(self, image_paths, categories=None, top_k=3):
        #classify multiple images efficiently
        
        results = {}
        logger.info(f"batch classifying {len(image_paths)} images...")
        
        for i, image_path in enumerate(image_paths, 1):
            try:
                result = self.classify_image(image_path, categories, top_k)
                results[image_path] = result
                logger.info(f"[{i}/{len(image_paths)}] {os.path.basename(image_path)}: {result['primary_category']}")
                
            except Exception as e:
                logger.error(f"[{i}/{len(image_paths)}] failed to classify {image_path}: {e}")
                results[image_path] = None
        
        return results
    
    def get_available_categories(self):
        #get all available category sets
        return {
            'sets': list(self.category_sets.keys()),
            'categories': self.category_sets
        }
    
    def add_custom_categories(self, name, categories):
        #add custom category set
        self.category_sets[name] = categories
        logger.info(f"added custom category set '{name}' with {len(categories)} categories")


#global classifier instance for efficient reuse
_classifier_instance = None

def get_classifier():
    #singleton pattern to avoid reloading model multiple times
    
    global _classifier_instance
    
    if _classifier_instance is None:
        logger.info("initializing global clip classifier...")
        _classifier_instance = ImageClassifier()
    
    return _classifier_instance

def classify_image(image_path, categories=None, top_k=3):
    #convenience function to classify a single image
    classifier = get_classifier()
    return classifier.classify_image(image_path, categories, top_k)

def generate_tags(image_path, tag_prompts=None, threshold=0.3):
    #convenience function to generate tags for a single image
    classifier = get_classifier()
    return classifier.generate_tags(image_path, tag_prompts, threshold)


#example usage and testing
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("usage: python classify.py <image_path> [category_set]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    category_set = sys.argv[2] if len(sys.argv) > 2 else 'general'
    
    try:
        #test classification
        print(f"\nclassifying: {image_path}")
        print(f"category set: {category_set}")
        
        result = classify_image(image_path, category_set)
        print(f"\nprimary category: {result['primary_category']}")
        print(f"confidence: {result['confidence_score']:.2%}")
        
        print("\ntop classifications:")
        for item in result['classifications']:
            print(f"  {item['rank']}. {item['category']} ({item['confidence']:.2%})")
        
        #test tag generation
        print(f"\ngenerating tags...")
        tags = generate_tags(image_path)
        print("relevant tags:")
        for tag_info in tags[:5]:  #top 5 tags
            print(f"  • {tag_info['tag']} ({tag_info['confidence']:.2%})")
        
    except Exception as e:
        print(f"error: {e}")
        sys.exit(1)

