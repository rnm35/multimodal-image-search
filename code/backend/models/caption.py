import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import logging
import os

#configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageCaptioner:
    #unconditional captioning (description) and conditional captioning (prompts)
    
    
    def __init__(self, model_name="Salesforce/blip-image-captioning-base", device=None):

        #initialise
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None
        
        logger.info(f"Initializing BLIP captioner with model: {model_name}")
        logger.info(f"Target device: {self.device}")
        
        self._load_model()
    
    def _load_model(self):
        #load blip processor and model with float16 precision
        try:
            logger.info("Loading BLIP processor...")
            self.processor = BlipProcessor.from_pretrained(self.model_name)
            
            logger.info("Loading BLIP model...")
            if self.device == "cuda":
                #float16 for gpu efficiency
                self.model = BlipForConditionalGeneration.from_pretrained(
                    self.model_name, 
                    torch_dtype=torch.float16
                ).to(self.device)
                logger.info("Model loaded on GPU with float16 precision")
            else:
                #float32 for cpu compatibility - test
                self.model = BlipForConditionalGeneration.from_pretrained(self.model_name)
                logger.info("Model loaded on CPU with float32 precision")
                
        except Exception as e:
            logger.error(f"Failed to load BLIP model: {e}")
            if self.device == "cuda":
                logger.info("Falling back to CPU...")
                self.device = "cpu"
                self._load_model()  #recursive cpu fallback
            else:
                raise RuntimeError(f"Failed to load BLIP model on CPU: {e}")
    
    def generate_caption(self, image_path, prompt=None, max_length=50):
        #generate caption for given image
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        try:
            #load and preprocess image
            logger.debug(f"Processing image: {image_path}")
            image = Image.open(image_path).convert('RGB')
            
            #prepare inputs for the model
            if prompt:
                #conditional captioning with prompt
                logger.debug(f"Generating conditional caption with prompt: '{prompt}'")
                inputs = self.processor(image, text=prompt, return_tensors="pt")
            else:
                #unconditional captioning
                logger.debug("Generating unconditional caption")
                inputs = self.processor(image, return_tensors="pt")
            
            #move inputs to appropriate device and dtype
            if self.device == "cuda":
                inputs = inputs.to(self.device, torch.float16)
            else:
                inputs = inputs.to(self.device)
            
            #generate caption
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs, 
                    max_new_tokens=max_length,
                    num_beams=5,  # beam search for better quality
                    early_stopping=True,
                    pad_token_id=self.processor.tokenizer.pad_token_id
                )
            
            #decode and clean generated caption
            caption = self.processor.batch_decode(
                generated_ids, 
                skip_special_tokens=True
            )[0].strip()
            
            #rremove prompt from conditional captions
            if prompt and caption.startswith(prompt):
                caption = caption[len(prompt):].strip()
            
            logger.debug(f"Generated caption: '{caption}'")
            return caption
            
        except Exception as e:
            logger.error(f"Caption generation failed for {image_path}: {e}")
            raise Exception(f"Failed to generate caption: {str(e)}")
    
    def generate_multiple_captions(self, image_paths, prompt=None, max_length=50):
        #generate captions for multiple images efficiently
        #processes images sequentially but could be optimized for batch processing

        results = {}
        
        logger.info(f"Generating captions for {len(image_paths)} images...")
        
        for i, image_path in enumerate(image_paths, 1):
            try:
                caption = self.generate_caption(image_path, prompt, max_length)
                results[image_path] = caption
                logger.info(f"[{i}/{len(image_paths)}] {os.path.basename(image_path)}: '{caption}'")
                
            except Exception as e:
                logger.error(f"[{i}/{len(image_paths)}] Failed to caption {image_path}: {e}")
                results[image_path] = None
        
        return results
    
    def get_suggested_prompts(self):
        #list of suggested prompts for conditional captioning
        #test more
        
        return [
            "a photography of",
            "this is a picture of",
            "an image showing",
            "a photo taken of",
            "a scene with",
            "artwork depicting"
        ]


#global captioner instance for efficient reuse
_captioner_instance = None

def get_captioner():
    #singleton pattern to avoid reloading  model multiple times
    
    global _captioner_instance
    
    if _captioner_instance is None:
        logger.info("Initializing global BLIP captioner...")
        _captioner_instance = ImageCaptioner()
    
    return _captioner_instance

def caption_image(image_path, prompt=None, max_length=50):
    #convenience function to generate a caption for a single image
    captioner = get_captioner()
    return captioner.generate_caption(image_path, prompt, max_length)


#example usage and testing
if __name__ == "__main__":
    #test the captioning functionality
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python caption.py <image_path> [prompt]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    prompt = sys.argv[2] if len(sys.argv) > 2 else None
    
    try:
        caption = caption_image(image_path, prompt)
        print(f"Image: {image_path}")
        print(f"Prompt: {prompt if prompt else 'None (unconditional)'}")
        print(f"Caption: {caption}")
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1) 