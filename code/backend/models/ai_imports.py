#conditional ai imports - only import if packages are available

#try to import ai packages, fall back gracefully if not available
try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
    BLIP_AVAILABLE = True
except ImportError:
    BLIP_AVAILABLE = False
    print("BLIP not available - captioning disabled")

try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("CLIP not available - text search disabled")

#dummy functions when AI packages aren't available
def dummy_caption_image(image_path):
    return "AI captioning not available"

def dummy_classify_image(image_path, category_type, num_categories):
    return {
        'primary_category': 'unknown',
        'confidence_score': 0.0,
        'all_categories': [],
        'tags': []
    }

