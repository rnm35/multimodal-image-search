#!/usr/bin/env python3
import os
#fix openmp conflict on windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from models.search import search_similar_images

def debug_search():
    print("🔍 Testing search functionality directly...\n")
    
    #look for test images
    data_dir = os.path.join("..", "data")
    raw_dir = os.path.join(data_dir, "raw")
    processed_dir = os.path.join(data_dir, "processed")
    
    if not os.path.exists(raw_dir):
        print(f"Raw directory not found: {raw_dir}")
        return
    
    #get available images
    raw_images = [f for f in os.listdir(raw_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    processed_images = [f for f in os.listdir(processed_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"Available raw images: {raw_images}")
    print(f"Available processed images: {processed_images}")
    
    if not raw_images:
        print("No raw images found. Please upload some images first using /api/upload")
        return
    
    #use first available image for testing
    test_image = os.path.join(raw_dir, raw_images[0])
    print(f"\n Testing search with: {test_image}")
    
    try:
        #run search
        results = search_similar_images(test_image, top_k=3)
        
        print(f"\n Search completed successfully!")
        print(f"Found {len(results)} similar images:")
        
        for result in results:
            print(f"  - {result['filename']} (similarity: {result['similarity_score']:.3f})")
            
    except Exception as e:
        print(f"\n Search failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_search() 