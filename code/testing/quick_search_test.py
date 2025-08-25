import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

def test_search():
    try:
        # test imports
        print("Testing imports...")
        from models.search import search_similar_images
        from models.build_faiss_index import ensure_index_exists
        print("Imports successful")
        
        #check if test iamge exists
        test_image = "code/data/processed/0_resized.jpg"
        if not os.path.exists(test_image):
            print(f"Test image not found: {test_image}")
            return False
        
        print(f"Using test image: {test_image}")
        
        #ensure index exists
        print("Ensuring FAISS index exists...")
        index = ensure_index_exists()
        print(f"Index ready with {index.ntotal} vectors")
        
        #test search
        print("Testing search...")
        results = search_similar_images(test_image, top_k=3)
        print(f"Search returned {len(results)} results")
        
        #display results
        for i, result in enumerate(results):
            print(f"  {i+1}. {result.get('filename', 'unknown')} - similarity: {result.get('similarity_score', 0):.3f}")
        
        return len(results) > 0
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_search()
    print(f"\nResult: {'SUCCESS' if success else 'FAILED'}")
