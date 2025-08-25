import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

def rebuild_index():
    try:
        print("Rebuilding FAISS index with mapping...")
        
        from models.build_faiss_index import build_and_save_index
        index = build_and_save_index()
        
        print(f"Index rebuilt successfully with {index.ntotal} vectors")
        print("Mapping file created for reliable lookups")
        
        return True
        
    except Exception as e:
        print(f"Failed to rebuild index: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = rebuild_index()
    print(f"\nResult: {'SUCCESS' if success else 'FAILED'}")
