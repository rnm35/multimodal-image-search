import os
import numpy as np
import faiss

EMBEDDING_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/faiss_index'))
INDEX_PATH = os.path.join(EMBEDDING_DIR, 'index.faiss')

def get_embedding_files():
    """Get all .npy embedding files in the directory."""
    if not os.path.exists(EMBEDDING_DIR):
        return []
    
    embedding_files = [f for f in os.listdir(EMBEDDING_DIR) if f.endswith('.npy')]
    embedding_files.sort() 
    return embedding_files

def load_embeddings():
    """Load and stack all embeddings from .npy files."""
    embedding_files = get_embedding_files()
    
    if not embedding_files:
        raise ValueError('No embedding files found in directory.')
    
    embeddings = []
    for file in embedding_files:
        arr = np.load(os.path.join(EMBEDDING_DIR, file))
        #ensure 2D (if single vector, expand dims)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        embeddings.append(arr)

    embeddings = np.vstack(embeddings)
    print(f"Loaded {len(embeddings)} embeddings with shape {embeddings.shape}")
    return embeddings

def build_and_save_index():
    """Build FAISS index from embeddings and save to disk."""
    #load embeddings
    embeddings = load_embeddings()
    
    #build FAISS index
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings.astype(np.float32))
    
    #ensure directory exists
    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    
    #save the index to disk
    faiss.write_index(index, INDEX_PATH)
    print(f"FAISS index saved to {INDEX_PATH}")
    return index

def index_exists():
    """Check if FAISS index file exists."""
    return os.path.exists(INDEX_PATH)

def is_index_outdated():
    """Check if index is older than any embedding files."""
    if not index_exists():
        return True
    
    index_mtime = os.path.getmtime(INDEX_PATH)
    embedding_files = get_embedding_files()
    
    for file in embedding_files:
        file_path = os.path.join(EMBEDDING_DIR, file)
        if os.path.getmtime(file_path) > index_mtime:
            return True
    
    return False

def ensure_index_exists():
    """Ensure FAISS index exists and is up to date."""
    if not index_exists():
        print("FAISS index not found. Building new index...")
        return build_and_save_index()
    elif is_index_outdated():
        print("FAISS index is outdated. Rebuilding...")
        return build_and_save_index()
    else:
        print("FAISS index is up to date.")
        return faiss.read_index(INDEX_PATH)

if __name__ == "__main__":
    try:
        build_and_save_index()
    except Exception as e:
        print(f"Error building FAISS index: {e}")
        exit(1)
