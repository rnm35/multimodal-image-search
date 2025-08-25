import os
import numpy as np
import faiss
import json
from .sync_database import sync_database_with_files, get_database_stats

EMBEDDING_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/faiss_index'))
INDEX_PATH = os.path.join(EMBEDDING_DIR, 'index.faiss')
MAPPING_PATH = os.path.join(EMBEDDING_DIR, 'index_mapping.json')

def get_embedding_files():
    #get all .npy embedding files in the directory
    if not os.path.exists(EMBEDDING_DIR):
        return []
    
    embedding_files = [f for f in os.listdir(EMBEDDING_DIR) if f.endswith('.npy')]
    
    #sort numerically instead of alphabetically to ensure proper order
    #extract numeric part for sorting
    try:
        embedding_files.sort(key=lambda f: int(os.path.splitext(f)[0]))
    except ValueError:
        #fallback to alphabetical if non-numeric files exist
        embedding_files.sort()
    return embedding_files

def load_embeddings():
    #load and stack all embeddings from .npy files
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
    # automatically sync database with existing files
    print("[INFO] Auto-syncing database before rebuilding index...")
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    db_synced = sync_database_with_files(base_dir)
    
    # database stats
    db_count = get_database_stats(base_dir)
    print(f"[INFO] Database contains {db_count} image records")
    
    #load embeddings and create mapping
    embedding_files = get_embedding_files()
    if not embedding_files:
        raise ValueError('No embedding files found in directory.')
    
    embeddings = []
    file_mapping = {}  # index_id -> embedding_filename
    
    for i, file in enumerate(embedding_files):
        arr = np.load(os.path.join(EMBEDDING_DIR, file))
        #ensure 2D (if single vector, expand dims)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        embeddings.append(arr)
        file_mapping[i] = file
    
    embeddings = np.vstack(embeddings)
    print(f"Loaded {len(embeddings)} embeddings with shape {embeddings.shape}")
    
    #build faiss index
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings.astype(np.float32))
    
    # save index
    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    
    #save the index-to-file mapping
    with open(MAPPING_PATH, 'w') as f:
        json.dump(file_mapping, f, indent=2)
    
    print(f"[INFO] FAISS index saved to {INDEX_PATH}")
    print(f"[INFO] Index mapping saved to {MAPPING_PATH}")
    print(f"[INFO] Index contains {embeddings.shape[0]} vectors")
    
    if db_synced:
        print("[INFO] Database and FAISS index are now fully synchronized!")
    
    return index

def index_exists():
    return os.path.exists(INDEX_PATH)

def is_index_outdated():
    #check if index is older than any embedding files
    if not index_exists():
        return True
    
    #also check if mapping file exists
    if not os.path.exists(MAPPING_PATH):
        return True
    
    index_mtime = os.path.getmtime(INDEX_PATH)
    embedding_files = get_embedding_files()
    
    for file in embedding_files:
        file_path = os.path.join(EMBEDDING_DIR, file)
        if os.path.getmtime(file_path) > index_mtime:
            return True
    
    return False

def ensure_index_exists():
    #ensure FAISS index exists and is up to date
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
