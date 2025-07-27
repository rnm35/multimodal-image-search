import os
import numpy as np
import faiss

EMBEDDING_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/faiss_index'))
INDEX_PATH = os.path.join(EMBEDDING_DIR, 'index.faiss')

#collect all .npy files in the embedding directory
embedding_files = [f for f in os.listdir(EMBEDDING_DIR) if f.endswith('.npy')]
embedding_files.sort() 

#load and stack all embeddings
embeddings = []
for file in embedding_files:
    arr = np.load(os.path.join(EMBEDDING_DIR, file))
    #esure 2D (if single vector, expand dims)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    embeddings.append(arr)

if not embeddings:
    raise ValueError('No embedding files found in directory.')

embeddings = np.vstack(embeddings)
print(f"Loaded {len(embeddings)} embeddings with shape {embeddings.shape}")

#build FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings.astype(np.float32))

#save the index to disk
faiss.write_index(index, INDEX_PATH)
print(f"FAISS index saved to {INDEX_PATH}")
