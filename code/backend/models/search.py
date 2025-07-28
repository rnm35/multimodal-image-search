import os
import numpy as np
import faiss
import sqlite3
from typing import List, Tuple
from .extract import extract_features
from .build_faiss_index import ensure_index_exists

class ImageSearcher:
    def __init__(self):
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        self.index_path = os.path.join(self.base_dir, 'data', 'faiss_index', 'index.faiss')
        self.db_path = os.path.join(self.base_dir, 'data', 'image_metadata.db')
        self.index = None
        self._load_index()
    
    def _load_index(self):
        #load faiss index from disk, building if necessary
        try:
            self.index = ensure_index_exists()
            print(f"Loaded FAISS index with {self.index.ntotal} vectors")
        except Exception as e:
            raise FileNotFoundError(f"Failed to load or build FAISS index: {e}")
    
    def search_similar_images(self, query_image_path: str, top_k: int = 5) -> List[dict]:
        #search for similar images given a query image.
        #query_image_path: Path to the query image
        #top_k: Number of similar images to return
        #returns list of dictionaries containing image metadata and similarity scores
        
        try:
            print(f"[DEBUG] Starting search with query: {query_image_path}")
            
            if self.index is None:
                raise RuntimeError("FAISS index not loaded")
            
            #extract features from query image
            print("[DEBUG] Extracting features from query image...")
            query_features = extract_features(query_image_path)
            print(f"[DEBUG] Query features shape: {query_features.shape}")
            
            #ensure query features are 2D
            if query_features.ndim == 1:
                query_features = query_features[np.newaxis, :]
            
            #search for similar images
            print(f"[DEBUG] Searching FAISS index for top {top_k} results...")
            distances, indices = self.index.search(query_features.astype(np.float32), top_k)
            print(f"[DEBUG] FAISS search results - distances: {distances[0]}, indices: {indices[0]}")
            
            #get metadata for similar images
            results = []
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx != -1:  #valid result
                    print(f"[DEBUG] Processing result {i}: index={idx}, distance={distance}")
                    metadata = self._get_image_metadata(idx)
                    if metadata:
                        metadata['similarity_score'] = float(1.0 / (1.0 + distance))  #convert distance to similarity
                        metadata['rank'] = i + 1
                        results.append(metadata)
                        print(f"[DEBUG] Added result: {metadata['filename']}")
                    else:
                        print(f"[DEBUG] No metadata found for index {idx}")
            
            print(f"[DEBUG] Search completed. Found {len(results)} results")
            return results
            
        except Exception as e:
            print(f"[ERROR] Search failed: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _get_image_metadata(self, index_id: int) -> dict:
        """Get image metadata from database by index ID."""
        try:
            print(f"[DEBUG] Looking up metadata for index {index_id}")
            
            #get the embedding filename for this faiss index position
            embedding_dir = os.path.join(self.base_dir, 'data', 'faiss_index')
            embedding_files = [f for f in os.listdir(embedding_dir) if f.endswith('.npy')]
            
            #sort numerically instead of alphabetically to match index building
            #etract numeric part for sorting
            try:
                embedding_files.sort(key=lambda f: int(os.path.splitext(f)[0]))
            except ValueError:
                #allback to alphabetical if non-numeric files exist
                embedding_files.sort()
            
            if index_id >= len(embedding_files):
                print(f"[DEBUG] Index {index_id} out of range (max: {len(embedding_files)-1})")
                return None
            
            #get the embedding filename for this index
            embedding_filename = embedding_files[index_id]
            #extract the base filename (remove .npy extension)
            base_filename = os.path.splitext(embedding_filename)[0]
            #add back the original extension (assume .jpg but check database)
            
            print(f"[DEBUG] Embedding file for index {index_id}: {embedding_filename}")
            print(f"[DEBUG] Looking for base filename: {base_filename}")
            
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            #check database
            c.execute("SELECT COUNT(*) FROM images")
            count = c.fetchone()[0]
            print(f"[DEBUG] Database has {count} records")
            
            #get all records to understand the structure
            c.execute("SELECT rowid, id, filename FROM images ORDER BY rowid")
            all_records = c.fetchall()
            print(f"[DEBUG] All database records: {all_records}")
            
            #try to find the record by matching the base filename
            # embedding file "x.npy" should match image "x.jpg"
            c.execute('''
                SELECT id, filename, filepath, embedding_path, caption 
                FROM images 
                WHERE filename LIKE ? OR filename LIKE ? OR filename LIKE ?
            ''', (f"{base_filename}.jpg", f"{base_filename}.jpeg", f"{base_filename}.png"))
            
            row = c.fetchone()
            conn.close()
            
            if row:
                print(f"[DEBUG] Found metadata for index {index_id}: {row[1]}")
                return {
                    'id': row[0],
                    'filename': row[1],
                    'filepath': row[2],
                    'embedding_path': row[3],
                    'caption': row[4] or ''
                }
            else:
                print(f"[DEBUG] No metadata found for base filename: {base_filename}")
                return None
            
        except Exception as e:
            print(f"[ERROR] Error getting metadata for index {index_id}: {e}")
            import traceback
            traceback.print_exc()
            return None

def search_similar_images(query_image_path: str, top_k: int = 5) -> List[dict]:

    #convenience function to search for similar images.

    searcher = ImageSearcher()
    return searcher.search_similar_images(query_image_path, top_k) 