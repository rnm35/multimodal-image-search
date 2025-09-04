import os
import numpy as np
import faiss
import sqlite3
import json
from typing import List, Tuple
from .extract import extract_features
from .build_faiss_index import ensure_index_exists

class ImageSearcher:
    def __init__(self):
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        self.index_path = os.path.join(self.base_dir, 'data', 'faiss_index', 'index.faiss')
        self.mapping_path = os.path.join(self.base_dir, 'data', 'faiss_index', 'index_mapping.json')
        self.db_path = os.path.join(self.base_dir, 'data', 'image_metadata.db')
        self.index = None
        self.index_mapping = None
        self._load_index()
    
    def _load_index(self):
        #load faiss index from disk, building if necessary
        try:
            self.index = ensure_index_exists()
            print(f"Loaded FAISS index with {self.index.ntotal} vectors")
            
            # load index mapping if available
            if os.path.exists(self.mapping_path):
                with open(self.mapping_path, 'r') as f:
                    self.index_mapping = json.load(f)
                print(f"Loaded index mapping with {len(self.index_mapping)} entries")
            else:
                print("No index mapping found, using fallback lookup method")
                self.index_mapping = None
                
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
                        #better similarity calculation using inverse square root
                        #this gives more gradual falloff than exponential
                        if distance == 0:
                            similarity = 1.0  # Perfect match
                        else:
                            #use inverse square root for gradual decline
                            similarity = 1.0 / np.sqrt(1.0 + distance)
                        metadata['similarity_score'] = float(max(0.0, similarity))
                        print(f"[DEBUG] Distance: {distance:.4f} -> Similarity: {similarity:.4f} ({similarity*100:.1f}%)")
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
            
            #use mapping file if available
            if self.index_mapping and str(index_id) in self.index_mapping:
                embedding_filename = self.index_mapping[str(index_id)]
                print(f"[DEBUG] Using mapping: index {index_id} -> {embedding_filename}")
            else:
                #fallback to directory scanning
                embedding_dir = os.path.join(self.base_dir, 'data', 'faiss_index')
                if not os.path.exists(embedding_dir):
                    print(f"[ERROR] Embedding directory not found: {embedding_dir}")
                    return None
                    
                embedding_files = [f for f in os.listdir(embedding_dir) if f.endswith('.npy')]
                
                #sort numerically to match index building order
                try:
                    embedding_files.sort(key=lambda f: int(os.path.splitext(f)[0]))
                except ValueError:
                    embedding_files.sort()
                
                if index_id >= len(embedding_files):
                    print(f"[DEBUG] Index {index_id} out of range (max: {len(embedding_files)-1})")
                    return None
                
                embedding_filename = embedding_files[index_id]
                print(f"[DEBUG] Fallback lookup: index {index_id} -> {embedding_filename}")
            
            #extract the base filename (remove .npy extension)
            base_filename = os.path.splitext(embedding_filename)[0]
            
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            #first try to find by exact embedding path match
            embedding_dir = os.path.join(self.base_dir, 'data', 'faiss_index')
            embedding_path = os.path.join(embedding_dir, embedding_filename)
            # Select all metadata including classification data
            c.execute('''
                SELECT id, filename, filepath, embedding_path, auto_caption, primary_category, classification_confidence
                FROM images 
                WHERE embedding_path = ?
            ''', (embedding_path,))
            
            row = c.fetchone()
            
            # if not found by embedding path, try filename matching
            if not row:
                # try various image extensions
                extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
                for ext in extensions:
                    c.execute('''
                        SELECT id, filename, filepath, embedding_path, auto_caption, primary_category, classification_confidence
                        FROM images 
                        WHERE filename = ?
                    ''', (f"{base_filename}{ext}",))
                    row = c.fetchone()
                    if row:
                        break
            
            # if still not found, try partial filename matching
            if not row:
                c.execute('''
                    SELECT id, filename, filepath, embedding_path, auto_caption, primary_category, classification_confidence
                    FROM images 
                    WHERE filename LIKE ?
                ''', (f"{base_filename}%",))
                row = c.fetchone()
            
            conn.close()
            
            if row:
                print(f"[DEBUG] Found metadata for index {index_id}: {row[1]}")
                return {
                    'id': row[0],
                    'filename': row[1],
                    'filepath': row[2],
                    'embedding_path': row[3],
                    'caption': row[4] or '',  # auto_caption
                    'auto_caption': row[4] or '',
                    'primary_category': row[5] or 'unknown',
                    'classification_confidence': row[6] or 0.0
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