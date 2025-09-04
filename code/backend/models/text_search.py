import torch
# import clip  # Temporarily disabled - install clip-by-openai if needed
try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    clip = None
import numpy as np
import sqlite3
import os
import json
import logging
from PIL import Image
from typing import List, Dict, Any, Optional
from pathlib import Path

#xconfigure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextToImageSearcher:
    #clip-based text-to-image search system that enables zero-shot semantic search
    #users can search for images using natural language descriptions
    def __init__(self, model_name="ViT-B/32", device=None):
        #initialise clip model for text-to-image search
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.preprocess = None
        
        #database paths
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        self.db_path = os.path.join(self.base_dir, "data", "image_metadata.db")
        self.processed_dir = os.path.join(self.base_dir, "data", "processed")
        self.clip_embeddings_dir = os.path.join(self.base_dir, "data", "clip_embeddings")
        
        #create directories
        os.makedirs(self.clip_embeddings_dir, exist_ok=True)
        
        logger.info(f"Initializing CLIP text-to-image searcher with model: {model_name}")
        logger.info(f"Target device: {self.device}")
        
        self._load_model()
    
    def _load_model(self):
        #load clip model and preprocessing pipeline
        try:
            logger.info("Loading CLIP model...")
            self.model, self.preprocess = clip.load(self.model_name, device=self.device)
            logger.info(f"CLIP model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            if self.device == "cuda":
                logger.info("Falling back to CPU...")
                self.device = "cpu"
                self._load_model()
            else:
                raise RuntimeError(f"Failed to load CLIP model on CPU: {e}")
    
    def encode_text(self, text_query: str) -> np.ndarray:
        #encode text query into clip embedding space 
        try:
            logger.debug(f"Encoding text query: '{text_query}'") #natural language description ("a photo of a sunset")
            
            #tokenize and encode text
            text_tokens = clip.tokenize([text_query]).to(self.device)
            
            with torch.no_grad():
                text_features = self.model.encode_text(text_tokens)
                # normalise features
                text_features /= text_features.norm(dim=-1, keepdim=True)
            
            return text_features.cpu().numpy()[0]
            
        except Exception as e:
            logger.error(f"Failed to encode text query '{text_query}': {e}")
            raise Exception(f"Text encoding failed: {str(e)}")
    
    def encode_image(self, image_path: str) -> np.ndarray:
        #encode image into clip embedding space

        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")
            
            logger.debug(f"Encoding image: {image_path}")
            #load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
                image_features /= image_features.norm(dim=-1, keepdim=True)
            
            return image_features.cpu().numpy()[0]
            
        except Exception as e:
            logger.error(f"Failed to encode image '{image_path}': {e}")
            raise Exception(f"Image encoding failed: {str(e)}")
    
    def generate_clip_embeddings(self, force_regenerate=False):
        #generate clip embeddings for all processed images
        logger.info("Generating CLIP embeddings for all images...")
        
        #get all images from database
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        c.execute('SELECT filename, filepath FROM images WHERE processing_status = "completed"')
        images = c.fetchall()
        conn.close()
        
        if not images:
            logger.warning("No processed images found in database")
            return
        
        generated_count = 0
        skipped_count = 0
        
        for filename, filepath in images:
            try:
                #determine embedding path
                base_name = os.path.splitext(filename)[0]
                embedding_path = os.path.join(self.clip_embeddings_dir, f"{base_name}_clip.npy")
                
                #skip if embedding exists and not forcing regeneration
                if os.path.exists(embedding_path) and not force_regenerate:
                    skipped_count += 1
                    continue
                
                #find processed image path
                processed_filename = f"{base_name}_resized.jpg"
                processed_path = os.path.join(self.processed_dir, processed_filename)
                
                if not os.path.exists(processed_path):
                    logger.warning(f"Processed image not found: {processed_path}")
                    continue
                
                #gfenerate clip embedding
                embedding = self.encode_image(processed_path)
                
                # Save embedding
                np.save(embedding_path, embedding)
                
                #update database with clip embedding path
                conn = sqlite3.connect(self.db_path)
                c = conn.cursor()
                c.execute(
                    'UPDATE images SET clip_embedding_path = ? WHERE filename = ?',
                    (embedding_path, filename)
                )
                conn.commit()
                conn.close()
                
                generated_count += 1
                logger.info(f"Generated CLIP embedding for: {filename}")
                
            except Exception as e:
                logger.error(f"Failed to generate embedding for {filename}: {e}")
                continue
        
        logger.info(f"CLIP embedding generation complete: {generated_count} generated, {skipped_count} skipped")
    
    def search_by_text(self, text_query: str, top_k: int = 10, similarity_threshold: float = 0.1) -> List[Dict[str, Any]]:
        #search for images using natural language text query
        #returns list of dictionaries containing image metadata and similarity scores
        try:
            logger.info(f"Text search query: '{text_query}' (top_k={top_k})")
            
            #encode text query
            text_embedding = self.encode_text(text_query)
            #get all images with clip embeddings
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            c.execute('''
                SELECT filename, filepath, clip_embedding_path, auto_caption, 
                       primary_category, classification_tags 
                FROM images 
                WHERE clip_embedding_path IS NOT NULL 
                AND processing_status = "completed"
            ''')
            
            images = c.fetchall()
            conn.close()
            
            if not images:
                logger.warning("No images with CLIP embeddings found")
                return []
            
            #calculate similarities
            similarities = []
            
            for filename, filepath, embedding_path, caption, category, tags in images:
                try:
                    if not os.path.exists(embedding_path):
                        logger.warning(f"CLIP embedding not found: {embedding_path}")
                        continue
                    
                    #load image embedding
                    image_embedding = np.load(embedding_path)
                    
                    #calculate cosine similarity
                    similarity = np.dot(text_embedding, image_embedding)
                    
                    #only include results above threshold
                    if similarity >= similarity_threshold:
                        similarities.append({
                            'filename': filename,
                            'filepath': filepath,
                            'similarity_score': float(similarity),
                            'caption': caption or '',
                            'category': category or '',
                            'tags': tags or '[]'
                        })
                
                except Exception as e:
                    logger.error(f"Error processing {filename}: {e}")
                    continue
            
            #sort by similarity (highest first)
            similarities.sort(key=lambda x: x['similarity_score'], reverse=True)
            
            #return top_k results
            results = similarities[:top_k]
            
            #add ranking information
            for i, result in enumerate(results):
                result['rank'] = i + 1
                
                #parse tags if they exist
                try:
                    result['tags'] = json.loads(result['tags']) if result['tags'] else []
                except:
                    result['tags'] = []
            
            logger.info(f"Text search found {len(results)} results for '{text_query}'")
            
            return results
            
        except Exception as e:
            logger.error(f"Text search failed for '{text_query}': {e}")
            raise Exception(f"Text search failed: {str(e)}")
    
    def search_by_text_with_filters(self, text_query: str, top_k: int = 10, 
                                   category_filter: Optional[str] = None,
                                   confidence_threshold: float = 0.1) -> Dict[str, Any]:
        
        #advanced text search with category filtering and metadata
        import time
        start_time = time.time()
        
        try:
            #perform basic text search
            results = self.search_by_text(text_query, top_k * 2, confidence_threshold)  #get more results for filtering
            
            #apply category filter if specified
            if category_filter:
                filtered_results = []
                for result in results:
                    if (result['category'].lower() == category_filter.lower() or 
                        category_filter.lower() in result['category'].lower()):
                        filtered_results.append(result)
                results = filtered_results
            
            #limit to top_k
            results = results[:top_k]
            
            search_time = time.time() - start_time
            
            return {
                'query': text_query,
                'results': results,
                'metadata': {
                    'total_found': len(results),
                    'search_time_ms': int(search_time * 1000),
                    'category_filter': category_filter,
                    'confidence_threshold': confidence_threshold
                }
            }
            
        except Exception as e:
            logger.error(f"Advanced text search failed: {e}")
            raise Exception(f"Advanced text search failed: {str(e)}")
    
    def get_text_search_suggestions(self, partial_query: str) -> List[str]:
        #generate search suggestions based on existing captions and categories
        try:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            #get unique captions and categories for suggestions
            c.execute('''
                SELECT DISTINCT auto_caption, primary_category 
                FROM images 
                WHERE auto_caption IS NOT NULL 
                AND primary_category IS NOT NULL
            ''')
            
            data = c.fetchall()
            conn.close()
            
            suggestions = set()
            partial_lower = partial_query.lower()
            
            #add caption-based suggestions
            for caption, category in data:
                if caption and partial_lower in caption.lower():
                    suggestions.add(caption)
                
                #add category-based suggestions
                if category:
                    category_query = f"a photo of {category}"
                    if partial_lower in category_query.lower():
                        suggestions.add(category_query)
            
            #add common search patterns
            common_patterns = [
                "a photo of a cat", "a photo of a dog", "a landscape photo",
                "people in a photo", "a sunset photo", "urban scenery",
                "nature photography", "indoor scene", "outdoor activity",
                "food photography", "architectural photo"
            ]
            
            for pattern in common_patterns:
                if partial_lower in pattern.lower():
                    suggestions.add(pattern)
            
            return sorted(list(suggestions))[:10]  #return top 10 suggestions
            
        except Exception as e:
            logger.error(f"Failed to get search suggestions: {e}")
            return []


#global instance for efficient reuse
_text_searcher_instance = None

def get_text_searcher():
    #singleton pattern to avoid reloading clip model multiple times
    global _text_searcher_instance
    
    if _text_searcher_instance is None:
        logger.info("Initializing global CLIP text searcher...")
        _text_searcher_instance = TextToImageSearcher()
    
    return _text_searcher_instance

def search_by_text(text_query: str, top_k: int = 10, similarity_threshold: float = 0.1):
    #convenience function for text to image search
    searcher = get_text_searcher()
    return searcher.search_by_text(text_query, top_k, similarity_threshold)

def generate_clip_embeddings(force_regenerate=False):
    #convenience function to generate clip embeddings
    searcher = get_text_searcher()
    return searcher.generate_clip_embeddings(force_regenerate)


#example usage and testing
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python text_search.py <text_query> [top_k]")
        print("Example: python text_search.py 'a photo of a sunset' 5")
        sys.exit(1)
    
    text_query = sys.argv[1]
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    
    try:
        #test text search
        print(f"\nSearching for: '{text_query}'")
        print(f"Top {top_k} results:")
        print("-" * 50)
        
        results = search_by_text(text_query, top_k)
        
        if not results:
            print("No results found. Make sure CLIP embeddings are generated.")
            print("Run: python text_search.py --generate-embeddings")
        else:
            for result in results:
                print(f"{result['rank']}. {result['filename']}")
                print(f"   Similarity: {result['similarity_score']:.3f}")
                print(f"   Caption: {result['caption']}")
                print(f"   Category: {result['category']}")
                print()
        
    except Exception as e:
        if "--generate-embeddings" in sys.argv:
            print("Generating CLIP embeddings for all images...")
            generate_clip_embeddings()
            print("CLIP embeddings generated successfully!")
        else:
            print(f"Error: {e}")
            sys.exit(1)
