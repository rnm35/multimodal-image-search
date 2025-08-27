#!/usr/bin/env python3
#image search with topk Filtering and precision@k evaluation
import os
import numpy as np
import faiss
import sqlite3
import json
import time
from typing import List, Dict, Tuple, Optional, Set
from .extract import extract_features
from .search import ImageSearcher
from .db import get_db_path

class AdvancedImageSearcher(ImageSearcher):
    #enhanced image searcher with advanced filtering and evaluation capabilities
    def __init__(self):
        super().__init__()
        self.search_stats = {
            'total_searches': 0,
            'avg_search_time': 0,
            'precision_scores': []
        }
    
    def search_with_filters(self, 
                          query_image_path: str, 
                          top_k: int = 5, #number of results to return
                          similarity_threshold: float = 0.0, #minimum similarity score (0-1)
                          category_filter: Optional[str] = None,
                          tags_filter: Optional[List[str]] = None,
                          confidence_threshold: Optional[float] = None, #minimum classification confidence
                          exclude_query: bool = True) -> Dict: #whether to exclude the query image from results
        start_time = time.time()
        
        try:
            #step 1 get initial faiss search results (get more than needed for filtering)
            initial_k = min(top_k * 3, 100)  # get 3x more results for filtering
            raw_results = self.search_similar_images(query_image_path, initial_k)
            
            #step2 apply filters
            filtered_results = self._apply_filters(
                raw_results,
                similarity_threshold=similarity_threshold,
                category_filter=category_filter,
                tags_filter=tags_filter,
                confidence_threshold=confidence_threshold,
                exclude_query=exclude_query,
                query_path=query_image_path
            )
            
            #step 3 limit to requested top_k
            final_results = filtered_results[:top_k]
            #step 4 nhance with additional metadata
            enhanced_results = self._enhance_with_metadata(final_results)
            search_time = time.time() - start_time
            self._update_search_stats(search_time)
            
            return {
                'results': enhanced_results,
                'metadata': {
                    'query_image': query_image_path,
                    'total_found': len(filtered_results),
                    'returned': len(final_results),
                    'search_time_ms': round(search_time * 1000, 2),
                    'filters_applied': {
                        'similarity_threshold': similarity_threshold,
                        'category_filter': category_filter,
                        'tags_filter': tags_filter,
                        'confidence_threshold': confidence_threshold
                    }
                }
            }
            
        except Exception as e:
            print(f"[ERROR] Advanced search failed: {e}")
            raise
    
    #apply various filters to search results
    def _apply_filters(self, results: List[Dict], **filters) -> List[Dict]:
        filtered = results.copy()
        
        #similarity threshold
        if filters.get('similarity_threshold', 0) > 0:
            threshold = filters['similarity_threshold']
            filtered = [r for r in filtered if r.get('similarity_score', 0) >= threshold]
        
        #category
        if filters.get('category_filter'):
            category = filters['category_filter'].lower()
            filtered = [r for r in filtered if 
                       r.get('category', '').lower() == category]
        
        #tags
        if filters.get('tags_filter'):
            tags = [tag.lower() for tag in filters['tags_filter']]
            filtered = [r for r in filtered if 
                       self._has_matching_tags(r, tags)]
        
        #confidence threshold
        if filters.get('confidence_threshold'):
            conf_threshold = filters['confidence_threshold']
            filtered = [r for r in filtered if 
                       r.get('caption_confidence', 0) >= conf_threshold]
        
        #exclude query image
        if filters.get('exclude_query', True) and filters.get('query_path'):
            query_filename = os.path.basename(filters['query_path'])
            filtered = [r for r in filtered if 
                       r.get('filename', '') != query_filename]
        
        return filtered
    
    def _has_matching_tags(self, result: Dict, target_tags: List[str]) -> bool:
        #check if result has any of the target tags
        result_tags_str = result.get('classification_tags', '{}')
        try:
            result_tags = json.loads(result_tags_str) if result_tags_str else []
            if isinstance(result_tags, list):
                result_tags_lower = [tag.lower() for tag in result_tags]
                return any(tag in result_tags_lower for tag in target_tags)
        except (json.JSONDecodeError, TypeError):
            pass
        return False
    
    def _enhance_with_metadata(self, results: List[Dict]) -> List[Dict]:
        #enhance results with additional metadata from database
        if not results:
            return results
        
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        for result in results:
            filename = result.get('filename', '')
            if filename:
                c.execute('''
                    SELECT auto_caption, manual_caption, caption_confidence,
                           primary_category, classification_tags, 
                           classification_confidence, dominant_colors,
                           has_faces, has_text, quality_score
                    FROM images 
                    WHERE filename = ?
                ''', (filename,))
                
                metadata = c.fetchone()
                if metadata:
                    (auto_caption, manual_caption, caption_conf, 
                     category, tags, class_conf, colors, 
                     has_faces, has_text, quality) = metadata
                    
                    result.update({
                        'auto_caption': auto_caption or "",
                        'manual_caption': manual_caption or "",
                        'display_caption': manual_caption or auto_caption or "",
                        'caption_confidence': caption_conf,
                        'category': category,
                        'classification_tags': tags,
                        'classification_confidence': class_conf,
                        'dominant_colors': colors,
                        'has_faces': bool(has_faces),
                        'has_text': bool(has_text),
                        'quality_score': quality
                    })
        
        conn.close()
        return results
    
    def _update_search_stats(self, search_time: float):
        #update internal search statistics
        self.search_stats['total_searches'] += 1
        current_avg = self.search_stats['avg_search_time']
        total = self.search_stats['total_searches']
        
        #update running average
        self.search_stats['avg_search_time'] = (
            (current_avg * (total - 1) + search_time) / total
        )
    
    def get_search_statistics(self) -> Dict:
        return self.search_stats.copy()


class PrecisionAtKEvaluator:
    #Evaluate search quality using precision@k
    
    def __init__(self, searcher: AdvancedImageSearcher):
        self.searcher = searcher
        self.evaluation_results = []
    
    def evaluate_precision_at_k(self, 
                               test_queries: List[str], #list of query image paths
                               ground_truth: Dict[str, Set[str]], #dict mapping query_image -> set of relevant image filenames
                               k_values: List[int] = [1, 3, 5, 10]) -> Dict: #List of K values to evaluate

        print(f"Evaluating Precision@K for {len(test_queries)} queries...")
        
        all_precisions = {k: [] for k in k_values}
        query_results = []
        
        for i, query_path in enumerate(test_queries):
            print(f"Processing query {i+1}/{len(test_queries)}: {os.path.basename(query_path)}")
            
            try:
                #get search results
                max_k = max(k_values)
                search_result = self.searcher.search_with_filters(query_path, top_k=max_k)
                results = search_result['results']
                
                #get ground truth for this query
                query_key = os.path.basename(query_path)
                relevant_images = ground_truth.get(query_key, set())
                
                #calculate precision@k for each k value
                query_precisions = {}
                for k in k_values:
                    top_k_results = results[:k]
                    retrieved_filenames = {r['filename'] for r in top_k_results}
                    
                    if k > 0:
                        precision = len(retrieved_filenames & relevant_images) / k
                    else:
                        precision = 0
                    
                    query_precisions[k] = precision
                    all_precisions[k].append(precision)
                
                query_results.append({
                    'query': query_key,
                    'relevant_count': len(relevant_images),
                    'precisions': query_precisions,
                    'search_time': search_result['metadata']['search_time_ms']
                })
                
            except Exception as e:
                print(f"Error processing query {query_path}: {e}")
                continue
        
        #calculate average precision@k
        avg_precisions = {}
        for k in k_values:
            if all_precisions[k]:
                avg_precisions[k] = np.mean(all_precisions[k])
            else:
                avg_precisions[k] = 0
        
        evaluation_result = {
            'average_precisions': avg_precisions,
            'query_results': query_results,
            'total_queries': len(test_queries),
            'successful_queries': len(query_results),
            'k_values': k_values
        }
        
        self.evaluation_results.append(evaluation_result)
        return evaluation_result
    
    def create_ground_truth_from_categories(self, limit_per_category: int = 10) -> Dict[str, Set[str]]:
        #create ground truth by grouping images by their categories
        #images in the same category are considered relevant to each other
        print("Creating ground truth from image categories...")
        
        conn = sqlite3.connect(self.searcher.db_path)
        c = conn.cursor()
        
        #get images grouped by category
        c.execute('''
            SELECT filename, primary_category 
            FROM images 
            WHERE primary_category IS NOT NULL 
            AND primary_category != ''
            ORDER BY primary_category, created_at
        ''')
        
        rows = c.fetchall()
        conn.close()
        
        #group by category
        categories = {}
        for filename, category in rows:
            if category not in categories:
                categories[category] = []
            categories[category].append(filename)
        
        #create ground truth, each image is relevant to others in same category
        ground_truth = {}
        for category, filenames in categories.items():
            if len(filenames) >= 2:  #only use categories with multiple images
                limited_files = filenames[:limit_per_category]
                for filename in limited_files:
                    #all other images in same category are relevant
                    relevant = set(limited_files) - {filename}
                    ground_truth[filename] = relevant
        
        print(f"Created ground truth with {len(ground_truth)} query images")
        print(f"Categories used: {list(categories.keys())}")
        
        return ground_truth
    
    def generate_evaluation_report(self, evaluation_result: Dict) -> str:
        #generate a formatted evaluation report
        report = []
        report.append("=" * 60)
        report.append("PRECISION@K EVALUATION REPORT")
        report.append("=" * 60)
        
        #summary statistics
        avg_prec = evaluation_result['average_precisions']
        report.append(f"\nAVERAGE PRECISION SCORES:")
        for k, precision in avg_prec.items():
            report.append(f"  Precision@{k}: {precision:.4f} ({precision*100:.2f}%)")
        
        #performance metrics
        query_results = evaluation_result['query_results']
        if query_results:
            avg_search_time = np.mean([r['search_time'] for r in query_results])
            report.append(f"\n⏱PERFORMANCE METRICS:")
            report.append(f"  Average search time: {avg_search_time:.2f}ms")
            report.append(f"  Total queries processed: {evaluation_result['successful_queries']}")
            report.append(f"  Success rate: {evaluation_result['successful_queries']}/{evaluation_result['total_queries']} ({100*evaluation_result['successful_queries']/evaluation_result['total_queries']:.1f}%)")
        
        #best and worst performing queries
        if len(query_results) > 0:
            #sort by precision@5
            sorted_results = sorted(query_results, 
                                  key=lambda x: x['precisions'].get(5, 0), 
                                  reverse=True)
            
            report.append(f"\nTOP PERFORMING QUERIES (Precision@5):")
            for result in sorted_results[:3]:
                p5 = result['precisions'].get(5, 0)
                report.append(f"  {result['query']}: {p5:.4f}")
            
            report.append(f"\nLOWEST PERFORMING QUERIES (Precision@5):")
            for result in sorted_results[-3:]:
                p5 = result['precisions'].get(5, 0)
                report.append(f"  {result['query']}: {p5:.4f}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)

# convenience functions for api integration
def search_with_advanced_filters(query_image_path: str, **kwargs) -> Dict:
    searcher = AdvancedImageSearcher()
    return searcher.search_with_filters(query_image_path, **kwargs)

def evaluate_system_precision(sample_size: int = 20) -> Dict:
    searcher = AdvancedImageSearcher()
    evaluator = PrecisionAtKEvaluator(searcher)
    
    #create ground truth from categories
    ground_truth = evaluator.create_ground_truth_from_categories()
    
    #select random sample of queries
    query_images = list(ground_truth.keys())[:sample_size]
    query_paths = [f"data/processed/{img}" for img in query_images 
                   if os.path.exists(f"data/processed/{img}")]
    
    #evaluate
    result = evaluator.evaluate_precision_at_k(query_paths, ground_truth)
    
    #generate report
    report = evaluator.generate_evaluation_report(result)
    print(report)
    
    return result

