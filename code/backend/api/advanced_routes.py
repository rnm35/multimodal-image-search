import os
import json
import time
from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
from ..models.advanced_search import (
    AdvancedImageSearcher, 
    PrecisionAtKEvaluator,
    search_with_advanced_filters,
    evaluate_system_precision
)
from ..models.preprocess import resize_image

#create blueprint
advanced_api_bp = Blueprint('advanced_api', __name__)
UPLOAD_FOLDER = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw'))
PROCESSED_FOLDER = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed'))

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

@advanced_api_bp.route('/search/advanced', methods=['POST'])
def advanced_search_endpoint():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        #parse parameters
        top_k = min(int(request.form.get('top_k', 5)), 50) #number of results
        similarity_threshold = float(request.form.get('similarity_threshold', 0.0)) #minimum similarity score
        category_filter = request.form.get('category_filter', '').strip() or None #filter by specific category
        confidence_threshold = request.form.get('confidence_threshold', None) #minimum classification confiden ce
        exclude_query = request.form.get('exclude_query', 'true').lower() == 'true' #whether to exclude query image from results
        
        #parse tags filter
        tags_filter = None
        tags_json = request.form.get('tags_filter', '')
        if tags_json:
            try:
                tags_filter = json.loads(tags_json)
                if not isinstance(tags_filter, list):
                    tags_filter = None
            except json.JSONDecodeError:
                tags_filter = None
        
        #convert confidence threshold
        if confidence_threshold:
            try:
                confidence_threshold = float(confidence_threshold)
            except (ValueError, TypeError):
                confidence_threshold = None
        
        # validate parameters
        if top_k <= 0:
            return jsonify({'error': 'top_k must be positive'}), 400
        if not (0 <= similarity_threshold <= 1):
            return jsonify({'error': 'similarity_threshold must be between 0 and 1'}), 400
        if confidence_threshold is not None and not (0 <= confidence_threshold <= 1):
            return jsonify({'error': 'confidence_threshold must be between 0 and 1'}), 400
        
        # save and preprocess query image
        filename = secure_filename(file.filename)
        query_raw_path = os.path.join(UPLOAD_FOLDER, f"query_advanced_{filename}")
        query_processed_path = os.path.join(PROCESSED_FOLDER, f"query_advanced_{os.path.splitext(filename)[0]}_resized.jpg")
        
        file.save(query_raw_path)
        resize_image(query_raw_path, query_processed_path)
        
        #perform advanced search
        search_result = search_with_advanced_filters(
            query_processed_path,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            category_filter=category_filter,
            tags_filter=tags_filter,
            confidence_threshold=confidence_threshold,
            exclude_query=exclude_query
        )
        
        #cxlean up temporary files
        if os.path.exists(query_raw_path):
            os.remove(query_raw_path)
        if os.path.exists(query_processed_path):
            os.remove(query_processed_path)
        
        #format response
        response = {
            'success': True,
            'query_filename': filename,
            'results': search_result['results'],
            'metadata': search_result['metadata'],
            'filters_applied': {
                'top_k': top_k,
                'similarity_threshold': similarity_threshold,
                'category_filter': category_filter,
                'tags_filter': tags_filter,
                'confidence_threshold': confidence_threshold,
                'exclude_query': exclude_query
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        #clean up on error
        if 'query_raw_path' in locals() and os.path.exists(query_raw_path):
            os.remove(query_raw_path)
        if 'query_processed_path' in locals() and os.path.exists(query_processed_path):
            os.remove(query_processed_path)
        
        print(f"[ERROR] Advanced search failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Advanced search failed: {str(e)}'
        }), 500

@advanced_api_bp.route('/search/by_category', methods=['GET'])
def search_by_category_endpoint():
    category = request.args.get('category', '').strip()
    if not category:
        return jsonify({'error': 'Category parameter is required'}), 400
    
    limit = min(int(request.args.get('limit', 20)), 100)
    
    try:
        searcher = AdvancedImageSearcher()
        #search by category using database query
        import sqlite3
        conn = sqlite3.connect(searcher.db_path)
        c = conn.cursor()
        
        c.execute('''
            SELECT filename, filepath, primary_category, auto_caption,
                   classification_confidence, quality_score
            FROM images 
            WHERE primary_category = ?
            ORDER BY classification_confidence DESC, quality_score DESC
            LIMIT ?
        ''', (category, limit))
        
        rows = c.fetchall()
        conn.close()
        
        results = []
        for row in rows:
            filename, filepath, cat, caption, conf, quality = row
            results.append({
                'filename': filename,
                'filepath': filepath,
                'category': cat,
                'auto_caption': caption or '',
                'classification_confidence': conf,
                'quality_score': quality,
                'similarity_score': 1.0,  #perfect match for category
                'rank': len(results) + 1
            })
        
        return jsonify({
            'success': True,
            'category': category,
            'results': results,
            'metadata': {
                'total_found': len(results),
                'search_type': 'category',
                'limit': limit
            }
        })
        
    except Exception as e:
        print(f"[ERROR] Category search failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Category search failed: {str(e)}'
        }), 500

@advanced_api_bp.route('/search/by_tags', methods=['POST'])
def search_by_tags_endpoint():
    #search images by classification tags
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'JSON body required'}), 400
        
        tags = data.get('tags', [])
        if not isinstance(tags, list) or not tags:
            return jsonify({'error': 'tags array is required'}), 400
        
        limit = min(int(data.get('limit', 20)), 100)
        match_type = data.get('match_type', 'any').lower()
        
        if match_type not in ['any', 'all']:
            return jsonify({'error': 'match_type must be "any" or "all"'}), 400
        
        searcher = AdvancedImageSearcher()
        
        #search by tags using database query
        import sqlite3
        conn = sqlite3.connect(searcher.db_path)
        c = conn.cursor()
        
        #buiild query based on match type
        if match_type == 'any':
            conditions = ' OR '.join(['classification_tags LIKE ?' for _ in tags])
            params = [f'%{tag}%' for tag in tags] + [limit]
        else:
            conditions = ' AND '.join(['classification_tags LIKE ?' for _ in tags])
            params = [f'%{tag}%' for tag in tags] + [limit]
        
        query = f'''
            SELECT filename, filepath, primary_category, auto_caption,
                   classification_tags, classification_confidence
            FROM images 
            WHERE classification_tags IS NOT NULL 
            AND ({conditions})
            ORDER BY classification_confidence DESC
            LIMIT ?
        '''
        
        c.execute(query, params)
        rows = c.fetchall()
        conn.close()
        
        results = []
        for row in rows:
            filename, filepath, category, caption, tags_json, conf = row
        
            try:
                parsed_tags = json.loads(tags_json) if tags_json else []
            except json.JSONDecodeError:
                parsed_tags = []
            
            results.append({
                'filename': filename,
                'filepath': filepath,
                'category': category,
                'auto_caption': caption or '',
                'classification_tags': parsed_tags,
                'classification_confidence': conf,
                'similarity_score': conf or 0.5,  # use confidence as similarity
                'rank': len(results) + 1
            })
        
        return jsonify({
            'success': True,
            'search_tags': tags,
            'match_type': match_type,
            'results': results,
            'metadata': {
                'total_found': len(results),
                'search_type': 'tags',
                'limit': limit
            }
        })
        
    except Exception as e:
        print(f"[ERROR] Tags search failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Tags search failed: {str(e)}'
        }), 500

@advanced_api_bp.route('/evaluation/precision_at_k', methods=['POST'])
def precision_evaluation_endpoint():
    #evaluate system precision@k
    try:
        data = request.get_json() or {}
        
        sample_size = min(int(data.get('sample_size', 20)), 50) #number of queries to evaluate
        k_values = data.get('k_values', [1, 3, 5, 10]) #k values to evaluate
        
        if not isinstance(k_values, list) or not all(isinstance(k, int) and k > 0 for k in k_values):
            return jsonify({'error': 'k_values must be array of positive integers'}), 400
        
        start_time = time.time()
        evaluation_result = evaluate_system_precision(sample_size)
        evaluation_time = time.time() - start_time
        #timing information
        evaluation_result['evaluation_time_seconds'] = round(evaluation_time, 2)
        evaluation_result['timestamp'] = time.time()
        
        return jsonify({
            'success': True,
            'evaluation_result': evaluation_result,
            'metadata': {
                'sample_size': sample_size,
                'k_values': k_values,
                'evaluation_time': evaluation_time
            }
        })
        
    except Exception as e:
        print(f"[ERROR] Precision evaluation failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Precision evaluation failed: {str(e)}'
        }), 500

@advanced_api_bp.route('/analytics/search_performance', methods=['GET'])
def search_performance_endpoint():
    #get search performance analytics
    try:
        searcher = AdvancedImageSearcher()
        stats = searcher.get_search_statistics()
        
        # system information
        import sqlite3
        conn = sqlite3.connect(searcher.db_path)
        c = conn.cursor()
        
        # database stats
        c.execute('SELECT COUNT(*) FROM images')
        total_images = c.fetchone()[0]

        c.execute('SELECT COUNT(*) FROM images WHERE primary_category IS NOT NULL')
        categorized_images = c.fetchone()[0]
        
        c.execute('SELECT COUNT(DISTINCT primary_category) FROM images WHERE primary_category IS NOT NULL')
        unique_categories = c.fetchone()[0]
        
        conn.close()
        
        #faiss index info
        index_info = {
            'total_vectors': searcher.index.ntotal if searcher.index else 0,
            'vector_dimension': searcher.index.d if searcher.index else 0
        }
        
        response = {
            'success': True,
            'search_statistics': stats,
            'database_statistics': {
                'total_images': total_images,
                'categorized_images': categorized_images,
                'unique_categories': unique_categories,
                'categorization_rate': categorized_images / total_images if total_images > 0 else 0
            },
            'index_statistics': index_info,
            'system_capabilities': {
                'advanced_filtering': True,
                'category_search': True,
                'tag_search': True,
                'precision_evaluation': True
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"[ERROR] Performance analytics failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Performance analytics failed: {str(e)}'
        }), 500

@advanced_api_bp.route('/categories/available', methods=['GET'])
def available_categories_endpoint():
    # list of available categories with counts
    try:
        searcher = AdvancedImageSearcher()
        
        import sqlite3
        conn = sqlite3.connect(searcher.db_path)
        c = conn.cursor()
        
        c.execute('''
            SELECT primary_category, COUNT(*) as count
            FROM images 
            WHERE primary_category IS NOT NULL AND primary_category != ''
            GROUP BY primary_category
            ORDER BY count DESC, primary_category
        ''')
        
        rows = c.fetchall()
        conn.close()
        
        categories = []
        for category, count in rows:
            categories.append({
                'category': category,
                'count': count
            })
        
        return jsonify({
            'success': True,
            'categories': categories,
            'total_categories': len(categories),
            'total_categorized_images': sum(cat['count'] for cat in categories)
        })
        
    except Exception as e:
        print(f"[ERROR] Categories listing failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Categories listing failed: {str(e)}'
        }), 500

