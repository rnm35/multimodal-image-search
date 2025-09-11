import os
import sqlite3
import numpy as np
import time
import json
from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename
from models.preprocess import resize_image
from models.extract import extract_features
from models.search import search_similar_images
from models.build_faiss_index import build_and_save_index
from models.sync_database import sync_database_with_files
from models.ai_config import ENABLE_CAPTIONING, ENABLE_CLASSIFICATION, ENABLE_CLIP_SEARCH, ENABLE_GRADCAM

#conditional ai imports
if ENABLE_CAPTIONING:
    from models.caption import caption_image, get_captioner
if ENABLE_CLASSIFICATION:
    from models.classify import classify_image, generate_tags, get_classifier
if ENABLE_GRADCAM:
    from models.gradcam import generate_gradcam, explain_similarity_search, get_gradcam
if ENABLE_CLIP_SEARCH:
    from models.text_search import search_by_text, generate_clip_embeddings, get_text_searcher

from models.db import (update_caption_metadata, update_processing_status, 
                      update_classification_metadata, get_images_needing_classification,
                      get_images_by_category, get_classification_stats, search_by_tags)
from models.colour_analysis import get_colour_analyzer, search_by_colour, batch_analyze_colours

api_bp = Blueprint("api", __name__)

#global cancellation flags for different processes
cancellation_flags = {
    'batch_upload': False,
    'batch_captions': False,
    'batch_classifications': False,
    'batch_colors': False,
    'batch_processing': False
}

#path configurs
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_FOLDER = os.path.join(BASE_DIR, 'data', 'processed')
EMBEDDING_FOLDER = os.path.join(BASE_DIR, 'data', 'faiss_index')
GRADCAM_FOLDER = os.path.join(BASE_DIR, 'data', 'gradcam')
DB_PATH = os.path.join(BASE_DIR, 'data', 'image_metadata.db')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs(EMBEDDING_FOLDER, exist_ok=True)
os.makedirs(GRADCAM_FOLDER, exist_ok=True)

@api_bp.route("/ping", methods=["GET"])
def ping():
    #health check endpoint
    return jsonify({"status": "ok", "message": "API is running"})

@api_bp.route("/debug/classify", methods=["GET"])
def debug_classify():
    #debug endpoint to check if classify route is registered
    try:
        from models.classify import classify_image
        return jsonify({"status": "ok", "message": "CLIP classification is available"})
    except Exception as e:
        return jsonify({"status": "error", "message": f"CLIP classification not available: {str(e)}"})

@api_bp.route("/debug/routes", methods=["GET"])
def debug_routes():
    #debug endpoint to list all registered routes
    from flask import current_app
    routes = []
    for rule in current_app.url_map.iter_rules():
        routes.append({
            'endpoint': rule.endpoint,
            'methods': list(rule.methods),
            'rule': rule.rule
        })
    return jsonify({"routes": routes})

@api_bp.route('/upload', methods=['POST'])
def upload_image():
    #validate and save image -> preprocess -> extract resnet50 -> generate captions -> store metadata -> rebuild indext
    if 'image' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['image']
    filename = secure_filename(file.filename)
    
    #check for simple mode (skip ai processing for faster bulk uploads)
    simple_mode = request.form.get('simple_mode', 'false').lower() == 'true'
    print(f"[INFO] Upload mode: {'Simple' if simple_mode else 'Full'} for {filename}")
    
    #generate file paths
    raw_path = os.path.abspath(os.path.join(UPLOAD_FOLDER, filename))
    processed_path = os.path.abspath(os.path.join(PROCESSED_FOLDER, f"{os.path.splitext(filename)[0]}_resized.jpg"))
    embedding_path = os.path.join(EMBEDDING_FOLDER, f"{os.path.splitext(filename)[0]}.npy")
    
    file.save(raw_path)
    
    try:
        #step 1 image preprocessing
        print(f"[INFO] Processing uploaded image: {filename}")
        resize_image(raw_path, processed_path)
        
        #step 2 feature extraction
        features = extract_features(processed_path)
        np.save(embedding_path, features)
        
        #step 3 generate automatic caption using BLIP (skip in simple mode)
        auto_caption = None
        caption_confidence = None
        
        if not simple_mode and ENABLE_CAPTIONING:
            try:
                print(f"[INFO] Generating automatic caption for: {filename}")
                auto_caption = caption_image(processed_path)  #use processed image for better quality
                caption_confidence = 0.85  #placeholder - enhance with actual confidence scoring later
                print(f"[INFO] Generated caption: '{auto_caption}'")
                
            except Exception as caption_error:
                print(f"[WARNING] Caption generation failed for {filename}: {caption_error}")
                #continue with upload even if captioning fails
                auto_caption = ""
                caption_confidence = 0.0
        else:
            if simple_mode:
                print(f"[INFO] Simple mode - skipping captioning for: {filename}")
            else:
                print(f"[INFO] Captioning disabled, skipping for: {filename}")
            auto_caption = ""
            caption_confidence = 0.0
        
        #step 3.5 generate automatic classification using CLIP (skip in simple mode)
        primary_category = None
        classification_confidence = None
        classification_tags = []
        
        if not simple_mode and ENABLE_CLASSIFICATION:
            try:
                print(f"[INFO] Generating automatic classification for: {filename}")
                classification_result = classify_image(processed_path, 'general', 3)
                primary_category = classification_result['primary_category']
                classification_confidence = classification_result['confidence_score']
                
                #generate tags
                tags = generate_tags(processed_path, threshold=0.3)
                classification_tags = [tag['tag'] for tag in tags[:10]]  #top 10 tags
                
                print(f"[INFO] Generated classification: '{primary_category}' with tags: {classification_tags[:3]}")
                
            except Exception as classify_error:
                print(f"[WARNING] Classification failed for {filename}: {classify_error}")
                #continue with upload even if classification fails
                primary_category = "unknown"
                classification_confidence = 0.0
        else:
            if simple_mode:
                print(f"[INFO] Simple mode - skipping classification for: {filename}")
            else:
                print(f"[INFO] Classification disabled, skipping for: {filename}")
            primary_category = "unknown"
            classification_confidence = 0.0
        
        #step 4 database insertion with caption metadata
        try:
            print(f"[DEBUG] Inserting enhanced metadata into database: {filename}")
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            
            c.execute('SELECT COUNT(*) FROM images WHERE filename = ?', (filename,))
            exists = c.fetchone()[0]
            
            if exists > 0:
                print(f"[WARNING] Image {filename} already exists in database, skipping insert")
            else:
                #insertion with BLIP caption and CLIP classification data
                import json
                tags_json = json.dumps(classification_tags) if classification_tags else "[]"
                
                c.execute('''
                    INSERT INTO images (
                        filename, filepath, embedding_path, 
                        auto_caption, caption_confidence, 
                        primary_category, classification_tags, classification_confidence,
                        processing_status, resnet_embedding_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    filename, processed_path, embedding_path,
                    auto_caption, caption_confidence,
                    primary_category, tags_json, classification_confidence,
                    'completed', embedding_path  #resnet_embedding_path same as embedding_path for now
                ))
                conn.commit()
                print(f"[DEBUG] Successfully inserted {filename} with auto-caption into database")
            
            conn.close()
            
        except Exception as db_error:
            print(f"[ERROR] Database insertion failed for {filename}: {db_error}")
            if 'conn' in locals():
                conn.close()
            #continue processing - don't fail the upload
        
        #step 4.5 analyze colours (skip in simple mode)
        #if not simple_mode:
            try:
                print(f"[INFO] analyzing colours for: {filename}")
                analyzer = get_colour_analyzer()
                
                #get the image id from database
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute('SELECT id FROM images WHERE filename = ?', (filename,))
                image_result = c.fetchone()
                conn.close()
                
                if image_result:
                    image_id = image_result[0]
                    analyzer.update_image_colours(image_id, filename, processed_path)
                else:
                    print(f"[WARNING] Could not find image {filename} in database for colour analysis")
                    
            except Exception as colour_error:
                print(f"[ERROR] colour analysis failed for {filename}: {colour_error}")
        else:
            print(f"[INFO] Simple mode - skipping colour analysis for: {filename}")
        
        #step 5 faiss index rebuilding
        rebuild_index = request.form.get('rebuild_index', 'false').lower() == 'true'
        index_rebuilt = False
        
        if rebuild_index:
            try:
                print("[INFO] Rebuilding FAISS index after batch upload...")
                print("[INFO] This will automatically sync any missing database records...")
                build_and_save_index()  # automatic database syncing
                index_rebuilt = True
                print("[INFO] FAISS index rebuilt successfully with auto-sync!")
            except Exception as rebuild_error:
                print(f"[ERROR] Failed to rebuild FAISS index: {rebuild_error}")
                #don't fail upload if index rebuild fails
        
        # enhanced response with caption and classification data
        message = 'Upload, resize, and feature extraction successful'
        if not simple_mode:
            message += ', caption generation, and classification successful'
        else:
            message += ' (simple mode - AI processing skipped for faster upload)'
        
        response_data = {
            'message': message,
            'simple_mode': simple_mode,
            'resized_path': processed_path,
            'embedding_path': embedding_path,
            'auto_caption': auto_caption,
            'caption_confidence': caption_confidence,
            'primary_category': primary_category,
            'classification_confidence': classification_confidence,
            'tags': classification_tags[:5] if classification_tags else []  #top 5 tags in response
        }
        
        if rebuild_index:
            response_data['index_rebuilt'] = index_rebuilt
            if index_rebuilt:
                response_data['message'] += ' and FAISS index rebuilt with auto-sync'
            else:
                response_data['message'] += ' but FAISS index rebuild failed'
        
        return jsonify(response_data)
        
    except Exception as e:
        #error handling with cleanup
        print(f"[ERROR] Upload processing failed for {filename}: {str(e)}")
        print(f"[DEBUG] raw_path: {raw_path}")
        print(f"[DEBUG] processed_path: {processed_path}")
        print(f"[DEBUG] embedding_path: {embedding_path}")
        return jsonify({'error': str(e)}), 500

@api_bp.route('/batch/process', methods=['POST'])
def batch_process_ai():
    #process ai features for images that haven't been processed yet
    try:
        data = request.get_json() or {}
        features = data.get('features', ['captions', 'classifications', 'colors'])  #default to captions and classifications only
        limit = data.get('limit', 50)  #process in batches
        force = data.get('force', False)  #reprocess existing data
        
        #reset cancellation flag when starting
        global cancellation_flags
        cancellation_flags['batch_processing'] = False
        
        results = {
            'processed': 0,
            'skipped': 0,
            'errors': 0,
            'cancelled': False,
            'features_processed': []
        }
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        #process captions
        if 'captions' in features:
            if force:
                c.execute('SELECT id, filename, filepath FROM images WHERE processing_status = "completed" LIMIT ?', (limit,))
            else:
                c.execute('SELECT id, filename, filepath FROM images WHERE processing_status = "completed" AND (auto_caption IS NULL OR auto_caption = "") LIMIT ?', (limit,))
            
            caption_images = c.fetchall()
            
            for image_id, filename, processed_path in caption_images:
                #check for cancellation before processing each item
                if cancellation_flags['batch_processing']:
                    print(f"[INFO] Caption processing cancelled by user")
                    results['cancelled'] = True
                    break
                
                try:
                    if ENABLE_CAPTIONING:
                        #construct absolute path - processed_path is relative to code directory
                        if os.path.isabs(processed_path):
                            abs_path = processed_path
                        else:
                            abs_path = os.path.join(BASE_DIR, processed_path)
                        caption = caption_image(abs_path)
                        
                        c.execute('UPDATE images SET auto_caption = ?, last_updated = datetime("now") WHERE id = ?', 
                                (caption, image_id))
                        results['processed'] += 1
                        print(f"[INFO] Generated caption for {filename}: {caption}")
                    else:
                        results['skipped'] += 1
                except Exception as e:
                    print(f"[ERROR] Caption generation failed for {filename}: {e}")
                    results['errors'] += 1
            
            results['features_processed'].append('captions')
        
        #process classifications
        if 'classifications' in features:
            if force:
                c.execute('SELECT id, filename, filepath FROM images WHERE processing_status = "completed" LIMIT ?', (limit,))
            else:
                c.execute('SELECT id, filename, filepath FROM images WHERE processing_status = "completed" AND (primary_category IS NULL OR primary_category = "unknown") LIMIT ?', (limit,))
            
            classify_images = c.fetchall()
            
            for image_id, filename, processed_path in classify_images:
                #check for cancellation before processing each item
                if cancellation_flags['batch_processing']:
                    print(f"[INFO] Classification processing cancelled by user")
                    results['cancelled'] = True
                    break
                
                try:
                    if ENABLE_CLASSIFICATION:
                        #construct absolute path - processed_path is relative to code directory
                        if os.path.isabs(processed_path):
                            abs_path = processed_path
                        else:
                            abs_path = os.path.join(BASE_DIR, processed_path)
                        classification_result = classify_image(abs_path, 'general', 3)
                        
                        primary_category = classification_result['primary_category']
                        classification_confidence = classification_result['confidence_score']
                        
                        #generate tags (simplified for batch processing)
                        try:
                            tags = generate_tags(abs_path, threshold=0.3)
                            classification_tags = [tag['tag'] for tag in tags[:10]]
                            tags_json = json.dumps(classification_tags)
                        except:
                            #fallback if tag generation fails
                            classification_tags = []
                            tags_json = json.dumps([])
                        
                        c.execute('''UPDATE images SET 
                                   primary_category = ?, 
                                   classification_confidence = ?, 
                                   classification_tags = ?, 
                                   last_updated = datetime("now") 
                                   WHERE id = ?''', 
                                (primary_category, classification_confidence, tags_json, image_id))
                        
                        results['processed'] += 1
                        print(f"[INFO] Generated classification for {filename}: {primary_category}")
                    else:
                        results['skipped'] += 1
                except Exception as e:
                    print(f"[ERROR] Classification failed for {filename}: {e}")
                    results['errors'] += 1
            
            results['features_processed'].append('classifications')
        
        #process colours
        if 'colors' in features:
            if force:
                c.execute('SELECT id, filename, filepath FROM images WHERE processing_status = "completed" LIMIT ?', (limit,))
            else:
                c.execute('SELECT id, filename, filepath FROM images WHERE processing_status = "completed" AND (dominant_colours IS NULL OR dominant_colours = "" OR dominant_colours = "[]") LIMIT ?', (limit,))
            
            color_images = c.fetchall()
            
            for image_id, filename, processed_path in color_images:
                #check for cancellation before processing each item
                if cancellation_flags['batch_processing']:
                    print(f"[INFO] Colour processing cancelled by user")
                    results['cancelled'] = True
                    break
                
                try:
                    #construct absolute path - processed_path is relative to code directory
                    if os.path.isabs(processed_path):
                        abs_path = processed_path
                    else:
                        abs_path = os.path.join(BASE_DIR, processed_path)
                    analyzer = get_colour_analyzer()
                    analyzer.update_image_colours(image_id, filename, abs_path)
                    results['processed'] += 1
                    print(f"[INFO] Generated colour analysis for {filename}")
                except Exception as e:
                    print(f"[ERROR] Colour analysis failed for {filename}: {e}")
                    results['errors'] += 1
            
            results['features_processed'].append('colors')
        
        conn.commit()
        conn.close()
        
        #create appropriate message based on results
        if results['cancelled']:
            message = f'Batch processing cancelled by user'
        elif results['processed'] > 0:
            message = f'Batch processing completed successfully'
        else:
            message = f'No items needed processing'
        
        return jsonify({
            'success': True,
            'message': message,
            'results': results
        })
        
    except Exception as e:
        print(f"[ERROR] Batch processing failed: {e}")
        return jsonify({'error': f'Batch processing failed: {str(e)}'}), 500

@api_bp.route('/batch/test', methods=['GET'])
def batch_test():
    #simple test endpoint to verify API is working
    return jsonify({
        'status': 'success',
        'message': 'Batch API is working',
        'timestamp': time.time()
    })

@api_bp.route('/batch/cancel', methods=['POST'])
def cancel_batch_processing():
    #cancel ongoing batch processing
    try:
        data = request.get_json() or {}
        process_type = data.get('process_type', 'batch_processing')
        
        if process_type in cancellation_flags:
            cancellation_flags[process_type] = True
            print(f"[INFO] Cancellation requested for: {process_type}")
            return jsonify({
                'success': True,
                'message': f'Cancellation requested for {process_type}. Will stop after current item completes.',
                'process_type': process_type
            })
        else:
            return jsonify({
                'success': False,
                'error': f'Unknown process type: {process_type}'
            }), 400
    except Exception as e:
        print(f"[ERROR] Cancel request failed: {e}")
        return jsonify({'error': f'Cancel request failed: {str(e)}'}), 500

@api_bp.route('/batch/reset-flags', methods=['POST'])
def reset_cancellation_flags():
    #reset all cancellation flags (used when starting new processes)
    try:
        global cancellation_flags
        for key in cancellation_flags:
            cancellation_flags[key] = False
        
        print("[INFO] All cancellation flags reset")
        return jsonify({
            'success': True,
            'message': 'All cancellation flags reset'
        })
    except Exception as e:
        print(f"[ERROR] Flag reset failed: {e}")
        return jsonify({'error': f'Flag reset failed: {str(e)}'}), 500

@api_bp.route('/batch/status', methods=['GET'])
def batch_processing_status():
    #get status of ai processing for all images
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        #total images
        c.execute('SELECT COUNT(*) FROM images WHERE processing_status = "completed"')
        total_images = c.fetchone()[0]
        
        #images with captions
        c.execute('SELECT COUNT(*) FROM images WHERE auto_caption IS NOT NULL AND auto_caption != ""')
        captioned = c.fetchone()[0]
        
        #images with classifications
        c.execute('SELECT COUNT(*) FROM images WHERE primary_category IS NOT NULL AND primary_category != "unknown"')
        classified = c.fetchone()[0]
        
        #images with colour analysis
        c.execute('SELECT COUNT(*) FROM images WHERE dominant_colours IS NOT NULL AND dominant_colours != "" AND dominant_colours != "[]"')
        colored = c.fetchone()[0]
        
        conn.close()
        
        return jsonify({
            'total_images': total_images,
            'captions': {
                'processed': captioned,
                'remaining': total_images - captioned,
                'percentage': (captioned / total_images * 100) if total_images > 0 else 0
            },
            'classifications': {
                'processed': classified,
                'remaining': total_images - classified,
                'percentage': (classified / total_images * 100) if total_images > 0 else 0
            },
            'colors': {
                'processed': colored,
                'remaining': total_images - colored,
                'percentage': (colored / total_images * 100) if total_images > 0 else 0
            }
        })
        
    except Exception as e:
        print(f"[ERROR] Status check failed: {e}")
        return jsonify({'error': f'Status check failed: {str(e)}'}), 500

@api_bp.route('/caption', methods=['POST'])
def caption_endpoint():
    #generate captions for uploaded images without full processing
    #regenerate captions with different prompts
    #batch caption generation for existing images
    try:
        #handle different input methods
        image_path = None
        image_id = None
        
        #method 1 upload new image for captioning
        if 'image' in request.files:
            file = request.files['image']
            filename = secure_filename(file.filename)
            
            #save to temporary location
            temp_path = os.path.join(UPLOAD_FOLDER, f"temp_caption_{filename}")
            file.save(temp_path)
            image_path = temp_path
            
        #method 2 use existing image by database ID
        elif 'image_id' in request.form:
            image_id = int(request.form['image_id'])
            
            #get image path from database
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute('SELECT filepath FROM images WHERE id = ?', (image_id,))
            result = c.fetchone()
            conn.close()
            
            if not result:
                return jsonify({'error': f'Image with ID {image_id} not found'}), 404
            
            image_path = result[0]
            
        else:
            return jsonify({'error': 'Either image file or image_id must be provided'}), 400
        
        #get optional parameters
        prompt = request.form.get('prompt', None)
        max_length = int(request.form.get('max_length', 50))
        
        #generate caption
        print(f"[INFO] Generating caption for image: {image_path}")
        print(f"[INFO] Prompt: {prompt if prompt else 'None (unconditional)'}")
        
        caption = caption_image(image_path, prompt, max_length)
        
        #update database if this was for an existing image
        if image_id:
            update_caption_metadata(image_id, caption, confidence=0.85)
            print(f"[INFO] Updated database record {image_id} with new caption")
        
        #clean up temporary file if created
        if 'image' in request.files and os.path.exists(image_path):
            os.remove(image_path)
        
        response_data = {
            'caption': caption,
            'prompt': prompt,
            'max_length': max_length,
            'image_id': image_id,
            'message': 'Caption generated successfully'
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] Caption generation failed: {str(e)}")
        return jsonify({'error': f'Caption generation failed: {str(e)}'}), 500

@api_bp.route('/caption/batch', methods=['POST'])
def batch_caption_endpoint():
    #batch caption generation for multiple existing images.
    try:
        regenerate = request.form.get('regenerate', 'false').lower() == 'true'
        prompt = request.form.get('prompt', None)
        limit = int(request.form.get('limit', 10))
        
        #get images that need captions
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        if regenerate:
            #regenerate captions for all images
            c.execute('''
                SELECT id, filepath, filename 
                FROM images 
                WHERE filepath IS NOT NULL 
                ORDER BY created_at DESC 
                LIMIT ?
            ''', (limit,))
        else:
            # only process images without captions
            c.execute('''
                SELECT id, filepath, filename 
                FROM images 
                WHERE (auto_caption IS NULL OR auto_caption = "") 
                  AND filepath IS NOT NULL 
                ORDER BY created_at DESC 
                LIMIT ?
            ''', (limit,))
        
        images_to_process = c.fetchall()
        conn.close()
        
        if not images_to_process:
            return jsonify({
                'message': 'No images found that need captioning',
                'processed': 0,
                'total': 0
            })
        
        #process each image
        results = []
        successful = 0
        failed = 0
        
        print(f"[INFO] Starting batch caption generation for {len(images_to_process)} images...")
        
        #reset cancellation flag when starting
        global cancellation_flags
        cancellation_flags['batch_captions'] = False
        
        for i, (img_id, filepath, filename) in enumerate(images_to_process, 1):
            #check for cancellation before processing each item
            if cancellation_flags['batch_captions']:
                print(f"[INFO] Batch caption generation cancelled by user")
                break
            try:
                print(f"[INFO] [{i}/{len(images_to_process)}] Processing {filename}...")
                
                #update status to processing
                update_processing_status(img_id, 'processing')
                
                #generate caption
                caption = caption_image(filepath, prompt)
                
                #update database with caption
                update_caption_metadata(img_id, caption, confidence=0.85)
                update_processing_status(img_id, 'completed')
                
                results.append({
                    'id': img_id,
                    'filename': filename,
                    'caption': caption,
                    'status': 'success'
                })
                
                successful += 1
                print(f"[INFO] [{i}/{len(images_to_process)}] Success: '{caption}'")
                
            except Exception as e:
                print(f"[ERROR] [{i}/{len(images_to_process)}] Failed to caption {filename}: {e}")
                update_processing_status(img_id, 'error')
                
                results.append({
                    'id': img_id,
                    'filename': filename,
                    'caption': None,
                    'status': 'error',
                    'error': str(e)
                })
                
                failed += 1
        
        #check if process was cancelled
        cancelled = cancellation_flags['batch_captions']
        
        response_data = {
            'message': f'Batch captioning {"cancelled" if cancelled else "completed"}: {successful} successful, {failed} failed',
            'processed': len(images_to_process),
            'successful': successful,
            'failed': failed,
            'results': results,
            'prompt': prompt,
            'cancelled': cancelled
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] Batch caption generation failed: {str(e)}")
        return jsonify({'error': f'Batch caption generation failed: {str(e)}'}), 500

@api_bp.route('/search', methods=['POST'])
def search_images():
    #enhanced image similarity search endpoint with caption display.
    #upload and preprocess query image -> xtract features and search index -> 
    #return results with metadata including auto-captions
    if 'image' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    #get parameters
    top_k = request.form.get('top_k', 5, type=int)
    if top_k <= 0 or top_k > 50:
        return jsonify({'error': 'top_k must be between 1 and 50'}), 400
    
    filename = secure_filename(file.filename)
    
    # temporary paths for query image
    query_raw_path = os.path.join(UPLOAD_FOLDER, f"query_{filename}")
    query_processed_path = os.path.join(PROCESSED_FOLDER, f"query_{os.path.splitext(filename)[0]}_resized.jpg")
    
    try:
        #dave and preprocess query image
        file.save(query_raw_path)
        resize_image(query_raw_path, query_processed_path)
        
        #dearch for similar images
        similar_images = search_similar_images(query_processed_path, top_k)
        
        #use results directly without additional database queries (for now)
        enhanced_results = []
        if similar_images:
            for result in similar_images:
                # Add placeholder metadata directly
                result['auto_caption'] = ""
                result['manual_caption'] = ""
                result['display_caption'] = ""
                result['caption_confidence'] = None
                result['category'] = None
                result['processing_status'] = 'completed'
                enhanced_results.append(result)
                print(f"[DEBUG] Added result: {result.get('filename', 'unknown')}")
        
        # clean up temporary files
        if os.path.exists(query_raw_path):
            os.remove(query_raw_path)
        if os.path.exists(query_processed_path):
            os.remove(query_processed_path)
        
        return jsonify({
            'message': f'Found {len(enhanced_results)} similar images',
            'query_filename': filename,
            'top_k': top_k,
            'similar_images': enhanced_results
        })
        
    except FileNotFoundError as e:
        # clean up on error
        if os.path.exists(query_raw_path):
            os.remove(query_raw_path)
        if os.path.exists(query_processed_path):
            os.remove(query_processed_path)
        return jsonify({'error': 'FAISS index not found. Please build the index first.'}), 500
        
    except Exception as e:
        # clean up on error
        if os.path.exists(query_raw_path):
            os.remove(query_raw_path)
        if os.path.exists(query_processed_path):
            os.remove(query_processed_path)
        print(f"[ERROR] Search failed: {str(e)}")
        return jsonify({'error': f'Search failed: {str(e)}'}), 500

@api_bp.route('/classify', methods=['POST'])
def classify_endpoint():
    #generate classification for uploaded or existing images
    try:
        #handle different input methods
        image_path = None
        image_id = None
        
        #method 1 upload new image for classification
        if 'image' in request.files:
            file = request.files['image']
            filename = secure_filename(file.filename)
            
            #save to temporary location
            temp_path = os.path.join(UPLOAD_FOLDER, f"temp_classify_{filename}")
            file.save(temp_path)
            image_path = temp_path
            
        #method 2 use existing image by database id
        elif 'image_id' in request.form:
            image_id = int(request.form['image_id'])
            
            #get image path from database
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute('SELECT filepath FROM images WHERE id = ?', (image_id,))
            result = c.fetchone()
            conn.close()
            
            if not result:
                return jsonify({'error': f'Image with ID {image_id} not found'}), 404
            
            image_path = result[0]
            
        else:
            return jsonify({'error': 'Either image file or image_id must be provided'}), 400
        
        #get optional parameters
        category_set = request.form.get('category_set', 'general')
        top_k = int(request.form.get('top_k', 3))
        generate_image_tags = request.form.get('generate_tags', 'true').lower() == 'true'
        
        #classify image
        print(f"[INFO] classifying image: {image_path}")
        print(f"[INFO] category set: {category_set}, top_k: {top_k}")
        
        classification_result = classify_image(image_path, category_set, top_k)
        
        #generate tags if requested
        tags = []
        if generate_image_tags:
            try:
                print(f"[INFO] generating tags for: {image_path}")
                tags = generate_tags(image_path)
            except Exception as tag_error:
                print(f"[WARNING] tag generation failed: {tag_error}")
        
        #generate image URL for display before cleanup
        image_url = None
        if 'image' in request.files:
            # For uploaded files, we need to save them to processed folder for display
            filename = secure_filename(request.files['image'].filename)
            processed_filename = f"{os.path.splitext(filename)[0]}_resized.jpg"
            processed_path = os.path.join(PROCESSED_FOLDER, processed_filename)
            
            #resize and save the uploaded image for display
            from models.preprocess import resize_image
            resize_image(image_path, processed_path)  # Use image_path before it's deleted
            image_url = f"http://localhost:5000/static/processed/{processed_filename}"
        elif image_id:
            #for existing images, use the existing processed image
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute('SELECT filename FROM images WHERE id = ?', (image_id,))
            result = c.fetchone()
            conn.close()
            if result:
                filename = result[0]
                image_url = f"http://localhost:5000/static/processed/{os.path.splitext(filename)[0]}_resized.jpg"
        
        #update database if this was for an existing image
        if image_id:
            tag_list = [tag['tag'] for tag in tags]
            update_classification_metadata(
                image_id, 
                classification_result['primary_category'],
                tag_list,
                classification_result['confidence_score']
            )
            print(f"[INFO] updated database record {image_id} with classification")
        
        #clean up temporary file if created
        if 'image' in request.files and os.path.exists(image_path):
            os.remove(image_path)

        response_data = {
            'primary_category': classification_result['primary_category'],
            'classifications': classification_result['classifications'],
            'confidence_score': classification_result['confidence_score'],
            'tags': tags,
            'category_set': category_set,
            'image_id': image_id,
            'image_url': image_url,
            'message': 'classification completed successfully'
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] classification failed: {str(e)}")
        return jsonify({'error': f'classification failed: {str(e)}'}), 500

@api_bp.route('/classify/batch', methods=['POST'])
def batch_classify_endpoint():
    #batch classification for multiple existing images
    try:
        regenerate = request.form.get('regenerate', 'false').lower() == 'true'
        category_set = request.form.get('category_set', 'general')
        limit = int(request.form.get('limit', 10))
        generate_image_tags = request.form.get('generate_tags', 'true').lower() == 'true'
        
        #get images that need classification
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        if regenerate:
            #regenerate classifications for all images
            c.execute('''
                SELECT id, filepath, filename 
                FROM images 
                WHERE filepath IS NOT NULL 
                ORDER BY created_at DESC 
                LIMIT ?
            ''', (limit,))
        else:
            #only process images without classification
            c.execute('''
                SELECT id, filepath, filename 
                FROM images 
                WHERE (primary_category IS NULL OR primary_category = "") 
                  AND filepath IS NOT NULL 
                ORDER BY created_at DESC 
                LIMIT ?
            ''', (limit,))
        
        images_to_process = c.fetchall()
        conn.close()
        
        if not images_to_process:
            return jsonify({
                'message': 'no images found that need classification',
                'processed': 0,
                'total': 0
            })
        
        #process each image
        results = []
        successful = 0
        failed = 0
        
        print(f"[INFO] starting batch classification for {len(images_to_process)} images...")
        
        #reset cancellation flag when starting
        global cancellation_flags
        cancellation_flags['batch_classifications'] = False
        
        for i, (img_id, filepath, filename) in enumerate(images_to_process, 1):
            # check for cancellation before processing each item
            if cancellation_flags['batch_classifications']:
                print(f"[INFO] Batch classification cancelled by user")
                break
            try:
                print(f"[INFO] [{i}/{len(images_to_process)}] processing {filename}...")
                
                #update status to processing
                update_processing_status(img_id, 'processing')
                
                #classify image
                classification_result = classify_image(filepath, category_set)
                
                #generate tags if requested
                tags = []
                if generate_image_tags:
                    try:
                        tags = generate_tags(filepath)
                    except Exception as tag_error:
                        print(f"[WARNING] tag generation failed for {filename}: {tag_error}")
                
                #update database with classification
                tag_list = [tag['tag'] for tag in tags]
                update_classification_metadata(
                    img_id, 
                    classification_result['primary_category'],
                    tag_list,
                    classification_result['confidence_score']
                )
                update_processing_status(img_id, 'completed')
                
                #generate image URL for frontend display
                image_url = f"http://localhost:5000/static/processed/{os.path.splitext(filename)[0]}_resized.jpg"
                
                results.append({
                    'id': img_id,
                    'filename': filename,
                    'primary_category': classification_result['primary_category'],
                    'confidence': classification_result['confidence_score'],
                    'tags': [tag['tag'] for tag in tags[:5]],  #top 5 tags
                    'status': 'success',
                    'image_url': image_url
                })
                
                successful += 1
                print(f"[INFO] [{i}/{len(images_to_process)}] success: {classification_result['primary_category']}")
                
            except Exception as e:
                print(f"[ERROR] [{i}/{len(images_to_process)}] failed to classify {filename}: {e}")
                update_processing_status(img_id, 'error')
                
                results.append({
                    'id': img_id,
                    'filename': filename,
                    'primary_category': None,
                    'confidence': 0.0,
                    'tags': [],
                    'status': 'error',
                    'error': str(e)
                })
                
                failed += 1
        
        #check if process was cancelled
        cancelled = cancellation_flags['batch_classifications']
        
        response_data = {
            'message': f'batch classification {"cancelled" if cancelled else "completed"}: {successful} successful, {failed} failed',
            'processed': len(images_to_process),
            'successful': successful,
            'failed': failed,
            'results': results,
            'category_set': category_set,
            'cancelled': cancelled
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] batch classification failed: {str(e)}")
        return jsonify({'error': f'batch classification failed: {str(e)}'}), 500

@api_bp.route('/categories', methods=['GET'])
def get_categories():
    #get available classification categories and stats
    try:
        #get available category sets from classifier
        classifier = get_classifier()
        available_categories = classifier.get_available_categories()
        
        #get classification statistics from database
        stats = get_classification_stats()
        
        response_data = {
            'available_categories': available_categories,
            'database_stats': stats,
            'message': 'categories retrieved successfully'
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] failed to get categories: {str(e)}")
        return jsonify({'error': f'failed to get categories: {str(e)}'}), 500

@api_bp.route('/search/category', methods=['GET'])
def search_by_category():
    #search images by category
    try:
        category = request.args.get('category')
        limit = int(request.args.get('limit', 20))
        
        if not category:
            return jsonify({'error': 'category parameter is required'}), 400
        
        print(f"[INFO] searching images by category: {category}")
        
        #get images from database
        images = get_images_by_category(category, limit)
        
        #format results
        results = []
        for img_id, filename, filepath, primary_category, confidence, caption in images:
            #construct image url
            processed_filename = filename.replace('.jpg', '_resized.jpg').replace('.png', '_resized.jpg')
            image_url = f"http://localhost:5000/static/processed/{processed_filename}"
            
            results.append({
                'id': img_id,
                'filename': filename,
                'filepath': filepath,
                'primary_category': primary_category,
                'classification_confidence': confidence,
                'caption': caption or "",
                'image_url': image_url
            })
        
        response_data = {
            'category': category,
            'results': results,
            'count': len(results),
            'message': f'found {len(results)} images in category "{category}"'
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] category search failed: {str(e)}")
        return jsonify({'error': f'category search failed: {str(e)}'}), 500

@api_bp.route('/search/tags', methods=['GET'])
def search_by_tags_endpoint():
    #search images by tags
    try:
        tags = request.args.get('tags')
        limit = int(request.args.get('limit', 20))
        
        if not tags:
            return jsonify({'error': 'tags parameter is required'}), 400
        
        #split tags by comma
        search_terms = [tag.strip() for tag in tags.split(',')]
        
        print(f"[INFO] searching images by tags: {search_terms}")
        
        #get images from database
        images = search_by_tags(search_terms, limit)
        
        #format results
        results = []
        for img_id, filename, filepath, primary_category, classification_tags, caption in images:
            #construct image url
            processed_filename = filename.replace('.jpg', '_resized.jpg').replace('.png', '_resized.jpg')
            image_url = f"http://localhost:5000/static/processed/{processed_filename}"
            
            #parse tags json
            try:
                import json
                tags_list = json.loads(classification_tags) if classification_tags else []
            except:
                tags_list = []
            
            results.append({
                'id': img_id,
                'filename': filename,
                'filepath': filepath,
                'primary_category': primary_category,
                'tags': tags_list,
                'caption': caption or "",
                'image_url': image_url
            })
        
        response_data = {
            'search_terms': search_terms,
            'results': results,
            'count': len(results),
            'message': f'found {len(results)} images matching tags'
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] tag search failed: {str(e)}")
        return jsonify({'error': f'tag search failed: {str(e)}'}), 500

@api_bp.route('/sync-database', methods=['POST'])
def sync_database():
    #manually sync database with existing files
    try:
        print("[INFO] Manual database sync requested...")
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
        synced = sync_database_with_files(base_dir)
        
        if synced:
            return jsonify({
                'message': 'Database synchronized successfully',
                'status': 'success',
                'note': 'FAISS index should be rebuilt after database changes'
            })
        else:
            return jsonify({
                'message': 'Database was already in sync',
                'status': 'success'
            })   
    except Exception as e:
        print(f"[ERROR] Failed to sync database: {e}")
        return jsonify({
            'error': f'Failed to sync database: {str(e)}',
            'status': 'error'
        }), 500

@api_bp.route('/gradcam/single', methods=['POST'])
def generate_single_gradcam():
    #generate gradcam explanation for a single image
    try:
        data = request.get_json()
        if not data or 'image_path' not in data:
            return jsonify({'error': 'image_path is required'}), 400
        
        image_path = data['image_path']
        
        #xconstruct full path
        if not os.path.isabs(image_path):
            full_image_path = os.path.join(PROCESSED_FOLDER, image_path)
        else:
            full_image_path = image_path
        
        #check if image exists
        if not os.path.exists(full_image_path):
            return jsonify({'error': f'Image not found: {image_path}'}), 404
        
        #generate output path
        filename = os.path.basename(full_image_path)
        name, ext = os.path.splitext(filename)
        gradcam_filename = f"{name}_gradcam{ext}"
        gradcam_path = os.path.join(GRADCAM_FOLDER, gradcam_filename)
        
        print(f"[INFO] Generating Grad-CAM for: {full_image_path}")
        
        #generate gradcam
        result = generate_gradcam(full_image_path, save_path=gradcam_path)
        
        if 'error' in result:
            return jsonify({'error': result['error']}), 500
        
        #url for accessing the gradcam overlay
        gradcam_url = f"http://localhost:5000/static/gradcam/{gradcam_filename}"
        
        response_data = {
            'message': 'Grad-CAM generated successfully',
            'original_image': image_path,
            'gradcam_overlay_url': gradcam_url,
            'gradcam_overlay_path': gradcam_path,
            'confidence': result.get('confidence', 0.0),
            'target_layer': result.get('target_layer', 'layer4'),
            'heatmap_shape': result.get('heatmap_shape', [])
        }
        
        print(f"[INFO] Grad-CAM generated with confidence: {result.get('confidence', 0.0):.3f}")
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] Grad-CAM generation failed: {e}")
        return jsonify({'error': f'Grad-CAM generation failed: {str(e)}'}), 500

@api_bp.route('/gradcam/explain-search', methods=['POST'])
def explain_search_results():
    #gradcam explanations for similarity search results
    try:
        data = request.get_json()
        if not data or 'query_image' not in data or 'similar_images' not in data:
            return jsonify({'error': 'query_image and similar_images are required'}), 400
        
        query_image = data['query_image']
        similar_images = data['similar_images']
        max_explanations = data.get('max_explanations', 5)
        
        #limit the number of explanations to prevent overload
        similar_images = similar_images[:max_explanations]
        
        #construct full paths
        query_full_path = os.path.join(PROCESSED_FOLDER, query_image) if not os.path.isabs(query_image) else query_image
        similar_full_paths = []
        
        for img_path in similar_images:
            if not os.path.isabs(img_path):
                full_path = os.path.join(PROCESSED_FOLDER, img_path)
            else:
                full_path = img_path
            similar_full_paths.append(full_path)
        
        #check if query image exists
        if not os.path.exists(query_full_path):
            return jsonify({'error': f'Query image not found: {query_image}'}), 404
        
        print(f"[INFO] Generating similarity search explanations for query: {query_image}")
        print(f"[INFO] Explaining {len(similar_full_paths)} similar images")
        
        #create output directory for this search explanation
        import time
        timestamp = int(time.time())
        explanation_dir = os.path.join(GRADCAM_FOLDER, f"search_explanation_{timestamp}")
        
        #generate explanations
        results = explain_similarity_search(query_full_path, similar_full_paths, explanation_dir)
        
        if 'error' in results:
            return jsonify({'error': results['error']}), 500
        
        #construct URLs for all generated overlays
        explanation_urls = {}
        base_url = "http://localhost:5000/static/gradcam"
        
        for key, explanation in results['explanations'].items():
            if 'overlay_path' in explanation and explanation['overlay_path']:
                relative_path = os.path.relpath(explanation['overlay_path'], GRADCAM_FOLDER)
                explanation_urls[key] = f"{base_url}/{relative_path.replace(os.sep, '/')}"
        
        response_data = {
            'message': 'Search explanations generated successfully',
            'query_image': query_image,
            'explanation_urls': explanation_urls,
            'explanation_directory': explanation_dir,
            'explanations_generated': len(explanation_urls),
            'timestamp': timestamp
        }
        
        print(f"[INFO] Generated {len(explanation_urls)} Grad-CAM explanations")
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] Search explanation failed: {e}")
        return jsonify({'error': f'Search explanation failed: {str(e)}'}), 500

@api_bp.route('/gradcam/batch', methods=['POST'])
def generate_batch_gradcam():
    #generate gradcamn explanations for multiple images
    try:
        data = request.get_json()
        if not data or 'image_paths' not in data:
            return jsonify({'error': 'image_paths list is required'}), 400
        
        image_paths = data['image_paths']
        output_folder = data.get('output_folder', f"batch_gradcam_{int(time.time())}")
        
        if not image_paths:
            return jsonify({'error': 'At least one image path is required'}), 400
        
        #limit batch size to prevent overload
        max_batch_size = 10
        if len(image_paths) > max_batch_size:
            image_paths = image_paths[:max_batch_size]
            print(f"[WARNING] Batch size limited to {max_batch_size} images")
        
        print(f"[INFO] Generating batch Grad-CAM for {len(image_paths)} images")
        
        batch_output_dir = os.path.join(GRADCAM_FOLDER, output_folder)
        gradcam = get_gradcam()
        
        #construct full paths
        full_paths = []
        for img_path in image_paths:
            if not os.path.isabs(img_path):
                full_path = os.path.join(PROCESSED_FOLDER, img_path)
            else:
                full_path = img_path
            full_paths.append(full_path)
        
        results = gradcam.generate_multiple_cams(full_paths, batch_output_dir)
        
        #construct response with urls
        batch_results = {}
        base_url = "http://localhost:5000/static/gradcam"
        successful_count = 0
        
        for original_path, result in results.items():
            filename = os.path.basename(original_path)
            
            if 'error' not in result and 'overlay_path' in result:
                relative_path = os.path.relpath(result['overlay_path'], GRADCAM_FOLDER)
                overlay_url = f"{base_url}/{relative_path.replace(os.sep, '/')}"
                successful_count += 1
                
                batch_results[filename] = {
                    'success': True,
                    'overlay_url': overlay_url,
                    'confidence': result.get('confidence', 0.0),
                    'target_layer': result.get('target_layer', 'layer4')
                }
            else:
                batch_results[filename] = {
                    'success': False,
                    'error': result.get('error', 'Unknown error')
                }
        
        response_data = {
            'message': f'Batch Grad-CAM completed: {successful_count}/{len(image_paths)} successful',
            'output_folder': output_folder,
            'results': batch_results,
            'successful_count': successful_count,
            'total_count': len(image_paths)
        }
        
        print(f"[INFO] Batch Grad-CAM completed: {successful_count}/{len(image_paths)} successful")
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] Batch Grad-CAM failed: {e}")
        return jsonify({'error': f'Batch Grad-CAM failed: {str(e)}'}), 500

@api_bp.route('/search/text', methods=['POST'])
def search_by_text_query():
    #search for images using natural language text queries
    data = request.get_json()
    
    if not data or 'query' not in data:
        return jsonify({'error': 'No text query provided'}), 400
    
    text_query = data['query'].strip()
    top_k = data.get('top_k', 10)
    similarity_threshold = data.get('similarity_threshold', 0.1)
    
    if not text_query:
        return jsonify({'error': 'Text query cannot be empty'}), 400
    
    try:
        print(f"[INFO] Text search request: '{text_query}' (top_k={top_k})")
        
        results = search_by_text(text_query, top_k, similarity_threshold)
        
        return jsonify({
            'message': 'Text search completed successfully',
            'query': text_query,
            'results': results,
            'total_found': len(results),
            'search_type': 'text_to_image'
        })
        
    except Exception as e:
        print(f"[ERROR] Text search failed: {e}")
        return jsonify({'error': f'Text search failed: {str(e)}'}), 500

@api_bp.route('/search/caption', methods=['GET'])
def search_by_caption():
    #search images by caption text (simple text matching)
    try:
        query = request.args.get('query', '').strip()
        limit = min(int(request.args.get('limit', 20)), 100)
        
        if not query:
            return jsonify({'error': 'Query parameter is required'}), 400
        
        print(f"[INFO] Caption search request: '{query}' (limit={limit})")
        
        #search in database for captions containing the query
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        c.execute('''
            SELECT filename, filepath, auto_caption, manual_caption, 
                   caption_confidence, primary_category, classification_tags
            FROM images 
            WHERE (auto_caption LIKE ? OR manual_caption LIKE ?)
            AND processing_status = 'completed'
            ORDER BY caption_confidence DESC
            LIMIT ?
        ''', (f'%{query}%', f'%{query}%', limit))
        
        rows = c.fetchall()
        conn.close()
        
        results = []
        for row in rows:
            filename, filepath, auto_caption, manual_caption, conf, category, tags = row
            
            #use manual caption if available, otherwise auto caption
            display_caption = manual_caption if manual_caption else auto_caption
            
            #generate web-accessible url - ensure proper filename format
            if filename.endswith('_resized.jpg'):
                web_filename = filename
            else:
                #convert to resized filename if needed
                base_name = os.path.splitext(filename)[0]
                web_filename = f"{base_name}_resized.jpg"
            
            image_url = f"http://localhost:5000/static/processed/{web_filename}"
            
            #debug logging
            processed_file_path = os.path.join(PROCESSED_FOLDER, web_filename)
            file_exists = os.path.exists(processed_file_path)
            print(f"[DEBUG] Caption search result: {filename} -> {web_filename} (exists: {file_exists})")
            
            results.append({
                'filename': filename,
                'image_url': image_url,
                'caption': display_caption,
                'caption_confidence': conf,
                'primary_category': category,
                'tags': tags,
                'match_type': 'caption'
            })
        
        return jsonify({
            'message': f'Found {len(results)} images matching caption: "{query}"',
            'query': query,
            'results': results,
            'total_found': len(results),
            'search_type': 'caption_search'
        })
        
    except Exception as e:
        print(f"[ERROR] Caption search failed: {e}")
        return jsonify({'error': f'Caption search failed: {str(e)}'}), 500

@api_bp.route('/search/colour', methods=['POST'])
def search_by_colour():
    #Search images by dominant colour
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'JSON body required'}), 400
        
        colour_hex = data.get('colour', '').strip()
        similarity_threshold = float(data.get('similarity_threshold', 0.3))
        top_k = int(data.get('top_k', 20))
        
        if not colour_hex:
            return jsonify({'error': 'Colour hex code is required'}), 400
        
        print(f"[INFO] Colour search request: {colour_hex} (threshold={similarity_threshold}, top_k={top_k})")
        
        #use colour analyser to search
        from models.colour_analysis import search_by_colour
        
        results = search_by_colour(colour_hex, similarity_threshold, top_k)
        
        #format results for frontend
        formatted_results = []
        for result in results:
            #handle filename format for web url
            filename = result['filename']
            if not filename.endswith('_resized.jpg'):
                base_name = os.path.splitext(filename)[0]
                web_filename = f"{base_name}_resized.jpg"
            else:
                web_filename = filename
            
            formatted_results.append({
                'filename': filename,
                'image_url': f"http://localhost:5000/static/processed/{web_filename}",
                'similarity': result['colour_similarity'],  # Fixed key name
                'dominant_colours': result.get('all_colours', []),
                'colour_palette': result.get('matching_colour', {}),
                'match_type': 'colour'
            })
        
        return jsonify({
            'message': f'Found {len(formatted_results)} images with similar colours to {colour_hex}',
            'colour': colour_hex,
            'results': formatted_results,
            'total_found': len(formatted_results),
            'search_type': 'colour_search'
        })
        
    except Exception as e:
        print(f"[ERROR] Colour search failed: {e}")
        return jsonify({'error': f'Colour search failed: {str(e)}'}), 500

@api_bp.route('/colours/statistics', methods=['GET'])
def get_colour_statistics():
    #get colour statistics for all images
    try:
        from models.colour_analysis import get_colour_statistics
        
        stats = get_colour_statistics()
        return jsonify(stats)
    except Exception as e:
        print(f"[ERROR] Failed to get colour statistics: {e}")
        return jsonify({'error': f'Failed to get colour statistics: {str(e)}'}), 500

@api_bp.route('/colours/batch', methods=['POST'])
def batch_analyze_colours_endpoint():
    #batch analyse colours for all images
    try:
        data = request.get_json() or {}
        force_reanalyze = data.get('force_reanalyze', False)
        
        print(f"[INFO] Starting batch colour analysis (force_reanalyze={force_reanalyze})...")
        
        from models.colour_analysis import batch_analyze_colours
        result = batch_analyze_colours(force_reanalyze)
        
        return jsonify({
            'message': 'Batch colour analysis completed successfully',
            'processed_count': result.get('processed_count', 0),
            'skipped_count': result.get('skipped_count', 0),
            'total_images': result.get('total_images', 0)
        })
        
    except Exception as e:
        print(f"[ERROR] Batch colour analysis failed: {e}")
        return jsonify({'error': f'Batch colour analysis failed: {str(e)}'}), 500

@api_bp.route('/gallery', methods=['GET'])
def get_gallery():
    #get all images for gallery view with pagination
    try:
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        sort_by = request.args.get('sort_by', 'created_at')  # created_at, filename, caption_confidence
        order = request.args.get('order', 'desc')  # asc, desc
        
        # Validate parameters
        per_page = min(per_page, 100)  # Max 100 images per page
        if sort_by not in ['created_at', 'filename', 'caption_confidence', 'id']:
            sort_by = 'created_at'
        if order not in ['asc', 'desc']:
            order = 'desc'
            
        offset = (page - 1) * per_page
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        #get total count
        c.execute('SELECT COUNT(*) FROM images WHERE processing_status = "completed"')
        total_images = c.fetchone()[0]
        
        #get images with pagination
        query = f'''
            SELECT id, filename, filepath, auto_caption, manual_caption, 
                   caption_confidence, primary_category, created_at
            FROM images 
            WHERE processing_status = "completed"
            ORDER BY {sort_by} {order.upper()}
            LIMIT ? OFFSET ?
        '''
        
        c.execute(query, (per_page, offset))
        images = c.fetchall()
        conn.close()
        
        #format results
        gallery_images = []
        for img in images:
            img_id, filename, filepath, auto_caption, manual_caption, conf, category, created = img
            
            #use manual caption if available, otherwise auto caption
            display_caption = manual_caption if manual_caption else auto_caption
            
            #generate web-accessible url
            if filename.endswith('_resized.jpg'):
                web_filename = filename
            else:
                base_name = os.path.splitext(filename)[0]
                web_filename = f"{base_name}_resized.jpg"
            
            gallery_images.append({
                'id': img_id,
                'filename': filename,
                'image_url': f"http://localhost:5000/static/processed/{web_filename}",
                'caption': display_caption or '',
                'caption_confidence': conf,
                'category': category,
                'created_at': created
            })
        
        #calculate pagination info
        total_pages = (total_images + per_page - 1) // per_page
        has_next = page < total_pages
        has_prev = page > 1
        
        return jsonify({
            'images': gallery_images,
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total_images': total_images,
                'total_pages': total_pages,
                'has_next': has_next,
                'has_prev': has_prev
            },
            'sort_by': sort_by,
            'order': order
        })
        
    except Exception as e:
        print(f"[ERROR] Gallery failed: {e}")
        return jsonify({'error': f'Gallery failed: {str(e)}'}), 500

@api_bp.route('/stats', methods=['GET'])
def get_system_stats():
    #get system statistics for dashboard
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        #get the correct path, go up 3 levels from backend/api/routes.py to reach the code/ directory
        # routes.py -> api/ -> backend/ -> code/
        code_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        
        #total indexed images (count of embedding files)
        embedding_dir = os.path.join(code_dir, 'data', 'faiss_index')
        total_indexed = 0
        if os.path.exists(embedding_dir):
            embedding_files = [f for f in os.listdir(embedding_dir) if f.endswith('.npy')]
            total_indexed = len(embedding_files)
        
        #data folder size calculation
        data_folder = os.path.join(code_dir, 'data')
        data_folder_size_mb = 0.0
        if os.path.exists(data_folder):
            for dirpath, dirnames, filenames in os.walk(data_folder):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    try:
                        data_folder_size_mb += os.path.getsize(filepath)
                    except (OSError, IOError):
                        continue
            data_folder_size_mb = round(data_folder_size_mb / (1024 * 1024), 2)
        
        #faiss index size
        index_path = os.path.join(data_folder, 'faiss_index')
        index_size_mb = 0.0
        if os.path.exists(index_path):
            index_size_mb = round(os.path.getsize(index_path) / (1024 * 1024), 2)
        
        #images with captions
        c.execute('SELECT COUNT(*) FROM images WHERE auto_caption IS NOT NULL AND auto_caption != ""')
        captioned_images = c.fetchone()[0]
        
        #images with classifications
        c.execute('SELECT COUNT(*) FROM images WHERE primary_category IS NOT NULL AND primary_category != "unknown"')
        classified_images = c.fetchone()[0]
        
        #feature dimensions (ResNet50 = 2048)
        feature_dimensions = 2048
        
        #get total images for percentage calculations
        c.execute('SELECT COUNT(*) FROM images WHERE processing_status = "completed"')
        total_completed_images = c.fetchone()[0]
        
        #get colour analysis stats
        c.execute('SELECT COUNT(*) FROM images WHERE dominant_colours IS NOT NULL AND dominant_colours != "" AND dominant_colours != "[]"')
        color_analyzed_images = c.fetchone()[0]
        
        conn.close()
        
        #get clip embeddings stats
        clip_dir = os.path.join(code_dir, 'data', 'clip_embeddings')
        clip_embeddings_count = 0
        if os.path.exists(clip_dir):
            clip_files = [f for f in os.listdir(clip_dir) if f.endswith('.npy')]
            clip_embeddings_count = len(clip_files)
        
        #calculate percentages
        caption_percentage = (captioned_images / total_completed_images * 100) if total_completed_images > 0 else 0
        classification_percentage = (classified_images / total_completed_images * 100) if total_completed_images > 0 else 0
        color_percentage = (color_analyzed_images / total_completed_images * 100) if total_completed_images > 0 else 0
        clip_percentage = (clip_embeddings_count / total_completed_images * 100) if total_completed_images > 0 else 0
        
        response_data = {
            'total_indexed': total_indexed,
            'data_folder_size_mb': data_folder_size_mb,
            'index_size_mb': index_size_mb,
            'captioned_images': captioned_images,
            'classified_images': classified_images,
            'color_analyzed_images': color_analyzed_images,
            'clip_embeddings_count': clip_embeddings_count,
            'total_completed_images': total_completed_images,
            'feature_dimensions': feature_dimensions,
            'processing_stats': {
                'captions': {
                    'count': captioned_images,
                    'total': total_completed_images,
                    'percentage': round(caption_percentage, 1)
                },
                'classifications': {
                    'count': classified_images,
                    'total': total_completed_images,
                    'percentage': round(classification_percentage, 1)
                },
                'color_analysis': {
                    'count': color_analyzed_images,
                    'total': total_completed_images,
                    'percentage': round(color_percentage, 1)
                },
                'clip_embeddings': {
                    'count': clip_embeddings_count,
                    'total': total_completed_images,
                    'percentage': round(clip_percentage, 1)
                }
            }
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"[ERROR] Stats failed: {e}")
        return jsonify({'error': f'Stats failed: {str(e)}'}), 500

@api_bp.route('/search/text/advanced', methods=['POST'])
def advanced_text_search():
    #advanced text search with filtering options
    data = request.get_json()
    
    if not data or 'query' not in data:
        return jsonify({'error': 'No text query provided'}), 400
    
    text_query = data['query'].strip()
    top_k = data.get('top_k', 10)
    category_filter = data.get('category_filter')
    confidence_threshold = data.get('confidence_threshold', 0.1)
    
    if not text_query:
        return jsonify({'error': 'Text query cannot be empty'}), 400
    
    try:
        print(f"[INFO] Advanced text search: '{text_query}' (category={category_filter})")
        
        searcher = get_text_searcher()
        result = searcher.search_by_text_with_filters(
            text_query, top_k, category_filter, confidence_threshold
        )
        
        return jsonify({
            'message': 'Advanced text search completed successfully',
            **result
        })
        
    except Exception as e:
        print(f"[ERROR] Advanced text search failed: {e}")
        return jsonify({'error': f'Advanced text search failed: {str(e)}'}), 500

@api_bp.route('/search/text/suggestions', methods=['GET'])
def get_text_search_suggestions():
    #get search suggestions for text queries
    partial_query = request.args.get('q', '').strip()
    
    if not partial_query:
        return jsonify({'suggestions': []})
    
    try:
        searcher = get_text_searcher()
        suggestions = searcher.get_text_search_suggestions(partial_query)
        
        return jsonify({
            'suggestions': suggestions,
            'query': partial_query
        })
        
    except Exception as e:
        print(f"[ERROR] Text search suggestions failed: {e}")
        return jsonify({'error': f'Failed to get suggestions: {str(e)}'}), 500

@api_bp.route('/embeddings/clip/generate', methods=['POST'])
def generate_clip_embeddings_endpoint():
    #generate clip embeddings for all processed images
    if not ENABLE_CLIP_SEARCH:
        return jsonify({'error': 'CLIP search is disabled in configuration'}), 400
        
    data = request.get_json() or {}
    force_regenerate = data.get('force_regenerate', False)
    
    try:
        print("[INFO] Starting CLIP embedding generation...")
        
        #check if function is available
        if 'generate_clip_embeddings' not in globals():
            return jsonify({'error': 'CLIP embedding generation not available - import failed'}), 500
            
        generate_clip_embeddings(force_regenerate)
        
        return jsonify({
            'message': 'CLIP embeddings generated successfully',
            'force_regenerate': force_regenerate
        })
        
    except Exception as e:
        print(f"[ERROR] CLIP embedding generation failed: {e}")
        return jsonify({'error': f'CLIP embedding generation failed: {str(e)}'}), 500

@api_bp.route('/embeddings/clip/status', methods=['GET'])
def clip_embeddings_status():
    #get status of clip embeddings
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        #count total images
        c.execute('SELECT COUNT(*) FROM images WHERE processing_status = "completed"')
        total_images = c.fetchone()[0]
        
        #count images with clip embeddings
        c.execute('SELECT COUNT(*) FROM images WHERE clip_embedding_path IS NOT NULL')
        with_clip_embeddings = c.fetchone()[0]
        
        conn.close()
        
        return jsonify({
            'total_images': total_images,
            'with_clip_embeddings': with_clip_embeddings,
            'percentage_complete': (with_clip_embeddings / total_images * 100) if total_images > 0 else 0,
            'text_search_ready': with_clip_embeddings > 0
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to get CLIP status: {str(e)}'}), 500

@api_bp.route('/colours/analyze', methods=['POST'])
def analyze_image_colours_endpoint():
    #analyze colours in an uploaded image
    data = request.get_json()
    
    if not data or 'image_path' not in data:
        return jsonify({'error': 'image_path is required'}), 400
    
    image_path = data['image_path']
    
    try:
        print(f"[INFO] Analyzing colours in: {image_path}")
        
        analyzer = get_colour_analyzer()
        colour_analysis = analyzer.analyze_image_colours(image_path)
        
        return jsonify({
            'message': 'colour analysis completed successfully',
            'image_path': image_path,
            **colour_analysis
        })
        
    except Exception as e:
        print(f"[ERROR] colour analysis failed: {e}")
        return jsonify({'error': f'colour analysis failed: {str(e)}'}), 500

@api_bp.route('/colours/palette/<filename>', methods=['GET'])
def get_image_colour_palette(filename):
    #get colour palette for a specific image
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        c.execute('''
            SELECT dominant_colours, colour_palette, colour_diversity 
            FROM images 
            WHERE filename = ?
        ''', (filename,))
        
        result = c.fetchone()
        conn.close()
        
        if not result:
            return jsonify({'error': 'image not found'}), 404
        
        colours_json, palette, diversity = result
        
        if not colours_json:
            return jsonify({'error': 'no colour data available for this image'}), 404
        
        colours = json.loads(colours_json)
        
        return jsonify({
            'filename': filename,
            'dominant_colours': colours,
            'colour_palette': palette,
            'colour_diversity': diversity
        })
        
    except Exception as e:
        print(f"[ERROR] failed to get colour palette for {filename}: {e}")
        return jsonify({'error': f'failed to get colour palette: {str(e)}'}), 500

@api_bp.route('/evaluation/precision', methods=['POST'])
def evaluate_precision():
    #evaluate precision@k for similarity search
    try:
        data = request.get_json() or {}
        sample_size = int(data.get('sample_size', 20))
        k_values = data.get('k_values', [1, 3, 5, 10])
        
        print(f"[INFO] Starting precision@k evaluation with sample_size={sample_size}")
        
        #get random sample of images for evaluation
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''
            SELECT id, filename, filepath, primary_category 
            FROM images 
            WHERE primary_category IS NOT NULL 
            ORDER BY RANDOM() 
            LIMIT ?
        ''', (sample_size,))
        
        test_images = c.fetchall()
        conn.close()
        
        if len(test_images) < sample_size:
            return jsonify({
                'error': f'Not enough classified images. Found {len(test_images)}, need {sample_size}'
            }), 400
        
        #import search function
        from models.search import search_similar_images
        
        #evaluate each test image
        precision_scores = {k: [] for k in k_values}
        evaluation_details = []
        
        for img_id, filename, filepath, true_category in test_images:
            try:
                #search for similar images
                results = search_similar_images(filepath, top_k=max(k_values))
                
                print(f"[DEBUG] Evaluating {filename} (true_category: '{true_category}')")
                print(f"[DEBUG] Found {len(results)} search results")
                
                #calculate precision@k for each k
                img_precision = {}
                for k in k_values:
                    relevant_count = 0
                    top_k_results = results[:k]
                    
                    print(f"[DEBUG] Checking top-{k} results:")
                    for i, result in enumerate(top_k_results):
                        result_category = result.get('primary_category', 'unknown')
                        match = result_category == true_category
                        print(f"[DEBUG]   {i+1}. {result.get('filename', 'N/A')} -> '{result_category}' (match: {match})")
                        if match:
                            relevant_count += 1
                    
                    precision_k = relevant_count / k if k > 0 else 0
                    precision_scores[k].append(precision_k)
                    img_precision[f'p@{k}'] = precision_k
                    print(f"[DEBUG] P@{k} = {relevant_count}/{k} = {precision_k:.2f}")
                
                print(f"[DEBUG] ---")
                
                evaluation_details.append({
                    'filename': filename,
                    'true_category': true_category,
                    'precision_scores': img_precision,
                    'top_results': len(results)
                })
                
            except Exception as e:
                print(f"[WARNING] Failed to evaluate {filename}: {e}")
                continue
        
        #calculate average precision@k
        avg_precision = {}
        for k in k_values:
            if precision_scores[k]:
                avg_precision[f'precision@{k}'] = sum(precision_scores[k]) / len(precision_scores[k])
            else:
                avg_precision[f'precision@{k}'] = 0.0
        
        return jsonify({
            'sample_size': len(evaluation_details),
            'k_values': k_values,
            'average_precision': avg_precision,
            'evaluation_details': evaluation_details[:10],  # Return first 10 for display
            'total_evaluated': len(evaluation_details),
            'message': 'Precision@k evaluation completed successfully'
        })
        
    except Exception as e:
        print(f"[ERROR] Precision evaluation failed: {e}")
        return jsonify({'error': f'Precision evaluation failed: {str(e)}'}), 500