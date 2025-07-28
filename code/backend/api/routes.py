import os
import sqlite3
import numpy as np
from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename
from models.preprocess import resize_image
from models.extract import extract_features
from models.search import search_similar_images
from models.build_faiss_index import build_and_save_index
from models.sync_database import sync_database_with_files

api_bp = Blueprint("api", __name__)

#paths - test absolute & diff configs
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_FOLDER = os.path.join(BASE_DIR, 'data', 'processed')
EMBEDDING_FOLDER = os.path.join(BASE_DIR, 'data', 'faiss_index')
DB_PATH = 'code/data/image_metadata.db'

#remove later
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs(EMBEDDING_FOLDER, exist_ok=True)

#check if server is running - remove later
@api_bp.route("/ping", methods=["GET"])
def ping():
    return jsonify({"message": "A"})

@api_bp.route('/upload', methods=['POST'])
def upload_image():
    #validate
    if 'image' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['image']
    filename = secure_filename(file.filename)

    raw_path = os.path.abspath(os.path.join(UPLOAD_FOLDER, filename))
    processed_path = os.path.abspath(os.path.join(PROCESSED_FOLDER, f"{os.path.splitext(filename)[0]}_resized.jpg"))
    embedding_path = os.path.join(EMBEDDING_FOLDER, f"{os.path.splitext(filename)[0]}.npy")

    file.save(raw_path)

    try:
        #preprocess and resize
        resize_image(raw_path, processed_path)

        #extract feature vector
        features = extract_features(processed_path)
        np.save(embedding_path, features) #save to .npy file

        #insert metadata into db
        try:
            print(f"[DEBUG] Inserting into database: {filename}")
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            
            #check if filename already exists
            c.execute('SELECT COUNT(*) FROM images WHERE filename = ?', (filename,))
            exists = c.fetchone()[0]
            
            if exists > 0:
                print(f"[WARNING] Image {filename} already exists in database, skipping insert")
            else:
                c.execute('''
                    INSERT INTO images (filename, filepath, embedding_path, caption)
                    VALUES (?, ?, ?, ?)
                ''', (filename, processed_path, embedding_path, ''))
                conn.commit()
                print(f"[DEBUG] Successfully inserted {filename} into database")
            
            conn.close()
            
        except Exception as db_error:
            print(f"[ERROR] Database insertion failed for {filename}: {db_error}")
            if 'conn' in locals():
                conn.close()
            #continue processing, don't fail the upload
        
        #check if faiss index needs rebuilding for batch uploads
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
                # don't fail  upload if index rebuild fails
        
        response_data = {
            'message': 'Upload, resize, feature extraction, and metadata storage successful',
            'resized_path': processed_path,
            'embedding_path': embedding_path
        }
        
        if rebuild_index:
            response_data['index_rebuilt'] = index_rebuilt
            if index_rebuilt:
                response_data['message'] += ' and FAISS index rebuilt with auto-sync'
            else:
                response_data['message'] += ' but FAISS index rebuild failed'
        
        return jsonify(response_data)

    except Exception as e:
        #debugging - can remove later
        print(f"[ERROR] {str(e)}")
        print(f"[DEBUG] raw_path: {raw_path}")
        print(f"[DEBUG] processed_path: {processed_path}")
        print(f"[DEBUG] embedding_path: {embedding_path}")
        return jsonify({'error': str(e)}), 500

@api_bp.route('/search', methods=['POST'])
def search_images():
    
    #search for similar images: upload > extract > search > return top-k
    
    #validate request
    if 'image' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    #get top_k parameter (default: 5)
    top_k = request.form.get('top_k', 5, type=int)
    if top_k <= 0 or top_k > 50:  # reasonable limits - expand?
        return jsonify({'error': 'top_k must be between 1 and 50'}), 400
    
    filename = secure_filename(file.filename)
    
    #create temporary paths for query image
    query_raw_path = os.path.join(UPLOAD_FOLDER, f"query_{filename}")
    query_processed_path = os.path.join(PROCESSED_FOLDER, f"query_{os.path.splitext(filename)[0]}_resized.jpg")
    
    try:
        #save uploaded query image
        file.save(query_raw_path)
        
        #preprocess query image
        resize_image(query_raw_path, query_processed_path)
        
        # search for similar images
        similar_images = search_similar_images(query_processed_path, top_k)
        
        #clean up temporary files
        if os.path.exists(query_raw_path):
            os.remove(query_raw_path)
        if os.path.exists(query_processed_path):
            os.remove(query_processed_path)
        
        return jsonify({
            'message': f'Found {len(similar_images)} similar images',
            'query_filename': filename,
            'top_k': top_k,
            'similar_images': similar_images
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