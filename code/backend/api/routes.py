import os
import sqlite3
import numpy as np
from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename
from models.preprocess import resize_image
from models.extract import extract_features
from models.search import search_similar_images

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
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''
            INSERT INTO images (filename, filepath, embedding_path, caption)
            VALUES (?, ?, ?, ?)
        ''', (filename, processed_path, embedding_path, ''))
        conn.commit()
        conn.close()
        
        return jsonify({
            'message': 'Upload, resize, feature extraction, and metadata storage successful',
            'resized_path': processed_path,
            'embedding_path': embedding_path
        })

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