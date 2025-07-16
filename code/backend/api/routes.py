import os
from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

api_bp = Blueprint("api", __name__)

UPLOAD_FOLDER = os.path.join(os.path.join(os.getcwd(), '..', 'data', 'raw'))
UPLOAD_FOLDER = os.path.abspath(UPLOAD_FOLDER)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@api_bp.route("/ping", methods=["GET"])
def ping():
    return jsonify({"message": "A"})

@api_bp.route('/upload', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['image']
    filename = secure_filename(file.filename)
    raw_path = os.path.join(UPLOAD_FOLDER, filename)
    processed_path = os.path.join(PROCESSED_FOLDER, f"{os.path.splitext(filename)[0]}_resized.jpg")
    
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(PROCESSED_FOLDER, exist_ok=True)
    file.save(raw_path)
    
    try:
        resize_image(raw_path, processed_path)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
    return jsonify({'message': 'Upload and resize successful', 'resizedpath': processed_path})
