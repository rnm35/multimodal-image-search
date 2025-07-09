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
    filepath = os.path.join(UPLOAD_FOLDER, secure_filename(file.filename))
    file.save(filepath)
    return jsonify({'message': 'Upload successful', 'path': filepath})
