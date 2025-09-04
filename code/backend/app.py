import os
# fix openmp conflict on Windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import os
from flask import Flask, send_from_directory
from flask_cors import CORS
from api.routes import api_bp
# from api.advanced_routes import advanced_api_bp  # Temporarily disabled

def create_app():
    app = Flask(__name__)
    CORS(app)
    app.register_blueprint(api_bp, url_prefix="/api")
    # app.register_blueprint(advanced_api_bp, url_prefix="/api")  # Temporarily disabled
    
    #serve processed images statically
    @app.route('/static/processed/<filename>')
    def serve_processed_image(filename):
        processed_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'processed'))
        return send_from_directory(processed_dir, filename)
    
    #serve raw images statically for debugging
    @app.route('/static/raw/<filename>')
    def serve_raw_image(filename):
        raw_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'raw'))
        return send_from_directory(raw_dir, filename)
    
    #serve grad-cam images statically
    @app.route('/static/gradcam/<path:filename>')
    def serve_gradcam_image(filename):
        gradcam_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'gradcam'))
        return send_from_directory(gradcam_dir, filename)
    
    return app

if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)

