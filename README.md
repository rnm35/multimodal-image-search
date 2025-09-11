# Project Title: Reverse Image Search System

**Student:** Manraj Sandhu  
**Email:** mss49@student.le.ac.uk

## Project Description

A comprehensive reverse image search engine built as a web application, featuring multiple AI-powered search modalities including visual similarity, text-to-image search, automatic captioning, image classification, and explainable AI visualizations. The system integrates multiple deep learning models (ResNet50, CLIP, BLIP, Grad-CAM) within a user-friendly web interface.

## Quick Start Guide

### Prerequisites
- Python 3.8 or higher
- Git

### Installation and Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd mss49
   ```

2. **Create and activate virtual environment:**
   ```bash
   # Create virtual environment
   python -m venv venv
   
   # Activate virtual environment
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   cd code
   pip install -r requirements.txt
   ```

### Running the System

The system requires two terminals to run both backend and frontend servers:

#### Terminal 1 - Backend Server
```bash
# Navigate to code directory (if not already there)
cd code

# Activate virtual environment (if not already activated)
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

# Initialize the database (first time only)
cd backend
python models/db.py

# Start the backend server
python app.py
```

The backend will start on `http://localhost:5000`

#### Terminal 2 - Frontend Server
```bash
# Navigate to frontend directory
cd code/frontend/public

# Start a simple HTTP server
# Python 3:
python -m http.server 8080

# Alternative using Node.js (if installed):
# npx serve -s . -l 8080
```

The frontend will be available at `http://localhost:8080`

### First-Time System Setup

1. **Open your browser** and navigate to `http://localhost:8080`

2. **Upload some images** using the Upload section to build your initial dataset

3. **Generate AI features** (optional but recommended):
   - Go to the Captions section and click "Generate Captions for All Images"
   - Go to the Classify section and click "Generate Classifications for All Images"
   - For text search: Click "Generate CLIP Embeddings" in the search section

4. **Start searching** Try different search modes:
   - Visual similarity: Upload an image to find similar ones
   - Text search: Type descriptions like "a photo of a sunset"
   - Category/tag filtering: Browse by automatically detected categories
   - Color search: Find images by dominant colors

### System Features

- **Visual Similarity Search**: Upload an image to find visually similar content
- **Text-to-Image Search**: Search using natural language descriptions
- **Automatic Captioning**: AI-generated descriptions using BLIP
- **Image Classification**: Category and tag detection using CLIP
- **Color Analysis**: Search by dominant colors using K-means clustering
- **Explainable AI**: Grad-CAM visualizations showing AI decision-making
- **Gallery View**: Browse all uploaded images with pagination
- **Analytics**: System performance metrics and search statistics
- **Batch Processing**: Efficient handling of large image collections

### Troubleshooting

**Backend won't start:**
- Ensure virtual environment is activated
- Check that all dependencies are installed: `pip install -r requirements.txt`
- Verify Python version: `python --version` (should be 3.8+)

**Frontend shows connection errors:**
- Ensure backend is running on `http://localhost:5000`
- Check browser console for specific error messages
- Verify no firewall blocking local connections

**AI features not working:**
- GPU memory issues: Reduce batch sizes or use CPU-only mode
- Missing models: Models download automatically on first use
- Check console output for specific error messages

**Performance issues:**
- Use GPU if available for faster AI processing
- Process images in smaller batches
- Consider reducing image sizes for faster uploads

### Advanced Configuration

**Enable/Disable AI Features:**
Edit `backend/models/ai_config.py` to control which AI models are loaded:
```python
ENABLE_CAPTIONING = True    # BLIP image captioning
ENABLE_CLASSIFICATION = True # CLIP classification
ENABLE_TEXT_SEARCH = True   # CLIP text-to-image search
ENABLE_GRADCAM = True       # Grad-CAM explanations
```

**GPU/CPU Configuration:**
The system automatically detects available hardware and uses GPU when available, falling back to CPU processing when necessary.

### System Architecture

```
mss49/
├── code/
│   ├── backend/           # Flask API server
│   │   ├── api/          # REST API endpoints
│   │   ├── models/       # AI model implementations
│   │   └── app.py        # Main backend application
│   ├── frontend/         # Web interface
│   │   └── public/       # HTML, CSS, JavaScript
│   ├── data/            # Database and processed images
│   ├── testing/         # Test scripts and benchmarks
│   └── requirements.txt # Python dependencies
└── docs/               # Project documentation
```

## Project Requirements Status

### Essential Requirements COMPLETED
- Web application with image upload functionality
- Backend pipeline for image preprocessing and feature extraction
- Pre-trained CNN (ResNet50) for feature extraction from uploaded images
- Image embeddings for vector space representation
- Vector similarity search for finding similar images
- Image classification and captioning (CLIP + BLIP)

### Desirable Requirements COMPLETED
- FAISS integration for scalable similarity search
- Top-k nearest neighbor search implementation
- Result filtering by categories, tags, and colors
- Precision@K evaluation and benchmarking
- User interface testing and iterative improvements

### Optional Requirements 
- CLIP model integration for text-to-image search
- Grad-CAM visualizations for explainable AI
- Mobile-compatible responsive design
- Performance optimization and batch processing
- Cloud deployment (architecture supports it, not implemented)
- Automatic dataset expansion (manual upload implemented)

### Additional Features Implemented
- **Color-based search** using K-means clustering
- **Gallery view** with pagination and sorting
- **Analytics dashboard** with system metrics
- **Batch processing** with cancellation support
- **Database synchronisation** and error recovery
- **Cross-platform compatibility** (Windows, macOS, Linux)
- **Comprehensive testing suite** (integration, performance, precision evaluation)

## Development Notes


**Key Software Artifacts:**
- **Backend API**: `code/backend/` - Flask-based REST API with AI model integration
- **Frontend Interface**: `code/frontend/public/` - Responsive web application
- **AI Models**: `code/backend/models/` - ResNet50, CLIP, BLIP, Grad-CAM implementations
- **Database**: `code/data/` - SQLite database with metadata and embeddings
- **Testing Suite**: `code/testing/` - Integration, performance, and evaluation tests
- **Documentation**: `docs/` - Project reports and technical documentation

The system successfully demonstrates the integration of multiple AI models within a user-friendly web application, achieving all project objectives while maintaining high performance and reliability standards.
