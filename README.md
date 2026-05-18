# Reverse Image Search System

A full-stack reverse image search application that combines classical visual similarity search with modern multimodal AI. Upload images to build a searchable index, then query by image, natural language, category, tags, or dominant colour. Optional explainability overlays show which image regions drive similarity scores.

## Highlights

- **Visual similarity search** — ResNet50 embeddings with FAISS approximate nearest-neighbour retrieval
- **Text-to-image search** — CLIP zero-shot semantic search over natural language queries
- **Automatic captioning** — BLIP-generated descriptions stored in SQLite metadata
- **Classification & tagging** — CLIP-based category and tag assignment
- **Colour search** — K-means dominant colour extraction with named-colour filtering
- **Explainable AI** — Grad-CAM heatmaps for single images and similarity explanations
- **Web UI** — Responsive single-page interface with gallery, batch jobs, and analytics
- **Batch tooling** — Bulk upload script, cancellable batch API jobs, and evaluation utilities

## Tech Stack

| Layer | Technologies |
|-------|----------------|
| Backend | Python 3.8+, Flask, Flask-CORS |
| Frontend | HTML, CSS, JavaScript (static SPA) |
| Vision / ML | PyTorch, torchvision, OpenAI CLIP, Hugging Face Transformers (BLIP) |
| Search | FAISS (CPU), NumPy, scikit-learn |
| Storage | SQLite, on-disk `.npy` embeddings |
| Image I/O | Pillow, OpenCV |

## Architecture

```
reverse-image-search/
├── code/
│   ├── backend/                 # Flask API
│   │   ├── app.py               # Application entry point
│   │   ├── api/
│   │   │   └── routes.py        # REST endpoints
│   │   └── models/              # ML pipelines & data layer
│   │       ├── extract.py       # ResNet50 feature extraction
│   │       ├── search.py        # FAISS similarity search
│   │       ├── text_search.py   # CLIP text-to-image search
│   │       ├── caption.py       # BLIP captioning
│   │       ├── classify.py      # CLIP classification & tags
│   │       ├── colour_analysis.py
│   │       ├── gradcam.py
│   │       ├── build_faiss_index.py
│   │       ├── db.py            # SQLite schema & helpers
│   │       └── ai_config.py     # Feature flags
│   ├── frontend/
│   │   └── public/              # Web UI (index.html, script.js, styles)
│   ├── data/                    # Runtime data (gitignored by default)
│   │   ├── raw/                 # Original uploads
│   │   ├── processed/           # Resized images (224×224 pipeline)
│   │   ├── faiss_index/         # FAISS index + per-image ResNet embeddings
│   │   ├── clip_embeddings/     # CLIP vectors for text search
│   │   ├── gradcam/             # Generated explanation overlays
│   │   └── image_metadata.db    # SQLite metadata
│   ├── testing/                 # Integration & benchmark scripts
│   ├── requirements.txt
│   ├── start_system.py          # One-command dev launcher
│   ├── frontend_server.py
│   └── bulk_upload.py           # CLI bulk ingest
└── README.md
```

### Request flow (visual search)

1. User uploads an image via the web UI or API.
2. The backend resizes the image, extracts a **2048-dimensional** ResNet50 embedding, and saves it under `data/faiss_index/`.
3. Optional AI steps run in the same pipeline: BLIP caption, CLIP classification, colour analysis.
4. The FAISS index is rebuilt or updated for fast top-*k* retrieval.
5. Query images follow the same embedding path; results include similarity scores and metadata from SQLite.

Text search uses a separate CLIP embedding store (`data/clip_embeddings/`) and compares query text embeddings against image embeddings in cosine similarity space.

## Prerequisites

- **Python 3.8+** (3.10+ recommended for PyTorch wheels)
- **Git**
- **~4 GB disk** for PyTorch and Hugging Face model caches (first run downloads weights)
- **GPU optional** — CUDA accelerates ResNet50, CLIP, and BLIP; CPU fallback is supported

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/your-username/reverse-image-search.git
   cd reverse-image-search
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   cd code
   pip install -r requirements.txt
   ```

   CLIP is installed from the OpenAI GitHub repository (see `requirements.txt`). The first time you use BLIP or CLIP, models download from Hugging Face / OpenAI automatically.

4. **Initialize the database** (first run only)

   ```bash
   cd backend
   python models/db.py
   cd ..
   ```

## Running the Application

### Option A — Unified launcher (recommended)

From the `code` directory:

```bash
python start_system.py
```

This script checks dependencies, ensures the FAISS index exists, starts the backend (`http://localhost:5000`) and frontend (`http://localhost:8080`), and opens the UI in your default browser. Press `Ctrl+C` to stop both servers.

### Option B — Manual (two terminals)

**Terminal 1 — Backend**

```bash
cd code/backend
python app.py
```

**Terminal 2 — Frontend**

```bash
cd code
python frontend_server.py
```

Then open **http://localhost:8080** in your browser. The frontend expects the API at **http://localhost:5000**.

### First-time usage

1. Open the **Upload** section and add images (use **simple mode** for faster bulk ingest without running all AI models per file).
2. Optionally generate richer metadata:
   - **Captions** — batch BLIP captioning
   - **Classify** — batch CLIP categories and tags
   - **Text search** — generate CLIP embeddings for the corpus
3. Use **Search** tabs: visual similarity, text query, category, tags, or colour filters.
4. Browse indexed images in **Gallery** and view counts in **Analytics**.

### Bulk ingest from disk

```bash
cd code
python bulk_upload.py /path/to/image/folder
```

Processes images in batches, updates SQLite, writes embeddings, and rebuilds the FAISS index.

## Configuration

Feature flags live in `code/backend/models/ai_config.py`:

```python
ENABLE_CAPTIONING = True       # BLIP captions on upload / batch
ENABLE_CLIP_SEARCH = True      # Text-to-image search
ENABLE_CLASSIFICATION = True   # CLIP categories & tags
ENABLE_GRADCAM = True          # Grad-CAM explanations
ENABLE_SIMILARITY_SEARCH = True
ENABLE_COLOUR_FILTERING = True
```

Set any flag to `False` to skip loading that model (faster startup and lower memory use).

Hardware is selected automatically: CUDA when available, otherwise CPU. BLIP uses float16 on GPU for efficiency.

## API Overview

All routes are prefixed with `/api`. Common endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/ping` | Health check |
| POST | `/api/upload` | Upload image (`simple_mode=true` skips AI on ingest) |
| POST | `/api/search` | Visual similarity search (multipart image) |
| POST | `/api/search/text` | CLIP text-to-image search |
| GET | `/api/search/category` | Filter by category |
| GET | `/api/search/tags` | Filter by tags |
| POST | `/api/search/colour` | Search by dominant colour |
| POST | `/api/caption` | Caption a single image |
| POST | `/api/caption/batch` | Batch captioning (cancellable) |
| POST | `/api/classify` | Classify a single image |
| POST | `/api/classify/batch` | Batch classification |
| POST | `/api/embeddings/clip/generate` | Build CLIP embedding index |
| GET | `/api/embeddings/clip/status` | CLIP index status |
| POST | `/api/gradcam/single` | Grad-CAM for one image |
| POST | `/api/gradcam/explain-search` | Explain a similarity result |
| GET | `/api/gallery` | Paginated image gallery |
| GET | `/api/stats` | System statistics |
| POST | `/api/sync-database` | Reconcile DB with files on disk |
| POST | `/api/batch/process` | Batch processing pipeline |
| POST | `/api/batch/cancel` | Cancel running batch job |
| POST | `/api/evaluation/precision` | Precision@K evaluation |

Static assets: processed images at `/static/processed/<filename>`, Grad-CAM outputs at `/static/gradcam/<path>`.

## Testing

With the backend running on port 5000, from the repository root:

```bash
# Integration tests (health, upload, search, static files)
python code/testing/test_integration.py

# Text search & CLIP embeddings
python code/testing/test_text_search.py

# Colour analysis & filtering
python code/testing/test_colour_filtering.py

# Grad-CAM generation
python code/testing/test_gradcam.py

# Precision@K and advanced search
python code/testing/test_precision_evaluation.py

# Quick similarity smoke test
python code/testing/quick_search_test.py

# Scalability / memory benchmarks
python code/testing/scalability_test.py
```

## Troubleshooting

| Issue | What to try |
|-------|-------------|
| Backend fails to import CLIP | Re-run `pip install -r requirements.txt`; verify `import clip` in the venv |
| `No embedding files found` | Upload images or run `bulk_upload.py`; confirm `data/faiss_index/` contains `.npy` files |
| Frontend cannot reach API | Ensure backend is on port 5000; check browser console and CORS |
| Out of memory on GPU | Disable unused flags in `ai_config.py`, use `simple_mode` on upload, or run on CPU |
| Slow first search / caption | Models download on first use; subsequent calls are cached |
| Windows OpenMP warning | `KMP_DUPLICATE_LIB_OK=TRUE` is set in `app.py` for common PyTorch/FAISS conflicts |
| Stale gallery or missing metadata | Call `POST /api/sync-database` or restart after bulk operations |

## Data & Git

By default, `.gitignore` excludes uploaded images, the SQLite database, and generated FAISS indices so the repository stays lightweight. After cloning, you start with an empty corpus and populate `code/data/` locally.

## Performance Notes

- FAISS provides sub-second similarity search once the index is built, scaling to large corpora better than brute-force NumPy comparison.
- ResNet50 features are **2048-dimensional** vectors (global average pooling before the classification head).
- Batch endpoints support cancellation flags for long-running caption, classification, and colour jobs.
- For large datasets, prefer `bulk_upload.py` and batch CLIP embedding generation over uploading through the UI one file at a time.