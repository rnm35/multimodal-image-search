import sqlite3
import os
from datetime import datetime

#database setup
def init_db():
    #relative path - can change to absolute path
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    db_path = os.path.join(data_dir, "image_metadata.db")
    
    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            embedding_path TEXT,
            
            -- Caption Management --
            caption TEXT,                   -- original manual caption field (backward compatibility)
            auto_caption TEXT,              -- auto-generated caption from blip
            manual_caption TEXT,            -- user-edited caption (overrides auto)
            caption_confidence REAL,        -- confidence score for auto-generated caption
            
            -- Classification & Tagging (Future CLIP Integration) --
            classification_tags TEXT,       -- json array of classification tags
            primary_category TEXT,          -- main category classification
            classification_confidence REAL, -- confidence score for classification
            
            -- Embeddings (Multiple Types) --
            resnet_embedding_path TEXT,     -- resnet50 embedding path (current system)
            clip_embedding_path TEXT,       -- clip embedding path (future)
            
            -- Metadata Timestamps --
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            caption_generated_at TIMESTAMP,     -- when auto-caption was generated
            classification_generated_at TIMESTAMP, -- when classification was done
            last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            
            -- Quality & Processing Flags --
            processing_status TEXT DEFAULT 'pending',  -- pending, processing, completed, error
            quality_score REAL,             -- overall image quality assessment
            has_faces BOOLEAN DEFAULT 0,    -- face detection flag
            has_text BOOLEAN DEFAULT 0,     -- text detection flag
            
            -- Search & Discovery --
            search_keywords TEXT,           -- extracted keywords for search
            dominant_colors TEXT,           -- json array of dominant colors
            image_complexity REAL           -- complexity score for processing optimisation
        )
    ''')
    
    #add new columns to existing tables if they don't exist
    _migrate_existing_schema(c)
    
    #indexes for improved query performance (after migration)
    c.execute('CREATE INDEX IF NOT EXISTS idx_filename ON images(filename)')
    c.execute('CREATE INDEX IF NOT EXISTS idx_primary_category ON images(primary_category)')
    c.execute('CREATE INDEX IF NOT EXISTS idx_processing_status ON images(processing_status)')
    c.execute('CREATE INDEX IF NOT EXISTS idx_created_at ON images(created_at)')
    
    conn.commit()
    conn.close()
    print(f"Database initialized with enhanced schema at: {db_path}")

def _migrate_existing_schema(cursor):
    #safely adds new columns to existing databases without affecting current data

    # get existing columns
    cursor.execute("PRAGMA table_info(images)")
    existing_columns = [column[1] for column in cursor.fetchall()]
    
    # new columns to add for blip/clip support
    new_columns = [
        ('auto_caption', 'TEXT'),
        ('manual_caption', 'TEXT'),
        ('caption_confidence', 'REAL'),
        ('classification_tags', 'TEXT'),
        ('primary_category', 'TEXT'),
        ('classification_confidence', 'REAL'),
        ('resnet_embedding_path', 'TEXT'),
        ('clip_embedding_path', 'TEXT'),
        ('caption_generated_at', 'TIMESTAMP'),
        ('classification_generated_at', 'TIMESTAMP'),
        ('last_updated', 'TIMESTAMP'),
        ('processing_status', 'TEXT'),
        ('quality_score', 'REAL'),
        ('has_faces', 'BOOLEAN'),
        ('has_text', 'BOOLEAN'),
        ('search_keywords', 'TEXT'),
        ('dominant_colors', 'TEXT'),
        ('dominant_colours', 'TEXT'),
        ('colour_palette', 'TEXT'),
        ('colour_diversity', 'REAL'),
        ('image_complexity', 'REAL'),
        ('created_at', 'TIMESTAMP')
    ]
    
    # add missing columns
    for column_name, column_type in new_columns:
        if column_name not in existing_columns:
            try:
                cursor.execute(f'ALTER TABLE images ADD COLUMN {column_name} {column_type}')
                print(f"Added column: {column_name}")
            except sqlite3.OperationalError as e:
                # column might already exist or other error
                print(f"Note: Could not add column {column_name}: {e}")

def get_db_path():

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(base_dir, "data", "image_metadata.db")

def update_caption_metadata(image_id, auto_caption, confidence=None):
    #update auto-generated caption for specific image

    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    c.execute('''
        UPDATE images 
        SET auto_caption = ?, 
            caption_confidence = ?, 
            caption_generated_at = CURRENT_TIMESTAMP,
            last_updated = CURRENT_TIMESTAMP
        WHERE id = ?
    ''', (auto_caption, confidence, image_id))
    
    conn.commit()
    conn.close()

def update_processing_status(image_id, status):
    #update processing status of an image
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    c.execute('''
        UPDATE images 
        SET processing_status = ?, 
            last_updated = CURRENT_TIMESTAMP
        WHERE id = ?
    ''', (status, image_id))
    
    conn.commit()
    conn.close()

def get_images_needing_captions():
    #get list of images that need auto-caption generation.
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    c.execute('''
        SELECT id, filepath 
        FROM images 
        WHERE auto_caption IS NULL 
           OR auto_caption = ""
        ORDER BY created_at DESC
    ''')
    
    results = c.fetchall()
    conn.close()
    return results

def update_classification_metadata(image_id, primary_category, classification_tags, confidence=None):
    #update classification data for specific image
    
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    #convert tags list to json string if needed
    if isinstance(classification_tags, list):
        import json
        classification_tags = json.dumps(classification_tags)
    
    c.execute('''
        UPDATE images 
        SET primary_category = ?, 
            classification_tags = ?,
            classification_confidence = ?, 
            classification_generated_at = CURRENT_TIMESTAMP,
            last_updated = CURRENT_TIMESTAMP
        WHERE id = ?
    ''', (primary_category, classification_tags, confidence, image_id))
    
    conn.commit()
    conn.close()

def get_images_needing_classification():
    #get list of images that need classification
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    c.execute('''
        SELECT id, filepath, filename
        FROM images 
        WHERE primary_category IS NULL 
           OR primary_category = ""
        ORDER BY created_at DESC
    ''')
    
    results = c.fetchall()
    conn.close()
    return results

def get_images_by_category(category, limit=50):
    #get images filtered by primary category
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    c.execute('''
        SELECT id, filename, filepath, primary_category, 
               classification_confidence, auto_caption
        FROM images 
        WHERE primary_category = ?
        ORDER BY classification_confidence DESC, created_at DESC
        LIMIT ?
    ''', (category, limit))
    
    results = c.fetchall()
    conn.close()
    return results

def get_classification_stats():
    #get statistics about image classifications
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    #get category distribution
    c.execute('''
        SELECT primary_category, COUNT(*) as count
        FROM images 
        WHERE primary_category IS NOT NULL 
          AND primary_category != ""
        GROUP BY primary_category
        ORDER BY count DESC
    ''')
    categories = c.fetchall()
    
    #get total counts
    c.execute('SELECT COUNT(*) FROM images')
    total_images = c.fetchone()[0]
    
    c.execute('''
        SELECT COUNT(*) FROM images 
        WHERE primary_category IS NOT NULL 
          AND primary_category != ""
    ''')
    classified_images = c.fetchone()[0]
    
    conn.close()
    
    return {
        'total_images': total_images,
        'classified_images': classified_images,
        'unclassified_images': total_images - classified_images,
        'categories': dict(categories),
        'classification_rate': classified_images / total_images if total_images > 0 else 0
    }

def search_by_tags(search_terms, limit=50):
    #search images by classification tags
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    #create search query for tags (simple text search in json)
    search_conditions = []
    params = []
    
    for term in search_terms:
        search_conditions.append('classification_tags LIKE ?')
        params.append(f'%{term}%')
    
    if search_conditions:
        where_clause = ' OR '.join(search_conditions)
        query = f'''
            SELECT id, filename, filepath, primary_category, 
                   classification_tags, auto_caption
            FROM images 
            WHERE {where_clause}
            ORDER BY classification_confidence DESC, created_at DESC
            LIMIT ?
        '''
        params.append(limit)
        
        c.execute(query, params)
        results = c.fetchall()
    else:
        results = []
    
    conn.close()
    return results

if __name__ == "__main__":
    init_db()
