import sqlite3
import os

def sync_database_with_files(base_dir=None, db_path=None):
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    
    if db_path is None:
        db_path = os.path.join(base_dir, 'data', 'image_metadata.db')
    
    processed_dir = os.path.join(base_dir, 'data', 'processed')
    embedding_dir = os.path.join(base_dir, 'data', 'faiss_index')
    
    print("[INFO] Syncing database with existing files...")
    
    # get existing database records
    try:
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute('SELECT filename FROM images')
        existing_files = set(row[0] for row in c.fetchall())
    except Exception as e:
        print(f"[ERROR] Database error during sync: {e}")
        return False
    
    # find processed files that need database records
    if not os.path.exists(processed_dir):
        print("[WARNING] Processed directory not found during sync")
        conn.close()
        return False
    
    processed_files = [f for f in os.listdir(processed_dir) if f.endswith('_resized.jpg')]
    # covert to original filenames: "x_resized.jpg" > "x.jpg"
    original_filenames = []
    for f in processed_files:
        base_name = f.replace('_resized.jpg', '')
        # assume .jpg extension, can be enhanced for other formats
        original_name = f"{base_name}.jpg"
        original_filenames.append(original_name)
    
    # find missing records
    missing_files = set(original_filenames) - existing_files
    
    if not missing_files:
        print("[INFO] Database is already in sync with files")
        conn.close()
        return True
    
    print(f"[INFO] Found {len(missing_files)} files missing from database - adding automatically...")
    
    # sort numerically for consistent processing
    missing_list = list(missing_files)
    try:
        missing_list.sort(key=lambda f: int(os.path.splitext(f)[0]))
    except ValueError:
        missing_list.sort()
    
    # add missing records
    added = 0
    failed = 0
    
    try:
        for filename in missing_list:
            try:
                # calculate paths
                base_name = os.path.splitext(filename)[0]
                processed_path = os.path.abspath(os.path.join(processed_dir, f"{base_name}_resized.jpg"))
                embedding_path = os.path.join(embedding_dir, f"{base_name}.npy")
                
                # verify files exist
                if not os.path.exists(processed_path):
                    print(f"[WARNING] Skipping {filename} - processed file not found")
                    failed += 1
                    continue
                
                if not os.path.exists(embedding_path):
                    print(f"[WARNING] Skipping {filename} - embedding file not found")
                    failed += 1
                    continue
                
                # insert into database
                c.execute('''
                    INSERT INTO images (filename, filepath, embedding_path, caption)
                    VALUES (?, ?, ?, ?)
                ''', (filename, processed_path, embedding_path, ''))
                
                added += 1
                print(f"[INFO] Auto-added to database: {filename}")
                
            except Exception as e:
                print(f"[ERROR] Failed to add {filename}: {e}")
                failed += 1
        
        conn.commit()
        
    except Exception as e:
        print(f"[ERROR] Database error during sync: {e}")
        return False
    finally:
        conn.close()
    
    if added > 0:
        print(f"[INFO] Database sync complete: added {added} records, {failed} failed")
    
    return added > 0

def get_database_stats(base_dir=None, db_path=None):
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    
    if db_path is None:
        db_path = os.path.join(base_dir, 'data', 'image_metadata.db')
    
    try:
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute('SELECT COUNT(*) FROM images')
        count = c.fetchone()[0]
        conn.close()
        return count
    except Exception:
        return 0 