#!/usr/bin/env python3
import os
#fix openmp conflict on windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sqlite3
import numpy as np
from models.preprocess import resize_image
from models.extract import extract_features
from models.db import init_db

def batch_process_images():
    print("Batch processing raw images...\n")
    
    #setup paths
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    raw_dir = os.path.join(base_dir, 'data', 'raw')
    processed_dir = os.path.join(base_dir, 'data', 'processed')
    embedding_dir = os.path.join(base_dir, 'data', 'faiss_index')
    db_path = os.path.join(base_dir, 'data', 'image_metadata.db')
    
    #ensure directories exist
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(embedding_dir, exist_ok=True)
    
    #initialise database
    init_db()
    
    #get raw images
    raw_images = [f for f in os.listdir(raw_dir) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png')) 
                  and not f.startswith('query_')]
    
    print(f"Found {len(raw_images)} raw images to process")
    
    #get already processed images from database
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT filename FROM images")
    processed_filenames = {row[0] for row in c.fetchall()}
    conn.close()
    
    print(f"Already processed: {len(processed_filenames)} images")
    
    #process new images
    new_images = [img for img in raw_images if img not in processed_filenames]
    print(f"New images to process: {len(new_images)}")
    
    if not new_images:
        print("All images already processed!")
        return
    
    successful = 0
    for i, filename in enumerate(new_images):  #process all new images
        try:
            print(f"\n📸 Processing {i+1}/{len(new_images)}: {filename}")
            
            #define paths
            raw_path = os.path.join(raw_dir, filename)
            processed_path = os.path.join(processed_dir, f"{os.path.splitext(filename)[0]}_resized.jpg")
            embedding_path = os.path.join(embedding_dir, f"{os.path.splitext(filename)[0]}.npy")
            
            #process image
            resize_image(raw_path, processed_path)
            print(f"  Resized: {processed_path}")
            
            #extract features
            features = extract_features(processed_path)
            np.save(embedding_path, features)
            print(f"  Features extracted: {embedding_path}")
            
            #add to database
            conn = sqlite3.connect(db_path)
            c = conn.cursor()
            c.execute('''
                INSERT INTO images (filename, filepath, embedding_path, caption)
                VALUES (?, ?, ?, ?)
            ''', (filename, processed_path, embedding_path, ''))
            conn.commit()
            conn.close()
            print(f"  Added to database")
            
            successful += 1
            
        except Exception as e:
            print(f"  Failed to process {filename}: {e}")
    
    print(f"\n Batch processing complete!")
    print(f"Successfully processed: {successful} images")
    print(f"Total in database: {len(processed_filenames) + successful} images")
    
    if successful > 0:
        print(f"\n Now rebuild FAISS index with:")
        print(f"   python -m models.build_faiss_index")

if __name__ == "__main__":
    batch_process_images() 