#!/usr/bin/env python3
import os
import shutil
import sqlite3
from pathlib import Path
import time
from PIL import Image
import hashlib

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'backend'))

from models.db import get_db_connection, init_db
from models.preprocess import resize_image
from models.extract import extract_features
from models.build_faiss_index import build_and_save_index

class BulkUploader:
    def __init__(self, source_directory, batch_size=100):
        self.source_dir = Path(source_directory)
        self.batch_size = batch_size
        self.processed_count = 0
        self.skipped_count = 0
        self.error_count = 0
        
        #setup directories
        self.code_dir = Path(__file__).parent
        self.raw_dir = self.code_dir / 'data' / 'raw'
        self.processed_dir = self.code_dir / 'data' / 'processed'
        self.faiss_dir = self.code_dir / 'data' / 'faiss_index'
        
        #create directories if they don't exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_dir.mkdir(parents=True, exist_ok=True)
        
        #initialise database
        init_db()
    
    def get_image_files(self):
        #get all image files from source directory
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = []
        
        for ext in extensions:
            image_files.extend(self.source_dir.rglob(f'*{ext}'))
            image_files.extend(self.source_dir.rglob(f'*{ext.upper()}'))
        
        return sorted(image_files)
    
    def file_exists_in_db(self, filename):
        #check if file already exists in database
        conn = get_db_connection()
        c = conn.cursor()
        c.execute('SELECT id FROM images WHERE filename = ?', (filename,))
        exists = c.fetchone() is not None
        conn.close()
        return exists
    
    def process_image(self, source_path):
        #process a single image file"""
        try:
            #generate unique filename
            original_name = source_path.name
            base_name = source_path.stem
            extension = source_path.suffix
            
            #add counter if filename exists
            counter = 1
            filename = original_name
            while (self.raw_dir / filename).exists() or self.file_exists_in_db(filename):
                filename = f"{base_name}_{counter}{extension}"
                counter += 1
            
            #copy to raw directory
            raw_path = self.raw_dir / filename
            shutil.copy2(source_path, raw_path)
            
            #resize image
            processed_filename = f"{Path(filename).stem}_resized{extension}"
            processed_path = self.processed_dir / processed_filename
            
            resize_image(str(raw_path), str(processed_path))
            
            #extract features
            embedding_filename = f"{Path(filename).stem}.npy"
            embedding_path = self.faiss_dir / embedding_filename
            
            features = extract_features(str(processed_path))
            import numpy as np
            np.save(embedding_path, features)
            
            #add to database
            conn = get_db_connection()
            c = conn.cursor()
            
            file_size = raw_path.stat().st_size
            
            c.execute('''
                INSERT INTO images (
                    filename, filepath, processed_filepath, embedding_path,
                    file_size, processing_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
            ''', (
                filename,
                str(raw_path.relative_to(self.code_dir)),
                str(processed_path.relative_to(self.code_dir)),
                str(embedding_path.relative_to(self.code_dir)),
                file_size,
                'completed'
            ))
            
            conn.commit()
            conn.close()
            
            self.processed_count += 1
            return True
            
        except Exception as e:
            print(f"Error processing {source_path}: {e}")
            self.error_count += 1
            return False
    
    def upload_batch(self, image_files, start_idx, end_idx):
        #process a batch of images
        batch_files = image_files[start_idx:end_idx]
        batch_start = time.time()
        
        for i, image_path in enumerate(batch_files, 1):
            if self.file_exists_in_db(image_path.name):
                print(f"Skipping {image_path.name} (already exists)")
                self.skipped_count += 1
                continue
            
            success = self.process_image(image_path)
            
            #progress update
            if i % 10 == 0:
                elapsed = time.time() - batch_start
                rate = i / elapsed if elapsed > 0 else 0
                print(f"  Batch progress: {i}/{len(batch_files)} ({rate:.1f} img/sec)")
        
        batch_time = time.time() - batch_start
        print(f"Batch completed in {batch_time:.1f}s")
    
    def run(self):
        """Run the bulk upload process"""
        print(f"Starting bulk upload from: {self.source_dir}")
        print(f"Target directories:")
        print(f"Raw: {self.raw_dir}")
        print(f"Processed: {self.processed_dir}")
        print(f" Embeddings: {self.faiss_dir}")
        
        #get all image files
        image_files = self.get_image_files()
        total_files = len(image_files)
        
        if total_files == 0:
            print("No image files found!")
            return
        
        print(f"Found {total_files} image files")
        
        start_time = time.time()
        
        #process in batches
        for i in range(0, total_files, self.batch_size):
            end_idx = min(i + self.batch_size, total_files)
            batch_num = (i // self.batch_size) + 1
            total_batches = (total_files + self.batch_size - 1) // self.batch_size
            
            print(f"\nProcessing batch {batch_num}/{total_batches} ({i+1}-{end_idx}/{total_files})")
            
            self.upload_batch(image_files, i, end_idx)
            
            # Overall progress
            elapsed = time.time() - start_time
            overall_rate = (self.processed_count + self.skipped_count) / elapsed if elapsed > 0 else 0
            print(f"Overall: {self.processed_count} processed, {self.skipped_count} skipped, {self.error_count} errors ({overall_rate:.1f} img/sec)")
        
        # Rebuild FAISS index
        print(f"\nRebuilding FAISS index...")
        try:
            build_and_save_index()
            print("FAISS index rebuilt successfully")
        except Exception as e:
            print(f"Failed to rebuild FAISS index: {e}")
        
        #final summary
        total_time = time.time() - start_time
        print(f"\nBulk upload completed!")
        print(f"Summary:")
        print(f" Processed: {self.processed_count}")
        print(f"Skipped: {self.skipped_count}")
        print(f"Errors: {self.error_count}")
        print(f"Total time: {total_time:.1f}s")
        print(f"Average rate: {(self.processed_count + self.skipped_count) / total_time:.1f} img/sec")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Bulk upload images to the search system')
    parser.add_argument('source_directory', help='Directory containing images to upload')
    parser.add_argument('--batch-size', type=int, default=100, help='Number of images to process per batch')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.source_directory):
        print(f"Source directory does not exist: {args.source_directory}")
        return
    
    uploader = BulkUploader(args.source_directory, args.batch_size)
    uploader.run()

if __name__ == '__main__':
    main()
