#starts backend and frontend servers and provides system status

import os
import sys
import subprocess
import time
import threading
import requests
import webbrowser
from pathlib import Path

#config
BACKEND_PORT = 5000
FRONTEND_PORT = 8080
BACKEND_URL = f"http://localhost:{BACKEND_PORT}"
FRONTEND_URL = f"http://localhost:{FRONTEND_PORT}"

def check_dependencies():
    print("Checking dependencies...")
    
    required_modules = ['flask', 'flask_cors', 'torch', 'torchvision', 'faiss', 'numpy', 'sqlite3', 'webcolors', 'transformers', 'clip']
    missing_modules = []
    
    for module in required_modules:
        try:
            if module == 'flask_cors':
                __import__('flask_cors')
            elif module == 'sqlite3':
                import sqlite3
            else:
                __import__(module)
        except ImportError:
            missing_modules.append(module)
    
    if missing_modules:
        print(f"Missing dependencies: {missing_modules}")
        print("Install them with: pip install -r requirements.txt")
        return False
    
    print("All dependencies found")
    return True

def check_data():
    print("Checking data files...")
    
    data_dir = Path("data")
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        return False
    
    #check for images
    processed_dir = data_dir / "processed"
    embedding_dir = data_dir / "faiss_index"
    
    processed_images = list(processed_dir.glob("*.jpg")) if processed_dir.exists() else []
    embedding_files = list(embedding_dir.glob("*.npy")) if embedding_dir.exists() else []
    
    print(f"Found {len(processed_images)} processed images")
    print(f"Found {len(embedding_files)} embedding files")
    
    if len(embedding_files) == 0:
        print("No embedding files found. Upload some images first!")
    
    return True

def wait_for_server(url, timeout=30):
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            response = requests.get(f"{url}/api/ping", timeout=2)
            if response.status_code == 200:
                return True
        except:
            pass
        time.sleep(1)
    return False

def start_backend():
    print("Starting backend server...")
    
    #change to backend directory
    backend_dir = os.path.join(os.getcwd(), "backend")
    
    try:
        #;start flask
        process = subprocess.Popen(
            [sys.executable, "app.py"],
            cwd=backend_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True
        )
        
        # wait for server to start
        if wait_for_server(BACKEND_URL):
            print(f"Backend server running on {BACKEND_URL}")
            return process
        else:
            print("Backend server failed to start")
            if process.poll() is None:
                process.terminate()
            return None
            
    except Exception as e:
        print(f"Error starting backend: {e}")
        return None

def start_frontend():
    print("Starting frontend server...")
    
    try:
        process = subprocess.Popen(
            [sys.executable, "frontend_server.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True
        )

        time.sleep(3)
        
        try:
            response = requests.get(FRONTEND_URL, timeout=5)
            if response.status_code == 200:
                print(f"Frontend server running on {FRONTEND_URL}")
                return process
        except:
            pass
        
        print("Frontend server failed to start")
        if process.poll() is None:
            process.terminate()
        return None
        
    except Exception as e:
        print(f"Error starting frontend: {e}")
        return None

def rebuild_index():
    print("Checking FAISS index...")
    
    backend_dir = os.path.join(os.getcwd(), "backend")
    
    try:
        result = subprocess.run(
            [sys.executable, "-c", "from models.build_faiss_index import ensure_index_exists; ensure_index_exists()"],
            cwd=backend_dir,
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0:
            print("FAISS index ready")
            return True
        else:
            print(f"Index build failed: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"Error checking index: {e}")
        return False

def open_browser():
    time.sleep(5)
    print(f"Opening {FRONTEND_URL} in browser...")
    webbrowser.open(FRONTEND_URL)

def main():
    print("Reverse Image Search System Startup")
    print("=" * 50)
    
    # pre-flight checks
    if not check_dependencies():
        return False
    
    if not check_data():
        return False

    if not rebuild_index():
        print("Index build failed, but continuing...")
    
    # Start backend and frontend
    backend_process = start_backend()
    if not backend_process:
        return False

    frontend_process = start_frontend()
    if not frontend_process:
        backend_process.terminate()
        return False
    
    # open browser
    browser_thread = threading.Thread(target=open_browser)
    browser_thread.daemon = True
    browser_thread.start()
    
    # 
    print("\n" + "=" * 50)
    print("System Ready")
    print("=" * 50)
    print(f"Frontend: {FRONTEND_URL}")
    print(f"Backend:  {BACKEND_URL}")
    print(f"API Test: {BACKEND_URL}/api/ping")
    print("\nFeatures Available:")
    print("  • Image similarity search (ResNet50)")
    print("  • AI captioning (BLIP)")
    print("  • Image classification (CLIP)")
    print("  • Text-to-image search")
    print("  • Colour-based filtering")
    print("  • Visual explanations (Grad-CAM)")
    print("\nPress Ctrl+C to stop all servers")
    print("=" * 50)
    
    try:
        # keep running until interrupted
        while True:
            time.sleep(1)
            
            # check if processes are still running
            if backend_process.poll() is not None:
                print("Backend process died")
                break
            if frontend_process.poll() is not None:
                print("Frontend process died")
                break
                
    except KeyboardInterrupt:
        print("\nShutting down...")
        
        # Terminate processes
        if backend_process.poll() is None:
            backend_process.terminate()
        if frontend_process.poll() is None:
            frontend_process.terminate()
        
        print("All servers stopped")
        return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"Startup failed: {e}")
        sys.exit(1)
