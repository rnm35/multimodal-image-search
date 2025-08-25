import http.server
import socketserver
import os
import webbrowser
import threading
import time

#configuration
PORT = 8080
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), 'frontend', 'public')

class HTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    #custom handler 
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=FRONTEND_DIR, **kwargs)
    
    def end_headers(self):
        #cors headers to allow communication with backend
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

def start_server():
    try:
        with socketserver.TCPServer(("", PORT), HTTPRequestHandler) as httpd:
            print(f"Frontend server starting on http://localhost:{PORT}")
            print(f"Serving files from: {FRONTEND_DIR}")
            print(f"Make sure backend is running on http://localhost:5000")
            print(f"Open http://localhost:{PORT} in your browser")
            print(f"Press Ctrl+C to stop")
            
            #auto open browser after short delay
            def open_browser():
                time.sleep(2)
                webbrowser.open(f'http://localhost:{PORT}')
            
            browser_thread = threading.Thread(target=open_browser)
            browser_thread.daemon = True
            browser_thread.start()
            
            httpd.serve_forever()
            
    except KeyboardInterrupt:
        print("\n Frontend server stopped")
    except OSError as e:
        if e.errno == 10048:  # port already in use
            print(f" Port {PORT} is already in use. Please close other applications using this port or change the PORT variable.")
        else:
            print(f" Error starting server: {e}")

def check_files():
    required_files = ['index.html', 'script.js', 'style.css']
    missing_files = []
    
    for file in required_files:
        file_path = os.path.join(FRONTEND_DIR, file)
        if not os.path.exists(file_path):
            missing_files.append(file)
    
    if missing_files:
        print(f"Missing frontend files: {missing_files}")
        print(f"Expected directory: {FRONTEND_DIR}")
        return False
    
    print(f"All frontend files found in {FRONTEND_DIR}")
    return True

if __name__ == "__main__":
    print("Reverse Image Search - Frontend Server")
    print("=" * 50)
    
    if check_files():
        start_server()
    else:
        print("Please ensure all frontend files are in the correct location.")
