import sys
import os
from models.db import init_db
from models.build_faiss_index import build_and_save_index, ensure_index_exists

def test_db():
    print("Initialising database...")
    init_db()
    print("Database ready!")

def test_index():
    print("Building/checking FAISS index...")
    index = ensure_index_exists()
    print(f"Index ready with {index.ntotal} vectors")

def test_upload():
    #test upload manually
    print("\n To test upload endpoint:")
    print("1. Start server: python app.py")
    print("2. In another terminal, run:")
    print("   curl -X POST -F 'image=@path/to/your/image.jpg' http://localhost:5000/api/upload")
    print("\nOr use this Python code:")
    print("""
import requests
with open('path/to/image.jpg', 'rb') as f:
    response = requests.post('http://localhost:5000/api/upload', files={'image': f})
print(response.json())
    """)

def test_search():
    #test search manually
    print("\n To test search endpoint:")
    print("1. Start server: python app.py")
    print("2. In another terminal, run:")
    print("   curl -X POST -F 'image=@path/to/query/image.jpg' -F 'top_k=5' http://localhost:5000/api/search")
    print("\nOr use this Python code:")
    print("""
import requests
with open('path/to/query_image.jpg', 'rb') as f:
    data = {'top_k': 5}
    response = requests.post('http://localhost:5000/api/search', files={'image': f}, data=data)
print(response.json())
    """)

def test_all():
    #run all backend tests
    print(" Setting up system...")
    test_db()
    print()
    test_index()
    print()
    test_upload()
    print()
    test_search()
    print("\n Backend setup complete!")

def main():
    component = sys.argv[1] if len(sys.argv) > 1 else "all"
    
    tests = {
        "db": test_db,
        "index": test_index,
        "upload": test_upload,
        "search": test_search,
        "all": test_all
    }
    
    if component in tests:
        tests[component]()
    else:
        print(f"Unknown component: {component}")
        print(f"Available: {', '.join(tests.keys())}")

if __name__ == "__main__":
    main() 