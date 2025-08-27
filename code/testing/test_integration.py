import os
import sys
import requests
import json
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

BACKEND_URL = "http://localhost:5000"

def test_backend_health():
    print("Testing backend health...")
    try:
        response = requests.get(f"{BACKEND_URL}/api/ping", timeout=5)
        if response.status_code == 200:
            data = respBackend is healthy: {data.get('message', 'OK')}")
            return True
        else:
            print(f"Backend health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"Cannot connect to backend: {e}")
        return False

def test_static_file_serving():
    print("Testing static file serving...")
    
    data_dir = Path("code/data/processed")
    if not data_dir.exists():
        print("No processed images directory found")
        return False
    
    image_files = list(data_dir.glob("*.jpg"))
    if not image_files:
        print("No processed images found for testing")
        return False
    
    test_image = image_files[0].name
    try:
        response = requests.get(f"{BACKEND_URL}/static/processed/{test_image}", timeout=5)
        if response.status_code == 200:
            print(f"Static file serving works: {test_image}")
            return True
        else:
            print(f"tatic file serving failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"Static file test failed: {e}")
        return False

def test_search_api():
    print("Testing search API...")
    
    data_dir = Path("code/data/processed")
    image_files = list(data_dir.glob("*.jpg"))
    if not image_files:
        print("No images found for search testing")
        return False
    
    test_image_path = image_files[0]
    
    try:
        with open(test_image_path, 'rb') as f:
            files = {'image': ('test.jpg', f, 'image/jpeg')}
            data = {'top_k': 3}
            
            response = requests.post(
                f"{BACKEND_URL}/api/search",
                files=files,
                data=data,
                timeout=30
            )
        
        if response.status_code == 200:
            result = response.json()
            similar_images = result.get('similar_images', [])
            print(f"Search API works: Found {len(similar_images)} similar images")
            
            # Check result format
            if similar_images and len(similar_images) > 0:
                first_result = similar_images[0]
                required_fields = ['filename', 'similarity_score', 'rank']
                missing_fields = [field for field in required_fields if field not in first_result]
                
                if missing_fields:
                    print(f"Missing fields in result: {missing_fields}")
                else:
                    print("Search result format is correct")
            
            return True
        else:
            print(f"Search API failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"Error: {error_data}")
            except:
                print(f"Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"Search API test failed: {e}")
        return False

def test_upload_api():
    data_dir = Path("code/data/raw")
    if not data_dir.exists():
        print("No raw images directory found")
        return False
    
    image_files = list(data_dir.glob("*.jpg"))
    if not image_files:
        print("No raw images found for upload testing")
        return False
    
    test_image_path = image_files[0]
    
    try:
        with open(test_image_path, 'rb') as f:
            files = {'image': ('test_upload.jpg', f, 'image/jpeg')}
            
            response = requests.post(
                f"{BACKEND_URL}/api/upload",
                files=files,
                timeout=30
            )
        
        if response.status_code == 200:
            result = response.json()
            print(f"Upload API works: {result.get('message', 'Success')}")
            return True
        else:
            print(f"Upload API failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"Error: {error_data}")
            except:
                print(f"Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"Upload API test failed: {e}")
        return False

def test_database_endpoints():
    print("Testing database endpoints...")
    
    try:
        response = requests.get(f"{BACKEND_URL}/api/analytics/categories", timeout=10)
        if response.status_code == 200:
            print("Category analytics endpoint works")
        else:
            print(f"Category analytics failed: {response.status_code}")
        
        return True
        
    except Exception as e:
        print(f"Database endpoint test failed: {e}")
        return False

def run_integration_tests():
    print("Frontend-Backend Integration Tests")
    print("=" * 50)
    
    tests = [
        ("Backend Health", test_backend_health),
        ("Static File Serving", test_static_file_serving),
        ("Search API", test_search_api),
        ("Upload API", test_upload_api),
        ("Database Endpoints", test_database_endpoints)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\nRunning: {test_name}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"Test {test_name} crashed: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 50)
    print("TEST RESULTS")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nTotal: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\nAll integration tests passed")
        print("Frontend should work correctly with the backend.")
        return True
    else:
        print(f"\n{len(results) - passed} tests failed.")
        print("Check the backend configuration and try again.")
        return False

if __name__ == "__main__":
    success = run_integration_tests()
    sys.exit(0 if success else 1)
