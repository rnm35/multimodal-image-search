#!/usr/bin/env python3
import os
import sys
import time
import statistics
import requests
import json
from pathlib import Path

BACKEND_URL = "http://localhost:5000"

def quick_benchmark():
    #run a quick benchmark to get essential performance metrics
    print("Quick Performance Benchmark")
    print("=" * 40)
    
    #check backend
    try:
        response = requests.get(f"{BACKEND_URL}/api/ping", timeout=5)
        if response.status_code != 200:
            print("Backend not responding")
            return
        print("Backend is running")
    except:
        print("Cannot connect to backend")
        return
    
    results = {}
    
    #find test image
    test_dirs = ["../data/processed", "../../data/processed", "code/data/processed"]
    test_image = None
    
    for test_dir in test_dirs:
        test_path = Path(test_dir)
        if test_path.exists():
            images = list(test_path.glob("*_resized.jpg"))
            if images:
                test_image = str(images[0])
                break
    
    if not test_image:
        print("No test images found")
        return
    
    print(f"Using test image: {Path(test_image).name}")
    
    #Test 1: visual search performance
    print("\nTesting Visual Search...")
    search_times = []
    
    for i in range(5):
        start_time = time.time()
        try:
            with open(test_image, 'rb') as f:
                files = {'image': ('test.jpg', f, 'image/jpeg')}
                data = {'top_k': 5}
                response = requests.post(f"{BACKEND_URL}/api/search", files=files, data=data, timeout=30)
            
            if response.status_code == 200:
                search_times.append((time.time() - start_time) * 1000)
                print(f"  Search {i+1}: {search_times[-1]:.1f}ms")
            else:
                print(f"  Search {i+1}: Failed ({response.status_code})")
        except Exception as e:
            print(f"  Search {i+1}: Error - {e}")
    
    if search_times:
        results['visual_search'] = {
            'avg_ms': round(statistics.mean(search_times), 1),
            'min_ms': round(min(search_times), 1),
            'max_ms': round(max(search_times), 1),
            'success_rate': f"{len(search_times)}/5"
        }
        print(f"Average: {results['visual_search']['avg_ms']}ms")
    
    #test 2: text search performance
    print("\nTesting Text Search...")
    try:
        #check if text search is ready
        status_response = requests.get(f"{BACKEND_URL}/api/embeddings/clip/status", timeout=10)
        if status_response.status_code == 200:
            status_data = status_response.json()
            if status_data.get('text_search_ready', False):
                text_times = []
                
                for i in range(3):
                    start_time = time.time()
                    try:
                        response = requests.post(f"{BACKEND_URL}/api/search/text",
                                               json={'query': 'a photo of a sunset', 'top_k': 5}, timeout=30)
                        if response.status_code == 200:
                            text_times.append((time.time() - start_time) * 1000)
                            print(f"  Text search {i+1}: {text_times[-1]:.1f}ms")
                        else:
                            print(f"  Text search {i+1}: Failed")
                    except Exception as e:
                        print(f"  Text search {i+1}: Error - {e}")
                
                if text_times:
                    results['text_search'] = {
                        'avg_ms': round(statistics.mean(text_times), 1),
                        'min_ms': round(min(text_times), 1),
                        'max_ms': round(max(text_times), 1),
                        'success_rate': f"{len(text_times)}/3"
                    }
                    print(f"Average: {results['text_search']['avg_ms']}ms")
            else:
                print("Text search not ready (CLIP embeddings missing)")
        else:
            print("Cannot check text search status")
    except Exception as e:
        print(f" Text search test failed: {e}")
    
    #test 3: database performance
    print("\nTesting Database...")
    db_times = []
    
    for i in range(3):
        start_time = time.time()
        try:
            response = requests.get(f"{BACKEND_URL}/api/stats", timeout=10)
            if response.status_code == 200:
                db_times.append((time.time() - start_time) * 1000)
                print(f"  Stats query {i+1}: {db_times[-1]:.1f}ms")
            else:
                print(f"  Stats query {i+1}: Failed")
        except Exception as e:
            print(f"  Stats query {i+1}: Error - {e}")
    
    if db_times:
        results['database'] = {
            'avg_ms': round(statistics.mean(db_times), 1),
            'min_ms': round(min(db_times), 1),
            'max_ms': round(max(db_times), 1),
            'success_rate': f"{len(db_times)}/3"
        }
        print(f"Average: {results['database']['avg_ms']}ms")
    
    #test 4: ai model performance (single test)
    print("\nTesting AI Models...")
    try:
        start_time = time.time()
        with open(test_image, 'rb') as f:
            files = {'image': ('test.jpg', f, 'image/jpeg')}
            response = requests.post(f"{BACKEND_URL}/api/caption", files=files, timeout=60)
        
        if response.status_code == 200:
            caption_time = (time.time() - start_time) * 1000
            results['ai_captioning'] = {
                'time_ms': round(caption_time, 1),
                'success': True
            }
            print(f"Image captioning: {caption_time:.1f}ms")
        else:
            print(f"Image captioning failed ({response.status_code})")
    except Exception as e:
        print(f"Image captioning error: {e}")
    
    #summary
    print("\n" + "=" * 40)
    print("QUICK BENCHMARK RESULTS")
    print("=" * 40)
    
    for test_name, metrics in results.items():
        print(f"{test_name.replace('_', ' ').title()}:")
        if 'avg_ms' in metrics:
            print(f"Average: {metrics['avg_ms']}ms")
            print(f"Range: {metrics['min_ms']}-{metrics['max_ms']}ms")
            print(f"Success: {metrics['success_rate']}")
        elif 'time_ms' in metrics:
            print(f"  Time: {metrics['time_ms']}ms")
        print()
    
    #save results
    try:
        with open('quick_benchmark_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        print("Results saved to quick_benchmark_results.json")
    except Exception as e:
        print(f"Could not save results: {e}")
    
    print("\nQuick benchmark completed!")

if __name__ == "__main__":
    quick_benchmark()
