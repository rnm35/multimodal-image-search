import os
import sys
import requests
import json
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

BACKEND_URL = "http://localhost:5000"

def test_clip_embeddings_status():
    #test CLIP embeddings status endpoint
    print("Testing CLIP embeddings status...")
    try:
        response = requests.get(f"{BACKEND_URL}/api/embeddings/clip/status", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"   CLIP status endpoint works")
            print(f"   Total images: {data['total_images']}")
            print(f"   With CLIP embeddings: {data['with_clip_embeddings']}")
            print(f"   Percentage complete: {data['percentage_complete']:.1f}%")
            print(f"   Text search ready: {data['text_search_ready']}")
            return data['text_search_ready']
        else:
            print(f" CLIP status check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f" CLIP status test failed: {e}")
        return False

def test_generate_clip_embeddings():
    #Test CLIP embeddings generation
    print("\nTesting CLIP embeddings generation...")
    try:
        response = requests.post(
            f"{BACKEND_URL}/api/embeddings/clip/generate",
            json={'force_regenerate': False},
            timeout=120  # Longer timeout for embedding generation
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"CLIP embeddings generation works: {data['message']}")
            return True
        else:
            print(f"CLIP embeddings generation failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"   Error: {error_data}")
            except:
                print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"CLIP embeddings generation test failed: {e}")
        return False

def test_text_search():
    #Test basic text search functionality
    print("\nTesting text search...")
    
    test_queries = [
        "a photo of a sunset",
        "people in a photo",
        "landscape photography",
        "urban architecture",
        "animals in nature"
    ]
    
    success_count = 0
    
    for query in test_queries:
        try:
            print(f"\n   Testing query: '{query}'")
            
            response = requests.post(
                f"{BACKEND_URL}/api/search/text",
                json={
                    'query': query,
                    'top_k': 5,
                    'similarity_threshold': 0.1
                },
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                results = data.get('results', [])
                print(f"   Found {len(results)} results")
                
                if results:
                    print(f"   Top result: {results[0]['filename']} (similarity: {results[0]['similarity_score']:.3f})")
                
                success_count += 1
                
            else:
                print(f"   Query failed: {response.status_code}")
                try:
                    error_data = response.json()
                    print(f"   Error: {error_data}")
                except:
                    print(f"   Response: {response.text}")
                    
        except Exception as e:
            print(f"   Query '{query}' failed: {e}")
    
    print(f"\nText search results: {success_count}/{len(test_queries)} queries successful")
    return success_count == len(test_queries)

def test_advanced_text_search():
    #Test advanced text search with filtering
    print("\nTesting advanced text search...")
    
    try:
        # First get available categories
        cat_response = requests.get(f"{BACKEND_URL}/api/analytics/categories", timeout=10)
        categories = []
        
        if cat_response.status_code == 200:
            cat_data = cat_response.json()
            categories = [cat['category'] for cat in cat_data.get('categories', [])][:3]  #test with first 3 categories
        
        if not categories:
            print("   No categories available for filtering test")
            categories = [None]  #test without category filter
        
        test_cases = [
            {
                'query': 'outdoor scenery',
                'category_filter': categories[0] if categories[0] else None,
                'confidence_threshold': 0.15
            },
            {
                'query': 'people in photos',
                'category_filter': None,
                'confidence_threshold': 0.2
            }
        ]
        
        success_count = 0
        
        for test_case in test_cases:
            try:
                print(f"   Testing: '{test_case['query']}' with category '{test_case['category_filter']}'")
                
                response = requests.post(
                    f"{BACKEND_URL}/api/search/text/advanced",
                    json={
                        'query': test_case['query'],
                        'top_k': 5,
                        'category_filter': test_case['category_filter'],
                        'confidence_threshold': test_case['confidence_threshold']
                    },
                    timeout=30
                )
                
                if response.status_code == 200:
                    data = response.json()
                    results = data.get('results', [])
                    metadata = data.get('metadata', {})
                    
                    print(f"    Found {len(results)} results in {metadata.get('search_time_ms', 0)}ms")
                    success_count += 1
                    
                else:
                    print(f"   Advanced search failed: {response.status_code}")
                    
            except Exception as e:
                print(f"   Advanced search case failed: {e}")
        
        print(f"Advanced text search: {success_count}/{len(test_cases)} cases successful")
        return success_count > 0
        
    except Exception as e:
        print(f"Advanced text search test failed: {e}")
        return False

def test_search_suggestions():
    #test text search suggestions
    print("\nTesting search suggestions...")
    
    test_queries = ['photo', 'sunset', 'people', 'nature']
    success_count = 0
    
    for query in test_queries:
        try:
            response = requests.get(
                f"{BACKEND_URL}/api/search/text/suggestions?q={query}",
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                suggestions = data.get('suggestions', [])
                print(f"   Query '{query}': {len(suggestions)} suggestions")
                
                if suggestions:
                    print(f"   Top suggestions: {suggestions[:3]}")
                
                success_count += 1
                
            else:
                print(f"   Suggestions for '{query}' failed: {response.status_code}")
                
        except Exception as e:
            print(f"   Suggestions for '{query}' failed: {e}")
    
    print(f"Search suggestions: {success_count}/{len(test_queries)} queries successful")
    return success_count > 0

def test_text_search_integration():
    #test complete text search integration"""
    print("\nTesting complete text search integration...")
    
    try:
        #test the complete flow
        test_query = "a beautiful landscape photo"
        
        print(f"   1. Checking CLIP embeddings status...")
        status_response = requests.get(f"{BACKEND_URL}/api/embeddings/clip/status", timeout=10)
        
        if status_response.status_code != 200:
            print("   Status check failed")
            return False
        
        status_data = status_response.json()
        
        if not status_data.get('text_search_ready', False):
            print("   Text search not ready, generating embeddings...")
            
            gen_response = requests.post(
                f"{BACKEND_URL}/api/embeddings/clip/generate",
                json={'force_regenerate': False},
                timeout=120
            )
            
            if gen_response.status_code != 200:
                print("Failed to generate embeddings")
                return False
    
            time.sleep(2)
        
        print(f"   2. Performing text search...")
        search_response = requests.post(
            f"{BACKEND_URL}/api/search/text",
            json={
                'query': test_query,
                'top_k': 5,
                'similarity_threshold': 0.1
            },
            timeout=30
        )
        
        if search_response.status_code != 200:
            print(f"   Text search failed: {search_response.status_code}")
            return False
        
        search_data = search_response.json()
        results = search_data.get('results', [])
        
        print(f"   3. Got {len(results)} results")
        
        if results:
            print(f"   4. Top result: {results[0]['filename']} (similarity: {results[0]['similarity_score']:.3f})")
            
            # Check result structure
            required_fields = ['filename', 'similarity_score', 'rank']
            missing_fields = [field for field in required_fields if field not in results[0]]
            
            if missing_fields:
                print(f"   Missing fields in result: {missing_fields}")
                return False
            
            print("   Result structure is correct")
        
        print("    Complete text search integration successful")
        return True
        
    except Exception as e:
        print(f"   Integration test failed: {e}")
        return False

def run_text_search_tests():
    #run all text search tests
    print("Zero-shot Text Search Tests")
    print("=" * 50)
    
    tests = [
        ("CLIP Embeddings Status", test_clip_embeddings_status),
        ("CLIP Embeddings Generation", test_generate_clip_embeddings),
        ("Basic Text Search", test_text_search),
        ("Advanced Text Search", test_advanced_text_search),
        ("Search Suggestions", test_search_suggestions),
        ("Text Search Integration", test_text_search_integration)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n▶ Running: {test_name}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f" {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nTotal: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n All text search tests passed!")
        print("Zero-shot search is working correctly.")
        print("\nYou can now:")
        print("  - Search for images using natural language")
        print("  - Use queries like 'a photo of a sunset over mountains'")
        print("  - Filter results by category")
        print("  - Get search suggestions as you type")
    else:
        print(f"\n {len(results) - passed} tests failed.")
        print("Check the error messages above and ensure:")
        print("  - Backend server is running on localhost:5000")
        print("  - Images are uploaded and processed")
        print("  - CLIP embeddings are generated")
    
    return passed == len(results)

if __name__ == "__main__":
    success = run_text_search_tests()
    sys.exit(0 if success else 1)
