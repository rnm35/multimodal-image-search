import os
import sys
import requests
import json
import time
from pathlib import Path

#add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

BACKEND_URL = "http://localhost:5000"

def test_colour_analysis():
    #test colour analysis for a single image
    print("testing colour analysis...")
    
    #find a test image
    test_image_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
    test_images = [f for f in os.listdir(test_image_dir) if f.endswith('_resized.jpg')]
    
    if not test_images:
        print("No test images found in processed directory")
        return False
    
    test_image = os.path.join(test_image_dir, test_images[0])
    
    try:
        response = requests.post(
            f"{BACKEND_URL}/api/colours/analyze",
            json={'image_path': test_image},
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            colours = data.get('dominant_colours', [])
            palette = data.get('colour_palette', '')
            diversity = data.get('colour_diversity', 0)
            
            print(f"colour analysis works")
            print(f"found {len(colours)} dominant colours")
            print(f"colour palette: {palette}")
            print(f"colour diversity: {diversity:.3f}")
            
            if colours:
                print(f"top colour: {colours[0]['colour_name']} ({colours[0]['hex']}) - {colours[0]['percentage']:.1f}%")
            
            return True
        else:
            print(f"colour analysis failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"colour analysis test failed: {e}")
        return False

def test_batch_colour_analysis():
    #test batch colour analysis
    print("\ntesting batch colour analysis...")
    
    try:
        response = requests.post(
            f"{BACKEND_URL}/api/colours/batch",
            json={'force_reanalyze': False},
            timeout=120
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"batch colour analysis works: {data['message']}")
            return True
        else:
            print(f"batch colour analysis failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"batch colour analysis test failed: {e}")
        return False

def test_colour_search():
    #test colour-based search
    print("\ntesting colour search...")
    
    test_colours = [
        '#ff0000',  # red
        'blue',     # colour name
        '#00ff00',  # green
        'yellow'    # colour name
    ]
    
    success_count = 0
    
    for colour in test_colours:
        try:
            print(f"\n   testing colour: {colour}")
            
            response = requests.post(
                f"{BACKEND_URL}/api/search/colour",
                json={
                    'colour': colour,
                    'similarity_threshold': 0.6,
                    'top_k': 10
                },
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                results = data.get('results', [])
                target_colour = data.get('target_colour', colour)
                
                print(f"found {len(results)} results for {target_colour}")
                
                if results:
                    top_result = results[0]
                    print(f"   top result: {top_result['filename']} (similarity: {top_result['colour_similarity']:.3f})")
                    if 'matching_colour' in top_result:
                        print(f"   matching colour: {top_result['matching_colour']['colour_name']}")
                
                success_count += 1
                
            else:
                print(f"colour search failed: {response.status_code}")
                
        except Exception as e:
            print(f"colour search for {colour} failed: {e}")
    
    print(f"\ncolour search results: {success_count}/{len(test_colours)} colours successful")
    return success_count > 0

def test_colour_statistics():
    #test colour statistics endpoint
    print("\ntesting colour statistics...")
    
    try:
        response = requests.get(f"{BACKEND_URL}/api/colours/statistics", timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            stats = data.get('statistics', {})
            
            total_images = stats.get('total_images', 0)
            with_colours = stats.get('images_with_colours', 0)
            coverage = stats.get('colour_coverage_percentage', 0)
            common_colours = stats.get('most_common_colours', [])
            
            print(f"colour statistics work")
            print(f"   total images: {total_images}")
            print(f"   with colour data: {with_colours} ({coverage:.1f}%)")
            print(f"   most common colours: {len(common_colours)}")
            
            if common_colours:
                print(f"   top colours: {', '.join([f'{name} ({count})' for name, count in common_colours[:5]])}")
            
            return True
        else:
            print(f"colour statistics failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"colour statistics test failed: {e}")
        return False

def test_image_colour_palette():
    #test getting colour palette for specific image
    print("\ntesting image colour palette...")
    
    #get list of images first
    try:
        response = requests.get(f"{BACKEND_URL}/api/analytics/images", timeout=10)
        if response.status_code != 200:
            print("could not get image list")
            return False
        
        images = response.json().get('images', [])
        if not images:
            print("no images found in database")
            return False
        
        test_filename = images[0]['filename']
        
        response = requests.get(
            f"{BACKEND_URL}/api/colours/palette/{test_filename}",
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            colours = data.get('dominant_colours', [])
            palette = data.get('colour_palette', '')
            diversity = data.get('colour_diversity', 0)
            
            print(f"image colour palette works")
            print(f"   image: {test_filename}")
            print(f"   colours: {len(colours)}")
            print(f"   palette: {palette}")
            print(f"   diversity: {diversity:.3f}")
            
            return True
        else:
            print(f"image colour palette failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"image colour palette test failed: {e}")
        return False

def test_colour_filtering_integration():
    #test complete colour filtering integration
    print("\ntesting complete colour filtering integration...")
    
    try:
        #step 1: check if we have colour data
        stats_response = requests.get(f"{BACKEND_URL}/api/colours/statistics", timeout=10)
        
        if stats_response.status_code != 200:
            print(" failed to get colour statistics")
            return False
        
        stats = stats_response.json().get('statistics', {})
        images_with_colours = stats.get('images_with_colours', 0)
        
        if images_with_colours == 0:
            print("   no images with colour data, running batch analysis...")
            
            batch_response = requests.post(
                f"{BACKEND_URL}/api/colours/batch",
                json={'force_reanalyze': False},
                timeout=120
            )
            
            if batch_response.status_code != 200:
                print("   failed to generate colour data")
                return False
            
            time.sleep(2)  # wait for processing
        
        #step 2: perform colour search
        print("   performing colour search for red images...")
        
        search_response = requests.post(
            f"{BACKEND_URL}/api/search/colour",
            json={
                'colour': '#ff0000',
                'similarity_threshold': 0.5,
                'top_k': 5
            },
            timeout=30
        )
        
        if search_response.status_code != 200:
            print("   colour search failed")
            return False
        
        search_data = search_response.json()
        results = search_data.get('results', [])
        
        print(f"   found {len(results)} red-ish images")
        
        #step 3: verify result structure
        if results:
            result = results[0]
            required_fields = ['filename', 'colour_similarity', 'matching_colour', 'all_colours']
            missing_fields = [field for field in required_fields if field not in result]
            
            if missing_fields:
                print(f"   missing fields in result: {missing_fields}")
                return False
            
            print(f"   top result: {result['filename']} (similarity: {result['colour_similarity']:.3f})")
            print(f"   matching colour: {result['matching_colour']['colour_name']}")
            print(f"   total colours in image: {len(result['all_colours'])}")
        
        print("   complete colour filtering integration successful")
        return True
        
    except Exception as e:
        print(f"   integration test failed: {e}")
        return False

def run_colour_filtering_tests():
    #run all colour filtering tests
    print("colour-based filtering tests")
    print("=" * 50)
    
    tests = [
        ("colour analysis", test_colour_analysis),
        ("batch colour analysis", test_batch_colour_analysis),
        ("colour search", test_colour_search),
        ("colour statistics", test_colour_statistics),
        ("image colour palette", test_image_colour_palette),
        ("colour filtering integration", test_colour_filtering_integration)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n▶ running: {test_name}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"{test_name} crashed: {e}")
            results.append((test_name, False))
    
    #summary
    print("\n" + "=" * 50)
    print("test summary")
    print("=" * 50)
    
    passed = 0  
    for test_name, result in results:
        status = "pass" if result else " fail"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\ntotal: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n all colour filtering tests passed!")
        print("colour-based filtering is working correctly.")
        print("\nyou can now:")
        print("  - search for images by dominant colours")
        print("  - use hex codes like #ff0000 or colour names like 'red'")
        print("  - view colour palettes and statistics")
        print("  - filter results by colour similarity")
    else:
        print(f"\n  {len(results) - passed} tests failed.")
        print("check the error messages above and ensure:")
        print("  - backend server is running on localhost:5000")
        print("  - images are uploaded and processed")
        print("  - required dependencies are installed (opencv, sklearn, webcolours)")
    
    return passed == len(results)

if __name__ == "__main__":
    success = run_colour_filtering_tests()
    sys.exit(0 if success else 1)


