#test script for precision@k evaluation functionality
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

def test_advanced_search():
    print("Testing Advanced Search Functionality")
    print("=" * 50)
    
    try:
        from models.advanced_search import AdvancedImageSearcher
        #initialise searcher
        searcher = AdvancedImageSearcher()
        print("Advanced searcher initialized successfully")
        
        #test basic search
        test_image = "data/processed/0_resized.jpg"
        if os.path.exists(test_image):
            print(f"\nTesting search with: {test_image}")
            
            #test 1: basic advanced search
            result = searcher.search_with_filters(
                test_image,
                top_k=5,
                similarity_threshold=0.1
            )
            
            print(f"Basic search: {len(result['results'])} results in {result['metadata']['search_time_ms']}ms")
            
            #test 2: search with category filter (if categories exist)
            result_cat = searcher.search_with_filters(
                test_image,
                top_k=10,
                category_filter="outdoor"  # example category
            )
            
            print(f"Category search: {len(result_cat['results'])} results")
            
            # test 3: search with confidence threshold
            result_conf = searcher.search_with_filters(
                test_image,
                top_k=10,
                confidence_threshold=0.5
            )
            
            print(f"Confidence search: {len(result_conf['results'])} results")
            
            return True
        else:
            print(f"Test image not found: {test_image}")
            return False
            
    except Exception as e:
        print(f"Advanced search test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_precision_evaluation():
    #test precision@k evaluation
    print("\nTesting Precision@K Evaluation")
    print("=" * 50)
    
    try:
        from models.advanced_search import AdvancedImageSearcher, PrecisionAtKEvaluator
        #initialise components
        searcher = AdvancedImageSearcher()
        evaluator = PrecisionAtKEvaluator(searcher)
        print("Evaluator initialized successfully")
        
        #create ground truth from categories
        print("\nCreating ground truth from categories...")
        ground_truth = evaluator.create_ground_truth_from_categories(limit_per_category=5)
        
        if not ground_truth:
            print("No ground truth created - need categorized images")
            return False
        
        print(f"Ground truth created: {len(ground_truth)} query images")
        
        #select a small sample for testing
        test_queries = list(ground_truth.keys())[:5]  #test with 5 queries
        test_query_paths = []
        
        for query_img in test_queries:
            query_path = f"data/processed/{query_img}"
            if os.path.exists(query_path):
                test_query_paths.append(query_path)
        
        if not test_query_paths:
            print("No test query images found")
            return False
        
        print(f"Testing with {len(test_query_paths)} queries")
        
        #run evaluation
        print("\nRunning Precision@K evaluation...")
        start_time = time.time()
        
        evaluation_result = evaluator.evaluate_precision_at_k(
            test_query_paths,
            ground_truth,
            k_values=[1, 3, 5]
        )
        
        eval_time = time.time() - start_time
        #display results
        print(f"\nEvaluation Results (completed in {eval_time:.2f}s):")
        for k, precision in evaluation_result['average_precisions'].items():
            print(f"  Precision@{k}: {precision:.4f} ({precision*100:.2f}%)")
        
        #generate and display report
        report = evaluator.generate_evaluation_report(evaluation_result)
        print(f"\nDetailed Report:")
        print(report)
        
        return True
        
    except Exception as e:
        print(f"Precision evaluation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_api_integration():
    #test api integration with advanced search
    print("\nTesting API Integration")
    print("=" * 50)
    
    try:
        #test convenience functions
        from models.advanced_search import search_with_advanced_filters, evaluate_system_precision
        
        #test 1: advanced search convenience function
        test_image = "data/processed/0_resized.jpg"
        if os.path.exists(test_image):
            print(f"Testing convenience function with: {test_image}")
            
            result = search_with_advanced_filters(
                test_image,
                top_k=3,
                similarity_threshold=0.2
            )
            
            print(f" Convenience search: {len(result['results'])} results")
            
        #test 2: system evaluation convenience function
        print("\nTesting system evaluation convenience function...")
        
        eval_result = evaluate_system_precision(sample_size=3)  #small sample
        
        print(f"System evaluation completed")
        print(f"Sample results: P@1={eval_result['average_precisions'][1]:.3f}, P@3={eval_result['average_precisions'][3]:.3f}")
        
        return True
        
    except Exception as e:
        print(f"API integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_database_integration():
    #test database integration for advanced features
    print("\n Testing Database Integration")
    print("=" * 50)
    
    try:
        import sqlite3
        from models.advanced_search import AdvancedImageSearcher
        
        searcher = AdvancedImageSearcher()
        
        #check database structure
        conn = sqlite3.connect(searcher.db_path)
        c = conn.cursor()
        
        #test 1: check for required columns
        c.execute("PRAGMA table_info(images)")
        columns = [row[1] for row in c.fetchall()]
        
        required_columns = [
            'primary_category', 'classification_tags', 'classification_confidence',
            'auto_caption', 'manual_caption', 'caption_confidence'
        ]
        
        missing_columns = [col for col in required_columns if col not in columns]
        
        if missing_columns:
            print(f"Missing database columns: {missing_columns}")
        else:
            print("All required database columns present")
        
        # test 2: check data availability
        c.execute('SELECT COUNT(*) FROM images')
        total_images = c.fetchone()[0]
        
        c.execute('SELECT COUNT(*) FROM images WHERE primary_category IS NOT NULL')
        categorized_images = c.fetchone()[0]
        
        c.execute('SELECT COUNT(*) FROM images WHERE auto_caption IS NOT NULL')
        captioned_images = c.fetchone()[0]
        
        print(f"Database statistics:")
        print(f"  Total images: {total_images}")
        print(f"  Categorized images: {categorized_images} ({100*categorized_images/total_images:.1f}%)")
        print(f"  Captioned images: {captioned_images} ({100*captioned_images/total_images:.1f}%)")
        
        #test 3: sample some categories
        c.execute('''
            SELECT primary_category, COUNT(*) 
            FROM images 
            WHERE primary_category IS NOT NULL 
            GROUP BY primary_category 
            ORDER BY COUNT(*) DESC 
            LIMIT 5
        ''')
        
        categories = c.fetchall()
        if categories:
            print(f"Top categories:")
            for cat, count in categories:
                print(f"  {cat}: {count} images")
        else:
            print("No categories found in database")
        
        conn.close()
        
        return len(missing_columns) == 0 and total_images > 0
        
    except Exception as e:
        print(f"Database integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    #run all tests
    print("Advanced Search & Precision@K Evaluation Tests")
    print("=" * 60)
    
    tests = [
        ("Database Integration", test_database_integration),
        ("Advanced Search", test_advanced_search),
        ("Precision@K Evaluation", test_precision_evaluation),
        ("API Integration", test_api_integration)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n▶Running: {test_name}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f" {test_name} crashed: {e}")
            results.append((test_name, False))
    
    #summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nTotal: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\nAll tests passed. Advanced search and evaluation are ready.")
    else:
        print(f"\n {len(results) - passed} tests failed. Check the issues above.")
    
    return passed == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

