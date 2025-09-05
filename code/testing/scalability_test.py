import os
import sys
import time
import psutil
import sqlite3
import json
import statistics
from pathlib import Path
import threading
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

BACKEND_URL = "http://localhost:5000"
DB_PATH = "../data/image_metadata.db"

class ScalabilityTester:
    def __init__(self):
        self.results = {
            'test_info': {
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'system_specs': self.get_system_specs()
            },
            'database_scaling': {},
            'faiss_scaling': {},
            'memory_usage': {},
            'concurrent_performance': {}
        }
    
    def get_system_specs(self):
        #get basic system specifications
        return {
            'cpu_count': psutil.cpu_count(),
            'memory_total_gb': round(psutil.virtual_memory().total / (1024**3), 1),
            'python_version': sys.version.split()[0]
        }
    
    def test_database_scaling(self):
        #test database performance characteristics
        print("📊 Testing Database Scaling...")
        
        if not os.path.exists(DB_PATH):
            print("   Database not found")
            return
        
        try:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            
            #get current dataset statistics
            c.execute('SELECT COUNT(*) FROM images')
            total_images = c.fetchone()[0]
            
            c.execute('SELECT COUNT(*) FROM images WHERE processing_status = "completed"')
            completed_images = c.fetchone()[0]
            
            c.execute('SELECT COUNT(*) FROM images WHERE auto_caption IS NOT NULL')
            captioned_images = c.fetchone()[0]
            
            c.execute('SELECT COUNT(*) FROM images WHERE primary_category IS NOT NULL')
            classified_images = c.fetchone()[0]
            
            print(f"  Dataset size: {total_images} total, {completed_images} processed")
            
            # Test query performance with different complexity levels
            queries = {
                'simple_count': 'SELECT COUNT(*) FROM images',
                'metadata_retrieval': 'SELECT filename, auto_caption, primary_category FROM images LIMIT 20',
                'filtered_search': 'SELECT * FROM images WHERE primary_category IS NOT NULL LIMIT 10',
                'complex_aggregation': '''
                    SELECT primary_category, COUNT(*) as count, AVG(caption_confidence) as avg_conf 
                    FROM images 
                    WHERE primary_category IS NOT NULL 
                    GROUP BY primary_category 
                    ORDER BY count DESC
                '''
            }
            
            query_times = {}
            for query_name, query in queries.items():
                times = []
                for _ in range(5):
                    start_time = time.time()
                    c.execute(query)
                    results = c.fetchall()
                    times.append((time.time() - start_time) * 1000)
                
                query_times[query_name] = {
                    'avg_ms': round(statistics.mean(times), 2),
                    'min_ms': round(min(times), 2),
                    'max_ms': round(max(times), 2),
                    'result_count': len(results) if results else 0
                }
                print(f"  {query_name}: {query_times[query_name]['avg_ms']}ms")
            
            # Database size analysis
            c.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = c.fetchall()
            
            db_size = os.path.getsize(DB_PATH) if os.path.exists(DB_PATH) else 0
            
            self.results['database_scaling'] = {
                'dataset_stats': {
                    'total_images': total_images,
                    'completed_images': completed_images,
                    'captioned_images': captioned_images,
                    'classified_images': classified_images
                },
                'query_performance': query_times,
                'database_size_mb': round(db_size / (1024**2), 2),
                'tables_count': len(tables),
                'images_per_mb': round(total_images / (db_size / (1024**2)), 1) if db_size > 0 else 0
            }
            
            conn.close()
            print("   Database scaling analysis completed")
            
        except Exception as e:
            print(f"   Database scaling test failed: {e}")
    
    def test_faiss_scaling(self):
        #test FAISS index performance characteristics
        print("\n🔍 Testing FAISS Index Scaling...")
        
        try:
            #check if we can import FAISS components
            from models.search import search_similar_images
            from models.build_faiss_index import ensure_index_exists
            
            #get index information
            index = ensure_index_exists()
            if index is None:
                print("   FAISS index not available")
                return
            
            index_size = index.ntotal
            print(f"  Index size: {index_size} vectors")
            
            # Test search performance with different top_k values
            test_images = self.get_test_images()
            if not test_images:
                print("   No test images available")
                return
            
            test_image = test_images[0]
            print(f"  Using test image: {Path(test_image).name}")
            
            #test different top_k values
            top_k_tests = [1, 5, 10, 20, 50]
            search_performance = {}
            
            for k in top_k_tests:
                times = []
                for _ in range(3):  # 3 iterations per test
                    start_time = time.time()
                    try:
                        results = search_similar_images(test_image, top_k=k)
                        search_time = (time.time() - start_time) * 1000
                        times.append(search_time)
                        print(f"  top_k={k}: {search_time:.1f}ms ({len(results)} results)")
                    except Exception as e:
                        print(f"  top_k={k}: Failed - {e}")
                
                if times:
                    search_performance[f'top_k_{k}'] = {
                        'avg_ms': round(statistics.mean(times), 2),
                        'min_ms': round(min(times), 2),
                        'max_ms': round(max(times), 2)
                    }
            
            #calculate theoretical scaling metrics
            vector_dimension = 2048  # ResNet50 features
            index_memory_mb = (index_size * vector_dimension * 4) / (1024**2)  #4 bytes per float
            
            self.results['faiss_scaling'] = {
                'current_index_size': index_size,
                'vector_dimension': vector_dimension,
                'estimated_memory_mb': round(index_memory_mb, 2),
                'search_performance': search_performance,
                'scaling_projections': {
                    '1k_images': round(index_memory_mb * (1000 / max(index_size, 1)), 2),
                    '10k_images': round(index_memory_mb * (10000 / max(index_size, 1)), 2),
                    '100k_images': round(index_memory_mb * (100000 / max(index_size, 1)), 2)
                }
            }
            
            print("   FAISS scaling analysis completed")
            
        except Exception as e:
            print(f"   FAISS scaling test failed: {e}")
    
    def test_memory_usage_patterns(self):
        #test memory usage during different operations
        print("\nTesting Memory Usage Patterns...")
        
        def monitor_memory(duration=10):
            #monitor memory usage for specified duration
            memory_readings = []
            start_time = time.time()
            
            while time.time() - start_time < duration:
                memory_info = psutil.virtual_memory()
                memory_readings.append({
                    'timestamp': time.time() - start_time,
                    'used_mb': round(memory_info.used / (1024**2), 1),
                    'percent': memory_info.percent
                })
                time.sleep(0.5)
            
            return memory_readings
        
        try:
            #baseline memory usage
            baseline = psutil.virtual_memory()
            print(f"  Baseline memory: {baseline.percent:.1f}% ({baseline.used/(1024**2):.0f}MB)")
            
            #test memory during search operations
            test_images = self.get_test_images()
            if test_images:
                print("  Testing memory during search operations...")
                
                def search_load():
                    for i in range(5):
                        try:
                            with open(test_images[0], 'rb') as f:
                                files = {'image': ('test.jpg', f, 'image/jpeg')}
                                requests.post(f"{BACKEND_URL}/api/search", files=files, 
                                            data={'top_k': 5}, timeout=30)
                        except:
                            pass
                        time.sleep(1)
                
                #monitor memory during search operations
                memory_thread = threading.Thread(target=search_load)
                memory_readings = []
                
                start_time = time.time()
                memory_thread.start()
                
                while memory_thread.is_alive():
                    memory_info = psutil.virtual_memory()
                    memory_readings.append(memory_info.percent)
                    time.sleep(0.5)
                
                memory_thread.join()
                
                if memory_readings:
                    self.results['memory_usage'] = {
                        'baseline_percent': baseline.percent,
                        'baseline_mb': round(baseline.used / (1024**2), 1),
                        'during_operations': {
                            'avg_percent': round(statistics.mean(memory_readings), 2),
                            'max_percent': round(max(memory_readings), 2),
                            'min_percent': round(min(memory_readings), 2)
                        },
                        'memory_increase': round(max(memory_readings) - baseline.percent, 2)
                    }
                    
                    print(f"  Average during operations: {self.results['memory_usage']['during_operations']['avg_percent']:.1f}%")
                    print(f"  Peak usage: {self.results['memory_usage']['during_operations']['max_percent']:.1f}%")
                    print(f"  Memory increase: {self.results['memory_usage']['memory_increase']:.1f}%")
            
            print("   Memory usage analysis completed")
            
        except Exception as e:
            print(f"   Memory usage test failed: {e}")
    
    def test_concurrent_performance(self):
        #test basic concurrent request handling
        print("\nTesting Concurrent Performance...")
        
        test_images = self.get_test_images()
        if not test_images:
            print("   No test images available")
            return
        
        def single_request():
            #perform a single search request
            try:
                start_time = time.time()
                with open(test_images[0], 'rb') as f:
                    files = {'image': ('test.jpg', f, 'image/jpeg')}
                    response = requests.post(f"{BACKEND_URL}/api/search", files=files, 
                                           data={'top_k': 5}, timeout=30)
                
                if response.status_code == 200:
                    return (time.time() - start_time) * 1000, True
                else:
                    return None, False
            except:
                return None, False
        
        #test sequential vs concurrent (simulated)
        print("  Testing sequential requests...")
        sequential_times = []
        for i in range(3):
            response_time, success = single_request()
            if success:
                sequential_times.append(response_time)
                print(f"    Request {i+1}: {response_time:.1f}ms")
        
        #simple concurrent simulation (2 requests with small delay)
        print("  Testing overlapping requests...")
        concurrent_times = []
        
        def concurrent_request(results_list, index):
            response_time, success = single_request()
            if success:
                results_list.append(response_time)
                print(f"    Concurrent request {index}: {response_time:.1f}ms")
        
        #start 2 requests with slight delay
        threads = []
        for i in range(2):
            thread = threading.Thread(target=concurrent_request, args=(concurrent_times, i+1))
            threads.append(thread)
            thread.start()
            time.sleep(0.1)  #small delay between starts
        
        for thread in threads:
            thread.join()
        
        if sequential_times and concurrent_times:
            self.results['concurrent_performance'] = {
                'sequential_avg_ms': round(statistics.mean(sequential_times), 2),
                'concurrent_avg_ms': round(statistics.mean(concurrent_times), 2),
                'performance_impact': round(
                    (statistics.mean(concurrent_times) - statistics.mean(sequential_times)) / 
                    statistics.mean(sequential_times) * 100, 1
                ),
                'concurrent_requests_tested': len(concurrent_times)
            }
            
            print(f"  Sequential average: {self.results['concurrent_performance']['sequential_avg_ms']}ms")
            print(f"  Concurrent average: {self.results['concurrent_performance']['concurrent_avg_ms']}ms")
            print(f"  Performance impact: {self.results['concurrent_performance']['performance_impact']}%")
        
        print("   Concurrent performance analysis completed")
    
    def get_test_images(self):
        #get list of available test images
        test_dirs = ["../data/processed", "../../data/processed", "code/data/processed"]
        
        for test_dir in test_dirs:
            test_path = Path(test_dir)
            if test_path.exists():
                images = list(test_path.glob("*_resized.jpg"))
                if images:
                    return [str(img) for img in images[:3]]
        return []
    
    def run_all_tests(self):
        #run all scalability tests
        print("Scalability Analysis Testing")
        print("=" * 50)
        
        #check backend connectivity
        try:
            response = requests.get(f"{BACKEND_URL}/api/ping", timeout=5)
            if response.status_code != 200:
                print("Backend not responding. Some tests will be skipped.")
            else:
                print("Backend is running")
        except:
            print("Backend not accessible. API tests will be skipped.")
        
        # Run all tests
        self.test_database_scaling()
        self.test_faiss_scaling()
        self.test_memory_usage_patterns()
        self.test_concurrent_performance()
        
        # Save results
        self.save_results()
        self.print_summary()
    
    def save_results(self):
        #save test results to file
        try:
            with open('scalability_test_results.json', 'w') as f:
                json.dump(self.results, f, indent=2)
            print(f"\nResults saved to scalability_test_results.json")
        except Exception as e:
            print(f"\nFailed to save results: {e}")
    
    def print_summary(self):
        #print test summary
        print("\n" + "=" * 50)
        print("SCALABILITY ANALYSIS SUMMARY")
        print("=" * 50)
        
        # database scaling summary
        if 'dataset_stats' in self.results['database_scaling']:
            ds = self.results['database_scaling']['dataset_stats']
            db_size = self.results['database_scaling'].get('database_size_mb', 0)
            print(f"   Database Scaling:")
            print(f"   Dataset Size: {ds['total_images']} images")
            print(f"   Database Size: {db_size} MB")
            print(f"   Storage Efficiency: {self.results['database_scaling'].get('images_per_mb', 0)} images/MB")
        
        # faiss scaling summary
        if 'current_index_size' in self.results['faiss_scaling']:
            fs = self.results['faiss_scaling']
            print(f"   FAISS Index Scaling:")
            print(f"   Current Index: {fs['current_index_size']} vectors")
            print(f"   Memory Usage: {fs['estimated_memory_mb']} MB")
            print(f"   Projected 10K images: {fs['scaling_projections']['10k_images']} MB")
        
        # memory usage summary
        if 'baseline_percent' in self.results['memory_usage']:
            mu = self.results['memory_usage']
            print(f"   Memory Usage:")
            print(f"   Baseline: {mu['baseline_percent']:.1f}%")
            print(f"   During Operations: {mu['during_operations']['avg_percent']:.1f}%")
            print(f"   Peak Increase: {mu['memory_increase']:.1f}%")
        
        # concurrent performance summary
        if 'sequential_avg_ms' in self.results['concurrent_performance']:
            cp = self.results['concurrent_performance']
            print(f"   Concurrent Performance:")
            print(f"   Sequential: {cp['sequential_avg_ms']}ms")
            print(f"   Concurrent: {cp['concurrent_avg_ms']}ms")
            print(f"   Impact: {cp['performance_impact']}%")
        
        print("\n Scalability analysis completed!")

def main():
    tester = ScalabilityTester()
    tester.run_all_tests()

if __name__ == "__main__":
    main()
