import os
import sys

#fix openmp conflict on windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from models.gradcam import generate_gradcam, explain_similarity_search
import glob

def test_single_gradcam():
    #test generating grad-cam for a single image
    print("=== Testing Single Grad-CAM Generation ===")
    
    #find a processed image to test with
    processed_dir = os.path.join('..', 'data', 'processed')
    image_files = glob.glob(os.path.join(processed_dir, '*_resized.jpg'))
    
    if not image_files:
        print("No processed images found. Please upload some images first.")
        return False
    
    test_image = image_files[0]
    print(f"Testing with image: {test_image}")
    
    #create output directory
    output_dir = os.path.join('..', 'data', 'gradcam')
    os.makedirs(output_dir, exist_ok=True)
    
    #generate output path
    image_name = os.path.splitext(os.path.basename(test_image))[0]
    output_path = os.path.join(output_dir, f"{image_name}_test_gradcam.jpg")
    
    try:
        #generate gradcam
        print("Generating Grad-CAM...")
        result = generate_gradcam(test_image, save_path=output_path)
        
        if 'error' in result:
            print(f"Grad-CAM generation failed: {result['error']}")
            return False
        
        print(f"   Grad-CAM generated successfully!")
        print(f"   Output saved to: {output_path}")
        print(f"   Confidence: {result.get('confidence', 0.0):.3f}")
        print(f"   Target layer: {result.get('target_layer', 'unknown')}")
        print(f"   Heatmap shape: {result.get('heatmap_shape', 'unknown')}")
        
        return True
        
    except Exception as e:
        print(f"Error during Grad-CAM generation: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_search_explanation():
    #test generating search explanations
    print("\n=== Testing Search Explanation ===")
    #find multiple processed images
    processed_dir = os.path.join('..', 'data', 'processed')
    image_files = glob.glob(os.path.join(processed_dir, '*_resized.jpg'))
    
    if len(image_files) < 2:
        print("Need at least 2 processed images for search explanation test.")
        return False
    
    query_image = image_files[0]
    similar_images = image_files[1:min(4, len(image_files))]  #take up to 3 similar images
    
    print(f"Query image: {query_image}")
    print(f"Similar images: {similar_images}")
    
    #create output directory
    output_dir = os.path.join('..', 'data', 'gradcam', 'test_search_explanation')
    
    try:
        #generate search explanations
        print("Generating search explanations...")
        result = explain_similarity_search(query_image, similar_images, output_dir)
        
        if 'error' in result:
            print(f"Search explanation failed: {result['error']}")
            return False
        
        print(f"   Search explanations generated successfully!")
        print(f"   Output directory: {output_dir}")
        print(f"   Explanations generated: {len(result['explanations'])}")
        
        for key, explanation in result['explanations'].items():
            if 'overlay_path' in explanation and explanation['overlay_path']:
                print(f"   - {key}: {explanation['overlay_path']}")
        
        return True
        
    except Exception as e:
        print(f"Error during search explanation: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    #Run all gradcam tests
    print("Testing Grad-CAM Functionality")
    print("=" * 50)
    
    #check for required dependencies
    try:
        import torch
        import torchvision
        import matplotlib
        import cv2
        print(f"PyTorch version: {torch.__version__}")
        print(f"Torchvision version: {torchvision.__version__}")
        print(f"Matplotlib version: {matplotlib.__version__}")
        print(f"OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Please install required packages: pip install matplotlib opencv-python-headless")
        return
    
    print("\n" + "=" * 50)
    
    #run tests
    success_count = 0
    total_tests = 2
    
    if test_single_gradcam():
        success_count += 1
    
    if test_search_explanation():
        success_count += 1
    
    print("\n" + "=" * 50)
    print(f"🏁 Test Results: {success_count}/{total_tests} tests passed")
    
    if success_count == total_tests:
        print("All Grad-CAM tests passed. The system is ready for visual explanations.")
    else:
        print("Some tests failed. Please check the error messages above.")

if __name__ == "__main__":
    main()

