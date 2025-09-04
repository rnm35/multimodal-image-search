import cv2
import numpy as np
import sqlite3
import os
import json
import logging
from PIL import Image
from sklearn.cluster import KMeans
from typing import List, Dict, Any, Tuple, Optional
import webcolors

#configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ColourAnalyzer:
    #colour analysis system for extracting dominant colours and enabling colour-based filtering
    
    def __init__(self, n_colours=5):
        #initialise colour analyzer
        self.n_colours = n_colours
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        self.db_path = os.path.join(self.base_dir, "data", "image_metadata.db")
        self.processed_dir = os.path.join(self.base_dir, "data", "processed")
        
        logger.info(f"Initializing colour analyzer with {n_colours} dominant colours")
    
    def extract_dominant_colours(self, image_path: str, n_colours: Optional[int] = None) -> List[Dict[str, Any]]:
        #extract dominant colours from an image using k-means clustering
        if n_colours is None:
            n_colours = self.n_colours
            
        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")
            
            logger.debug(f"Extracting dominant colours from: {image_path}")
            
            #load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            #convert from bgr to rgb
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            #reshape image to be a list of pixels
            pixels = image.reshape((-1, 3))
            
            #remove very dark and very bright pixels to focus on meaningful colours
            mask = np.logical_and(
                np.sum(pixels, axis=1) > 30,  #not too dark
                np.sum(pixels, axis=1) < 720  #not too bright (255*3=765)
            )
            filtered_pixels = pixels[mask]
            
            if len(filtered_pixels) < n_colours:
                #fallback to all pixels if filtering removes too many
                filtered_pixels = pixels
            
            #apply k-means clustering to find dominant colours
            kmeans = KMeans(n_clusters=n_colours, random_state=42, n_init=10)
            kmeans.fit(filtered_pixels)
            
            colours = kmeans.cluster_centers_
            labels = kmeans.labels_
            
            #calculate colour percentages
            label_counts = np.bincount(labels)
            percentages = label_counts / len(labels)
            
            #create colour information
            dominant_colours = []
            for i, (colour, percentage) in enumerate(zip(colours, percentages)):
                rgb = tuple(map(int, colour))
                hex_colour = self.rgb_to_hex(rgb)
                colour_name = self.get_colour_name(rgb)
                
                dominant_colours.append({
                    'rank': i + 1,
                    'rgb': rgb,
                    'hex': hex_colour,
                    'percentage': float(percentage * 100),
                    'colour_name': colour_name
                })
            
            #sort by percentage (most dominant first)
            dominant_colours.sort(key=lambda x: x['percentage'], reverse=True)
            
            #update ranks after sorting
            for i, colour_info in enumerate(dominant_colours):
                colour_info['rank'] = i + 1
            
            logger.debug(f"Extracted {len(dominant_colours)} dominant colours")
            return dominant_colours
            
        except Exception as e:
            logger.error(f"Failed to extract colours from {image_path}: {e}")
            raise Exception(f"colour extraction failed: {str(e)}")
    
    def rgb_to_hex(self, rgb: Tuple[int, int, int]) -> str:
        #convert rgb tuple to hex string
        return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    
    def hex_to_rgb(self, hex_colour: str) -> Tuple[int, int, int]:
        #convert hex string to rgb tuple
        hex_colour = hex_colour.lstrip('#')
        return tuple(int(hex_colour[i:i+2], 16) for i in (0, 2, 4))
    
    def get_colour_name(self, rgb: Tuple[int, int, int]) -> str:
        #get closest css colour name for rgb values
        try:
            #try to get exact match first
            return webcolors.rgb_to_name(rgb)
        except ValueError:
            #find closest colour name
            min_colours = {}
            for key, name in webcolors.CSS3_HEX_TO_NAMES.items():
                r_c, g_c, b_c = webcolors.hex_to_rgb(key)
                rd = (r_c - rgb[0]) ** 2
                gd = (g_c - rgb[1]) ** 2
                bd = (b_c - rgb[2]) ** 2
                min_colours[(rd + gd + bd)] = name
            
            closest_name = min_colours[min(min_colours.keys())]
            return closest_name
    
    def calculate_colour_similarity(self, colour1: Tuple[int, int, int], colour2: Tuple[int, int, int]) -> float:
        #calculate similarity between two rgb colours using euclidean distance
        #returns similarity score between 0 and 1 (1 = identical)
        max_distance = np.sqrt(3 * (255 ** 2))  #maximum possible distance
        distance = np.sqrt(sum((c1 - c2) ** 2 for c1, c2 in zip(colour1, colour2)))
        similarity = 1 - (distance / max_distance)
        return similarity
    
    def get_colour_palette(self, colours: List[Dict[str, Any]]) -> str:
        #generate a simple text representation of colour palette
        palette_names = [colour['colour_name'] for colour in colours[:3]]  #top 3 colours
        return ', '.join(palette_names)
    
    def analyze_image_colours(self, image_path: str) -> Dict[str, Any]:
        #complete colour analysis for an image
        try:
            dominant_colours = self.extract_dominant_colours(image_path)
            
            if not dominant_colours:
                return {
                    'dominant_colours': [],
                    'primary_colour': None,
                    'colour_palette': '',
                    'colour_diversity': 0.0
                }
            
            #primary colour (most dominant)
            primary_colour = dominant_colours[0]
            
            #colour palette description
            colour_palette = self.get_colour_palette(dominant_colours)
            
            #calculate colour diversity (how varied the colours are)
            colour_diversity = self.calculate_colour_diversity(dominant_colours)
            
            return {
                'dominant_colours': dominant_colours,
                'primary_colour': primary_colour,
                'colour_palette': colour_palette,
                'colour_diversity': colour_diversity
            }
            
        except Exception as e:
            logger.error(f"colour analysis failed for {image_path}: {e}")
            return {
                'dominant_colours': [],
                'primary_colour': None,
                'colour_palette': '',
                'colour_diversity': 0.0
            }
    
    def calculate_colour_diversity(self, colours: List[Dict[str, Any]]) -> float:
        #calculate how diverse the colour palette is
        if len(colours) < 2:
            return 0.0
        
        total_similarity = 0
        comparisons = 0
        
        for i in range(len(colours)):
            for j in range(i + 1, len(colours)):
                similarity = self.calculate_colour_similarity(
                    colours[i]['rgb'], 
                    colours[j]['rgb']
                )
                total_similarity += similarity
                comparisons += 1
        
        average_similarity = total_similarity / comparisons
        diversity = 1 - average_similarity  #high similarity = low diversity
        return diversity
    
    def update_image_colours(self, image_id: int, filename: str, processed_path: str):
        #extract and store colour information for an image
        try:
            logger.info(f"Analyzing colours for: {filename}")
            
            colour_analysis = self.analyze_image_colours(processed_path)
            
            if not colour_analysis['dominant_colours']:
                logger.warning(f"No colours extracted for {filename}")
                return
            
            #store in database
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            c.execute('''
                UPDATE images SET 
                    dominant_colors = ?,
                    dominant_colours = ?,
                    colour_palette = ?,
                    colour_diversity = ?
                WHERE id = ?
            ''', (
                json.dumps(colour_analysis['dominant_colours']),
                json.dumps(colour_analysis['dominant_colours']),
                colour_analysis['colour_palette'],
                colour_analysis['colour_diversity'],
                image_id
            ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Updated colour data for {filename}: {colour_analysis['colour_palette']}")
            
        except Exception as e:
            logger.error(f"Failed to update colours for {filename}: {e}")
    
    def batch_analyze_colours(self, force_reanalyze=False):
        #analyze colours for all processed images
        logger.info("Starting batch colour analysis...")
        
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        if force_reanalyze:
            c.execute('SELECT id, filename, filepath FROM images WHERE processing_status = "completed"')
        else:
            c.execute('''
                SELECT id, filename, filepath FROM images 
                WHERE processing_status = "completed" 
                AND (dominant_colors IS NULL OR dominant_colors = "")
            ''')
        
        images = c.fetchall()
        conn.close()
        
        if not images:
            logger.info("No images need colour analysis")
            return {
                'processed_count': 0,
                'skipped_count': 0,
                'total_images': 0
            }
        
        processed_count = 0
        skipped_count = 0
        total_images = len(images)
        
        for image_id, filename, filepath in images:
            try:
                #find processed image path
                base_name = os.path.splitext(filename)[0]
                processed_filename = f"{base_name}_resized.jpg"
                processed_path = os.path.join(self.processed_dir, processed_filename)
                
                if not os.path.exists(processed_path):
                    logger.warning(f"Processed image not found: {processed_path}")
                    skipped_count += 1
                    continue
                
                self.update_image_colours(image_id, filename, processed_path)
                processed_count += 1
                
            except Exception as e:
                logger.error(f"Failed to analyze colours for {filename}: {e}")
                skipped_count += 1
                continue
        
        logger.info(f"Batch colour analysis complete: {processed_count} images processed")
        return {
            'processed_count': processed_count,
            'skipped_count': skipped_count,
            'total_images': total_images
        }
    
    def search_by_colour(self, target_colour: str, similarity_threshold: float = 0.7, top_k: int = 20) -> List[Dict[str, Any]]:
        #search for images with similar dominant colours
        try:
            #parse target colour
            if target_colour.startswith('#'):
                target_rgb = self.hex_to_rgb(target_colour)
            else:
                #assume it's a colour name
                try:
                    target_rgb = webcolors.name_to_rgb(target_colour.lower())
                except ValueError:
                    raise ValueError(f"Invalid colour: {target_colour}")
            
            logger.info(f"Searching for images with colour similar to {target_colour} (RGB: {target_rgb})")
            
            #get all images with colour data
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            c.execute('''
                SELECT filename, filepath, dominant_colours, auto_caption, primary_category
                FROM images 
                WHERE dominant_colours IS NOT NULL 
                AND dominant_colours != ""
                AND processing_status = "completed"
            ''')
            
            images = c.fetchall()
            conn.close()
            
            if not images:
                logger.warning("No images with colour data found")
                return []
            
            matches = []
            
            for filename, filepath, colours_json, caption, category in images:
                try:
                    colours = json.loads(colours_json)
                    
                    #check similarity with each dominant colour
                    best_similarity = 0
                    matching_colour = None
                    
                    for colour_info in colours:
                        similarity = self.calculate_colour_similarity(target_rgb, colour_info['rgb'])
                        if similarity > best_similarity:
                            best_similarity = similarity
                            matching_colour = colour_info
                    
                    #include if above threshold
                    if best_similarity >= similarity_threshold:
                        matches.append({
                            'filename': filename,
                            'filepath': filepath,
                            'colour_similarity': best_similarity,
                            'matching_colour': matching_colour,
                            'caption': caption or '',
                            'category': category or '',
                            'all_colours': colours
                        })
                
                except Exception as e:
                    logger.error(f"Error processing colour data for {filename}: {e}")
                    continue
            
            #sort by similarity
            matches.sort(key=lambda x: x['colour_similarity'], reverse=True)
            
            #limit results
            results = matches[:top_k]
            
            #add ranking
            for i, result in enumerate(results):
                result['rank'] = i + 1
            
            logger.info(f"Found {len(results)} images matching colour {target_colour}")
            return results
            
        except Exception as e:
            logger.error(f"Colour search failed for {target_colour}: {e}")
            raise Exception(f"Colour search failed: {str(e)}")
    
    def get_colour_statistics(self) -> Dict[str, Any]:
        #get statistics about colours in the database
        try:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            #count images with colour data
            c.execute('SELECT COUNT(*) FROM images WHERE dominant_colours IS NOT NULL AND dominant_colours != ""')
            images_with_colours = c.fetchone()[0]
            
            c.execute('SELECT COUNT(*) FROM images WHERE processing_status = "completed"')
            total_images = c.fetchone()[0]
            
            #get all colour data
            c.execute('SELECT dominant_colours FROM images WHERE dominant_colours IS NOT NULL AND dominant_colours != ""')
            colour_data = c.fetchall()
            
            conn.close()
            
            #analyze colour distribution
            colour_counts = {}
            total_colours = 0
            
            for (colours_json,) in colour_data:
                try:
                    colours = json.loads(colours_json)
                    for colour_info in colours:
                        colour_name = colour_info['colour_name']
                        colour_counts[colour_name] = colour_counts.get(colour_name, 0) + 1
                        total_colours += 1
                except:
                    continue
            
            #get most common colours
            common_colours = sorted(colour_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            
            return {
                'total_images': total_images,
                'images_with_colours': images_with_colours,
                'colour_coverage_percentage': (images_with_colours / total_images * 100) if total_images > 0 else 0,
                'total_unique_colours': len(colour_counts),
                'most_common_colours': common_colours,
                'average_colours_per_image': total_colours / images_with_colours if images_with_colours > 0 else 0
            }
            
        except Exception as e:
            logger.error(f"Failed to get colour statistics: {e}")
            return {}


#global instance
_colour_analyzer_instance = None

def get_colour_analyzer():
    #singleton pattern for colour analyzer
    global _colour_analyzer_instance
    
    if _colour_analyzer_instance is None:
        logger.info("Initializing global colour analyzer...")
        _colour_analyzer_instance = ColourAnalyzer()
    
    return _colour_analyzer_instance

def analyze_image_colours(image_path: str):
    #convenience function to analyze colours in an image
    analyzer = get_colour_analyzer()
    return analyzer.analyze_image_colours(image_path)

def search_by_colour(target_colour: str, similarity_threshold: float = 0.7, top_k: int = 20):
    #convenience function to search by colour
    analyzer = get_colour_analyzer()
    return analyzer.search_by_colour(target_colour, similarity_threshold, top_k)

def batch_analyze_colours(force_reanalyze=False):
    #convenience function for batch colour analysis
    analyzer = get_colour_analyzer()
    return analyzer.batch_analyze_colours(force_reanalyze)

def get_colour_statistics():
    #convenience function to get colour statistics
    analyzer = get_colour_analyzer()
    return analyzer.get_colour_statistics()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python colour_analysis.py <image_path>          # analyze single image")
        print("  python colour_analysis.py --batch              # analyze all images")
        print("  python colour_analysis.py --search <colour>     # search by colour")
        sys.exit(1)
    
    if sys.argv[1] == "--batch":
        print("Running batch colour analysis...")
        batch_analyze_colours()
        print("Batch analysis complete!")
        
    elif sys.argv[1] == "--search" and len(sys.argv) > 2:
        colour = sys.argv[2]
        print(f"Searching for images with colour: {colour}")
        results = search_by_colour(colour)
        
        for result in results:
            print(f"{result['rank']}. {result['filename']}")
            print(f"   Similarity: {result['colour_similarity']:.3f}")
            print(f"   Matching colour: {result['matching_colour']['colour_name']}")
            print()
            
    else:
        image_path = sys.argv[1]
        print(f"Analyzing colours in: {image_path}")
        
        analysis = analyze_image_colours(image_path)
        print(f"Colour palette: {analysis['colour_palette']}")
        print(f"Colour diversity: {analysis['colour_diversity']:.3f}")
        print("\nDominant colours:")
        
        for colour in analysis['dominant_colours']:
            print(f"  {colour['rank']}. {colour['colour_name']} ({colour['hex']}) - {colour['percentage']:.1f}%")