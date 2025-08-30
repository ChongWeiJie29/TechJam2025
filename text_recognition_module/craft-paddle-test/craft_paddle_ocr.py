#!/usr/bin/env python3
"""
Simplified CRAFT Text Detection + PaddleOCR Text Recognition Pipeline

This implementation focuses on the essential components:
- CRAFT for text detection
- PaddleOCR for text recognition  
- Simple perspective correction for better recognition results

USAGE:
------
pip install opencv-python numpy torch paddleocr

python craft_paddle_ocr.py --input_dir ./images --output_dir ./results --langs en
"""

import argparse
import json
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Dict, Any
from collections import OrderedDict

# Import CRAFT components (assuming you have the CRAFT implementation)
try:
    import craft_utils
    import imgproc
    from craft import CRAFT
except ImportError:
    print("Please ensure CRAFT modules are available: craft_utils, imgproc, craft.py")
    exit(1)

# Import PaddleOCR
try:
    from paddleocr import PaddleOCR
except ImportError:
    print("Please install PaddleOCR: pip install paddleocr")
    exit(1)

SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

def ensure_dir(p: Path):
    """Create directory if it doesn't exist."""
    p.mkdir(parents=True, exist_ok=True)

def copyStateDict(state_dict):
    """Handle state dict format for CRAFT model loading."""
    if list(state_dict.keys())[0].startswith("module"):
        start_idx = 1
    else:
        start_idx = 0
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = ".".join(k.split(".")[start_idx:])
        new_state_dict[name] = v
    return new_state_dict

class CraftDetector:
    """CRAFT text detection wrapper."""
    
    def __init__(self, 
                 trained_model='weights/craft_mlt_25k.pth',
                 text_threshold=0.7,
                 low_text=0.4,
                 link_threshold=0.4,
                 cuda=True,
                 canvas_size=1280,
                 mag_ratio=1.5):
        
        self.text_threshold = text_threshold
        self.low_text = low_text
        self.link_threshold = link_threshold
        self.cuda = cuda and torch.cuda.is_available()
        self.canvas_size = canvas_size
        self.mag_ratio = mag_ratio
        
        # Load CRAFT model
        self.net = CRAFT()
        print(f'Loading CRAFT weights from {trained_model}')
        
        try:
            if self.cuda:
                self.net.load_state_dict(copyStateDict(torch.load(trained_model)))
                self.net = self.net.cuda() 
                self.net = torch.nn.DataParallel(self.net)
            else:
                self.net.load_state_dict(copyStateDict(torch.load(trained_model, map_location='cpu')))
            
            self.net.eval()
            print("CRAFT model loaded successfully")
        except Exception as e:
            print(f"Error loading CRAFT model: {e}")
            print("Please ensure the CRAFT model file exists at the specified path")
            raise

    def detect(self, img_bgr: np.ndarray) -> List[np.ndarray]:
        """
        Detect text regions using CRAFT.
        
        Args:
            img_bgr: Input image in BGR format
            
        Returns:
            List of polygons (4x2 arrays) representing detected text regions
        """
        # Convert BGR to RGB for CRAFT processing
        image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Resize image
        img_resized, target_ratio, size_heatmap = imgproc.resize_aspect_ratio(
            image, self.canvas_size, interpolation=cv2.INTER_LINEAR, mag_ratio=self.mag_ratio
        )
        ratio_h = ratio_w = 1 / target_ratio

        # Preprocessing
        x = imgproc.normalizeMeanVariance(img_resized)
        x = torch.from_numpy(x).permute(2, 0, 1)    # [h, w, c] to [c, h, w]
        x = x.unsqueeze(0)                          # [c, h, w] to [b, c, h, w]
        
        if self.cuda:
            x = x.cuda()

        # Forward pass
        with torch.no_grad():
            y, _ = self.net(x)

        # Make score and link map
        score_text = y[0, :, :, 0].cpu().data.numpy()
        score_link = y[0, :, :, 1].cpu().data.numpy()

        # Post-processing
        boxes, polys = craft_utils.getDetBoxes(
            score_text, score_link, self.text_threshold, 
            self.link_threshold, self.low_text, poly=False
        )

        # Coordinate adjustment
        boxes = craft_utils.adjustResultCoordinates(boxes, ratio_w, ratio_h)
        polys = craft_utils.adjustResultCoordinates(polys, ratio_w, ratio_h)
        
        # Handle None polys and convert to proper format
        result_polys = []
        for i, poly in enumerate(polys):
            if poly is None:
                poly = boxes[i]
            
            if poly is not None:
                # Ensure 4x2 shape and float32
                poly_array = np.array(poly, dtype=np.float32)
                if poly_array.shape[0] >= 4:
                    poly_array = poly_array[:4]  # Take first 4 points
                result_polys.append(poly_array)
        
        return result_polys

class PerspectiveCorrector:
    """Simple perspective correction for better OCR results."""
    
    def __init__(self, target_height=32):
        self.target_height = target_height
    
    def correct(self, img: np.ndarray, poly: np.ndarray) -> np.ndarray:
        """
        Apply perspective correction to extract text region.
        
        Args:
            img: Source image
            poly: 4x2 polygon defining text region
            
        Returns:
            Corrected image crop
        """
        # Ensure we have 4 points
        if len(poly) < 4:
            return None
            
        poly = poly[:4].astype(np.float32)
        
        # Calculate target width based on polygon dimensions
        def edge_length(p1, p2):
            return np.linalg.norm(p1 - p2)
        
        width = int(max(edge_length(poly[0], poly[1]), edge_length(poly[2], poly[3])))
        width = max(width, self.target_height * 2)  # Minimum aspect ratio
        
        # Define target rectangle
        dst_points = np.array([
            [0, 0],
            [width - 1, 0], 
            [width - 1, self.target_height - 1],
            [0, self.target_height - 1]
        ], dtype=np.float32)
        
        try:
            # Calculate perspective transformation matrix
            M = cv2.getPerspectiveTransform(poly, dst_points)
            
            # Apply transformation
            corrected = cv2.warpPerspective(img, M, (width, self.target_height))
            
            return corrected
        except Exception as e:
            print(f"Perspective correction failed: {e}")
            return None

class SimpleCraftPaddleOCR:
    """Simple pipeline combining CRAFT detection with PaddleOCR recognition."""
    
    def __init__(self, 
                 craft_model_path='weights/craft_mlt_25k.pth',
                 langs=['en'], 
                 use_gpu=False,
                 det_db_thresh=0.7):
        
        # Initialize CRAFT detector
        self.detector = CraftDetector(
            trained_model=craft_model_path,
            cuda=use_gpu,
            text_threshold=det_db_thresh
        )
        
        # Initialize perspective corrector
        self.corrector = PerspectiveCorrector(target_height=32)
        
        # Map common language codes to PaddleOCR supported languages
        lang_mapping = {
            'en': 'en',
            'zh': 'ch', 
            'ja': 'japan',
            'ko': 'korean',
            'ar': 'ar',
            'hi': 'hi',
            'ru': 'ru',
            'fr': 'fr',
            'de': 'german',
            'es': 'es',
            'pt': 'pt'
        }
        
        # Determine language for PaddleOCR
        if len(langs) == 1 and langs[0] in lang_mapping:
            ocr_lang = lang_mapping[langs[0]]
        elif 'en' in langs:
            ocr_lang = 'en'
        else:
            ocr_lang = 'ch'  # Default to Chinese (works well for many scripts)
        
        print(f"Initializing PaddleOCR with language: {ocr_lang}")
        
        try:
            # Initialize PaddleOCR - use the main PaddleOCR class
            self.ocr = PaddleOCR(
                use_angle_cls=False,    # Enable text angle classification
                lang=ocr_lang,
                text_detection_model_name='PP-OCRv5_mobile_det',
            )
            print("PaddleOCR initialized successfully")
        except Exception as e:
            print(f"Error initializing PaddleOCR: {e}")
            raise
    
    def recognize_crops(self, crops: List[np.ndarray]) -> List[Tuple[str, float]]:
        """
        Recognize text from cropped images using PaddleOCR (recognition-only).
        Robust to both dict and legacy list outputs.
        """
        ocr_results = []
        for crop in crops:
            try:
                # Prefer explicit flags for clarity; adjust to your init if needed
                res = self.ocr.ocr(crop)
                text, conf = self._parse_paddle_result(res)
                # If you sometimes get a list-of-dicts, normalize:
                if not text and isinstance(res, (list, tuple)) and len(res) == 1 and isinstance(res[0], dict):
                    text, conf = self._parse_paddle_result(res[0])
            except Exception as e:
                print(f"OCR recognition error: {e}")
                text, conf = "", 0.0
            ocr_results.append((text, conf))
        return ocr_results

    import numpy as np

    def _parse_paddle_result(self, res):
        """
        Normalize PaddleOCR outputs to (text, confidence).
        Handles:
          - dict: {'rec_texts': [...], 'rec_scores': [...], ...}
          - list/tuple legacy formats
        """
        # --- Newer dict format ---
        if isinstance(res, dict):
            texts  = res.get("rec_texts") or res.get("rec_text")
            scores = res.get("rec_scores") or res.get("rec_score")

            # texts/scores may be scalars or lists (sometimes nested)
            if isinstance(texts, str):
                conf = float(scores if isinstance(scores, (int, float)) else (scores[0] if scores else 0.0))
                return texts, conf

            if isinstance(texts, (list, tuple)) and len(texts) > 0:
                # Flatten one level if needed (e.g., [[...]] -> [...])
                t0 = texts[0]
                s0 = scores[0] if isinstance(scores, (list, tuple)) and len(scores) > 0 else 0.0
                if isinstance(t0, (list, tuple)):
                    # join tokens in a line
                    text = " ".join([str(t) for t in t0 if isinstance(t, str)])
                    if isinstance(s0, (list, tuple)) and len(s0) > 0:
                        conf = float(np.mean([float(x) for x in s0]))
                    else:
                        conf = float(scores[0]) if isinstance(scores, (list, tuple)) and scores else 0.0
                else:
                    text = str(t0)
                    if isinstance(scores, (list, tuple)) and len(scores) > 0:
                        conf = float(scores[0])
                    else:
                        conf = 0.0
                return text, conf

            return "", 0.0

        # --- Older list/tuple formats ---
        # 1) det=False often returns [[text, score]]
        if isinstance(res, (list, tuple)) and len(res) > 0:
            first = res[0]
            if isinstance(first, (list, tuple)):
                # [[text, score]]
                if len(first) >= 2 and isinstance(first[0], str):
                    return str(first[0]), float(first[1])
                # det=True format: [[[[x,y]...], [text, score]], ...]
                for item in res:
                    if (isinstance(item, (list, tuple)) and len(item) == 2 and
                        isinstance(item[1], (list, tuple)) and len(item[1]) == 2):
                        return str(item[1][0]), float(item[1][1])

        return "", 0.0
    
    def process_image(self, img_path: Path):
        """
        Process a single image through the complete pipeline.
        
        Args:
            img_path: Path to input image
            
        Returns:
            Dictionary containing detection and recognition results
        """
        # Load image
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Cannot load image: {img_path}")
        
        print(f"Processing {img_path.name}...")
        
        # Detect text regions
        polys = self.detector.detect(img)
        print(f"Detected {len(polys)} text regions")
        
        if not polys:
            return {
                "image": img_path.name,
                "items": []
            }
        
        # Apply perspective correction to crops
        crops = []
        valid_polys = []
        
        for poly in polys:
            crop = self.corrector.correct(img, poly)
            if crop is not None:
                crops.append(crop)
                valid_polys.append(poly)
        
        if not crops:
            return {
                "image": img_path.name, 
                "items": []
            }
            
        # Recognize text in crops
        recognition_results = self.recognize_crops(crops)
        # Combine results
        items = []
        for i, ((text, confidence), poly) in enumerate(zip(recognition_results, valid_polys)):
            items.append({
                "text": text,
                "confidence": float(confidence),
                "bbox": poly.tolist(),
                "crop_index": i
            })
        
        return {
            "image": img_path.name,
            "items": items
        }

def collect_images(input_dir: Path) -> List[Path]:
    """Collect all supported image files from directory."""
    files = []
    for ext in SUPPORTED_EXT:
        files.extend(input_dir.glob(f"*{ext}"))
    return sorted(files)

def _poly_centroid(poly):
    """Centroid used for sorting bboxes roughly top-to-bottom, then left-to-right."""
    p = np.asarray(poly, dtype=np.float32)
    cx = float(p[:, 0].mean())
    cy = float(p[:, 1].mean())
    return cx, cy

def texts_for_image(result: Dict[str, Any], min_conf: float = 0.0) -> List[str]:
    """
    From pipeline result dict -> sorted list of recognized texts.
    - filters out empty strings and entries below min_conf
    - sorts by (row, col) using polygon centroids
    """
    items = result.get("items", [])
    # sort by y (row), then x
    items = sorted(items, key=lambda it: (_poly_centroid(it["bbox"])[1],
                                          _poly_centroid(it["bbox"])[0]))
    texts = [it["text"].strip() for it in items
             if it.get("text") and float(it.get("confidence", 0.0)) >= min_conf]
    return texts


def main():
    parser = argparse.ArgumentParser(description="CRAFT + PaddleOCR Pipeline")
    parser.add_argument('--input_dir', type=str, default='../sample_images',
                       help='Directory containing input images')
    parser.add_argument('--output_dir', type=str, default='./recognition_results', 
                       help='Directory to save results')
    parser.add_argument('--craft_model', type=str, default='weights/craft_mlt_25k.pth',
                       help='Path to CRAFT model weights')
    parser.add_argument('--langs', nargs='+', default=['en'],
                       help='Languages for OCR recognition')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU if available')
    parser.add_argument('--det_thresh', type=float, default=0.7,
                       help='Detection threshold for CRAFT')
    parser.add_argument('--min_conf', type=float, default=0.0,
                    help='Only include detections with confidence >= this in the .txt output')
    
    args = parser.parse_args()
    
    # Setup paths
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    
    if not input_dir.exists():
        print(f"Input directory does not exist: {input_dir}")
        return
    
    # Collect images
    image_files = collect_images(input_dir)
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images to process")
    
    # Initialize pipeline
    try:
        pipeline = SimpleCraftPaddleOCR(
            craft_model_path=args.craft_model,
            langs=args.langs,
            use_gpu=args.gpu,
            det_db_thresh=args.det_thresh
        )
    except Exception as e:
        print(f"Failed to initialize pipeline: {e}")
        return
    
    # Process images
    all_results = []
    
    for img_path in image_files:
        try:
            # Process image
            result = pipeline.process_image(img_path)
            all_results.append(result)

            # Write 1 TXT per input image: one line per detected text (filtered & ordered)
            texts = texts_for_image(result, min_conf=args.min_conf)
            txt_path = output_dir / f"{img_path.stem}.txt"
            with open(txt_path, 'w', encoding='utf-8') as ftxt:
                for line in texts:
                    ftxt.write(line + "\n")
            
            # Save individual crops and results
            for item in result['items']:
                crop_index = item['crop_index']
                text = item['text']
                confidence = item['confidence']
                
                # Generate filename
                base_filename = f"{img_path.stem}_crop_{crop_index:03d}"
                
                # Save crop image
                img = cv2.imread(str(img_path))
                poly = np.array(item['bbox'], dtype=np.float32)
                corrector = PerspectiveCorrector(target_height=32)
                crop = corrector.correct(img, poly)
                
                if crop is not None:
                    img_save_path = output_dir / f"{base_filename}.jpg"
                    cv2.imwrite(str(img_save_path), crop)
                    
                    # Save JSON result
                    json_save_path = output_dir / f"{base_filename}.json"
                    crop_result = {
                        "original_image": img_path.name,
                        "crop_index": crop_index,
                        "text": text,
                        "confidence": confidence,
                        "bbox": item['bbox']
                    }
                    
                    with open(json_save_path, 'w', encoding='utf-8') as f:
                        json.dump(crop_result, f, ensure_ascii=False, indent=2)
                    
                    print(f"Saved crop {crop_index}: {base_filename} - '{text}' (conf: {confidence:.3f})")
            
            print(f"✓ Processed {img_path.name}: {len(result['items'])} text regions found")
            
        except Exception as e:
            print(f"✗ Error processing {img_path.name}: {e}")
            continue
    
    # Save combined results
    combined_path = output_dir / 'all_results.json'
    with open(combined_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n🎉 Processing complete!")
    print(f"Results saved to: {output_dir}")
    print(f"- Combined results: all_results.json")
    print(f"- Individual crops and JSON files for each detected text region")

if __name__ == '__main__':
    main()
