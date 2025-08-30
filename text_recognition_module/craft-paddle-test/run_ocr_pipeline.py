#!/usr/bin/env python3
"""
CRAFT-based OCR pipeline with TPS rectification and an ensemble recognizer:
- Detector: CRAFT (via craft-text-detector package)
- Rectifier: Thin-Plate Spline (TPS) using Kornia
- Recognizers: (1) Light: PaddleOCR recognizer-only (PP-OCR/CRNN)
               (2) Heavy: TrOCR (Hugging Face) – printed and handwritten models
- Extras: lexicon correction, simple orientation handling, confidence calibration (temperature scaling),
         batching, neat outputs (annotated images + JSON)

USAGE
-----
pip install opencv-python numpy kornia torch torchvision paddleocr transformers craft-text-detector rapidfuzz

python craft_ocr_pipeline.py \
  --input_dir ../images \
  --output_dir ./result \
  --langs en \
  --gpu  # optional; speeds up PaddleOCR and TrOCR if CUDA is available

Notes
-----
- For best TrOCR speed: use a GPU and set --gpu; PyTorch should be installed with CUDA.
- TrOCR models used: 'microsoft/trocr-base-printed' and 'microsoft/trocr-small-handwritten' (can be changed).
- If you already have your own CRAFT weights, you can pass them via --craft_refine=True and --craft_link_threshold, etc.
"""
from __future__ import annotations
import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np
import torch
import kornia as K
import kornia.utils as Kutils
import kornia.geometry.transform as Kt
from rapidfuzz.distance import Levenshtein

import torch.backends.cudnn as cudnn
from torch.autograd import Variable
from collections import OrderedDict

# Import the required modules from your CRAFT implementation
import craft_utils
import imgproc
from craft import CRAFT
import easyocr

# Light recognizer: PaddleOCR (recognizer-only)
#from paddleocr import PaddleOCR
# Heavy recognizer: TrOCR (Hugging Face)
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

# ----------------------------- Utilities ----------------------------- #

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def draw_poly_text(img: np.ndarray, poly: np.ndarray, text: str, conf: float) -> None:
    poly = poly.astype(int)
    cv2.polylines(img, [poly], isClosed=True, color=(0, 255, 0), thickness=2)
    p = tuple(poly[0])
    label = f"{text} ({conf:.2f})"
    cv2.putText(img, label, (p[0], max(0, p[1]-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1, cv2.LINE_AA)


def img_to_tensor(img: np.ndarray, device: torch.device) -> torch.Tensor:
    # img: HxWxC (BGR)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t = K.image_to_tensor(rgb, keepdim=False).float() / 255.0  # 1xCxHxW
    return t.to(device)

def copyStateDict(state_dict):
    if list(state_dict.keys())[0].startswith("module"):
        start_idx = 1
    else:
        start_idx = 0
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = ".".join(k.split(".")[start_idx:])
        new_state_dict[name] = v
    return new_state_dict

# ----------------------------- TPS Rectifier ----------------------------- #
@dataclass
class TPSConfig:
    out_h: int = 32
    margin: int = 4  # margin around the rectified crop
    grid_size: int = 5  # number of control points per axis (grid_size x grid_size)


class TPSRectifier:
    def __init__(self, cfg: TPSConfig, device: torch.device):
        self.cfg = cfg
        self.device = device

    def _quad_to_rect(self, img: np.ndarray, quad: np.ndarray) -> np.ndarray:
        """Fallback perspective rectification to get a decent initial crop.
        quad: 4x2 polygon (float32)
        """
        quad = quad.astype(np.float32)
        # estimate width from top/bottom edges
        def edge_len(a, b):
            return float(np.linalg.norm(a - b))
        w = int(max(edge_len(quad[0], quad[1]), edge_len(quad[2], quad[3])))
        h = self.cfg.out_h
        w = max(w, h * 2)
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(quad, dst)
        crop = cv2.warpPerspective(img, M, (w, h))
        # add margin
        crop = cv2.copyMakeBorder(crop, self.cfg.margin, self.cfg.margin, self.cfg.margin, self.cfg.margin, cv2.BORDER_REPLICATE)
        return crop

    def rectify(self, img: np.ndarray, poly: np.ndarray) -> np.ndarray:
        """TPS rectify a polygonal text region into a normalized strip.
        Steps: (1) perspective warp to strip, (2) TPS subtle unwarp.
        """
        # Step 1: perspective to get a strip
        strip = self._quad_to_rect(img, poly)
        # Step 2: light TPS using Kornia to smooth curvatures
        with torch.no_grad():
            t = img_to_tensor(strip, self.device)  # 1xCxHxW
            _, _, H, W = t.shape

            # Build control points in **pixel coordinates** (x, y), shape (1, K, 2)
            G = self.cfg.grid_size
            xs = torch.linspace(0, W - 1, steps=G, device=self.device)
            ys = torch.linspace(0, H - 1, steps=G, device=self.device)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (Hgrid, Wgrid)
            points_src = torch.stack([xx, yy], dim=-1).reshape(1, -1, 2)  # kernel centers

            # Identity TPS (dst==src). If you later learn offsets, modify points_dst.
            points_dst = points_src.clone()

            # IMPORTANT: docs specify reverse order: get params for transform dst -> src
            kernel_w, affine_w = Kt.get_tps_transform(points_dst, points_src)

            # Warp the image with TPS parameters
            warped = Kt.warp_image_tps(
                t,                    # (1, C, H, W)
                points_src,           # kernel_centers (B, K, 2)
                kernel_w,             # kernel_weights (B, K, 2)
                affine_w,             # affine_weights (B, 3, 2)
                align_corners=True,   # matches most CV conventions
                padding_mode="border" # nicer for text edges; use "zeros" if preferred
            )                         # -> (1, C, H, W)

            out_rgb = K.tensor_to_image(warped.clamp(0, 1).cpu())  # (H, W, C), RGB
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        return out_bgr


# ----------------------------- Language Model / Lexicon ----------------------------- #
class LexiconCorrector:
    def __init__(self, lexicon: Optional[List[str]] = None, max_dist: int = 2):
        self.lex = [w.strip() for w in lexicon] if lexicon else None
        self.max_dist = max_dist

    def correct(self, text: str) -> str:
        if not self.lex or not text:
            return text
        # Find nearest lexicon word by Levenshtein distance (RapidFuzz implementation is fast)
        best = text
        best_d = 10**9
        for w in self.lex:
            d = Levenshtein.distance(text, w)
            if d < best_d:
                best_d = d
                best = w
                if d == 0:
                    break
        return best if best_d <= self.max_dist else text


# ----------------------------- Confidence Calibration ----------------------------- #
class TemperatureScaler:
    """Simple temperature scaling wrapper for probabilities (0..1).
    If you have raw logits from your recognizer, prefer calibrating logits.
    Here we apply: p' = sigmoid( logit(p)/T ), with logit from p.
    """
    def __init__(self, T: float = 1.0):
        self.T = max(1e-3, float(T))

    @staticmethod
    def _logit(p: float) -> float:
        p = min(max(p, 1e-6), 1 - 1e-6)
        return math.log(p / (1 - p))

    @staticmethod
    def _sigmoid(z: float) -> float:
        return 1 / (1 + math.exp(-z))

    def __call__(self, p: float) -> float:
        z = self._logit(p) / self.T
        return self._sigmoid(z)


# ----------------------------- Recognizers ----------------------------- #
class PaddleRecognizer:
    """PP-OCR (CRNN-like) recognizer via PaddleOCR, recognizer-only mode."""
    
    def __init__(self, langs: List[str]):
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
        
        # Determine language - default to 'ch' for best multilingual support
        if len(langs) == 1 and langs[0] in lang_mapping:
            lang = lang_mapping[langs[0]]
        elif 'en' in langs:
            lang = 'en'
        else:
            lang = 'ch'  # Chinese model works well for many scripts
        
        # Initialize PaddleOCR with corrected parameters
        try:
            self.ocr = PaddleOCR(
                lang=lang,
                use_textline_orientation=True,
                ocr_version='PP-OCRv4'  # or 'PP-OCRv3', 'PP-OCRv5'
            )
        except Exception as e:
            print(f"Failed to initialize PaddleOCR with OCR version, trying without: {e}")
            self.ocr = PaddleOCR(
                lang=lang,
                use_textline_orientation=True,
            )
    
    def recognize_batch(self, crops: List[np.ndarray]) -> List[Tuple[str, float]]:
        """
        Recognize text from a batch of cropped images.
        
        Args:
            crops: List of numpy arrays representing cropped text images
            
        Returns:
            List of tuples containing (recognized_text, confidence_score)
        """
        out: List[Tuple[str, float]] = []
        
        for crop in crops:
            try:
                # Use the predict method (modern approach)
                results = self.ocr.predict(crop)
                
                if results and len(results) > 0:
                    # Handle the result structure
                    result = results[0]
                    
                    # Try different possible result formats
                    if isinstance(result, dict):
                        # Dictionary format with keys
                        if 'rec_text' in result and 'rec_score' in result:
                            text = result['rec_text']
                            conf = result['rec_score']
                        elif 'text' in result and 'confidence' in result:
                            text = result['text']
                            conf = result['confidence']
                        else:
                            # Try to extract from any text-like field
                            text_fields = ['text', 'rec_text', 'recognition']
                            conf_fields = ['confidence', 'rec_score', 'score']
                            
                            text = ""
                            conf = 0.0
                            
                            for field in text_fields:
                                if field in result:
                                    text = str(result[field])
                                    break
                            
                            for field in conf_fields:
                                if field in result:
                                    conf = float(result[field])
                                    break
                    
                    elif isinstance(result, (list, tuple)) and len(result) >= 2:
                        # List/tuple format: [text, confidence]
                        text = str(result[0])
                        conf = float(result[1])
                    
                    else:
                        # Fallback: treat as string
                        text = str(result)
                        conf = 0.8  # Default confidence
                
                else:
                    text, conf = "", 0.0
                    
            except Exception as e:
                print(f"Error during PaddleOCR recognition: {e}")
                # Try fallback with the legacy ocr method if predict fails
                try:
                    # Some versions might still support the legacy method
                    legacy_results = self.ocr.ocr(crop, det=False, cls=True)
                    
                    if legacy_results and legacy_results[0]:
                        if isinstance(legacy_results[0], list) and len(legacy_results[0]) >= 2:
                            text, conf = legacy_results[0][0], legacy_results[0][1]
                        else:
                            text, conf = str(legacy_results[0]), 0.8
                    else:
                        text, conf = "", 0.0
                        
                except Exception as e2:
                    print(f"Legacy OCR method also failed: {e2}")
                    text, conf = "", 0.0
            
            out.append((text, float(conf)))
        
        return out
    
    def recognize_single(self, crop: np.ndarray) -> Tuple[str, float]:
        """
        Recognize text from a single cropped image.
        
        Args:
            crop: Numpy array representing a cropped text image
            
        Returns:
            Tuple containing (recognized_text, confidence_score)
        """
        result = self.recognize_batch([crop])
        return result[0] if result else ("", 0.0)


class EasyOCRRecognizer:
    """EasyOCR as a drop-in replacement for PaddleOCR recognizer."""
    
    def __init__(self, langs: List[str], use_gpu: bool):
        # EasyOCR language mapping
        lang_mapping = {
            'en': 'en',
            'zh': 'ch_sim',
            'ja': 'ja', 
            'ko': 'ko',
            'ar': 'ar',
            'hi': 'hi',
            'ru': 'ru',
            'fr': 'fr',
            'de': 'de',
            'es': 'es',
            'pt': 'pt'
        }
        
        # Map input languages to EasyOCR codes
        ocr_langs = []
        for lang in langs:
            if lang in lang_mapping:
                ocr_langs.append(lang_mapping[lang])
            else:
                ocr_langs.append('en')  # fallback
        
        # Remove duplicates while preserving order
        ocr_langs = list(dict.fromkeys(ocr_langs))
        
        # Initialize EasyOCR
        self.reader = easyocr.Reader(ocr_langs, gpu=use_gpu)
    
    def recognize_batch(self, crops: List[np.ndarray]) -> List[Tuple[str, float]]:
        """Recognize text from cropped images using EasyOCR."""
        results = []
        
        for crop in crops:
            try:
                # EasyOCR readtext returns list of (bbox, text, confidence)
                detections = self.reader.readtext(crop, paragraph=False)
                
                if detections:
                    # Take the detection with highest confidence
                    best_detection = max(detections, key=lambda x: x[2])
                    bbox, text, conf = best_detection
                else:
                    text, conf = "", 0.0
                    
            except Exception as e:
                print(f"EasyOCR error: {e}")
                text, conf = "", 0.0
            
            results.append((text, float(conf)))
        
        return results

class TrOCRRecognizer:
    """TrOCR heavy recognizer. Use printed or handwritten model variant."""
    def __init__(self, model_name: str, device: torch.device):
        self.device = device
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
        self.model.eval()

    @torch.inference_mode()
    def recognize_batch(self, crops: List[np.ndarray], max_new_tokens: int = 64, num_beams: int = 4) -> List[Tuple[str, float]]:
        if not crops:
            return []
        # Convert to PIL-like RGB arrays expected by processor
        images = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=num_beams, early_stopping=True)
        texts = self.processor.batch_decode(outputs, skip_special_tokens=True)
        # Confidence proxy: use sequence log-probs from scores if available
        confs: List[float] = []
        if hasattr(self.model, 'generate'):
            # Approximate conf by average token scores if returned
            # Transformers' generate doesn't return scores by default; keep 0.8 as baseline
            confs = [0.80] * len(texts)
        return list(zip(texts, confs))


# ----------------------------- Detector ----------------------------- #
class CraftDetector:
    def __init__(self, 
                 trained_model='weights/craft_mlt_25k.pth',
                 text_threshold=0.7,
                 low_text=0.4,
                 link_threshold=0.4,
                 cuda=True,
                 canvas_size=1280,
                 mag_ratio=1.5,
                 poly=False,
                 refine=False,
                 refiner_model='weights/craft_refiner_CTW1500.pth'):
        
        self.text_threshold = text_threshold
        self.low_text = low_text
        self.link_threshold = link_threshold
        self.cuda = cuda and torch.cuda.is_available()
        self.canvas_size = canvas_size
        self.mag_ratio = mag_ratio
        self.poly = poly
        self.refine = refine
        
        # Load CRAFT model
        self.net = CRAFT()
        print(f'Loading weights from checkpoint ({trained_model})')
        
        if self.cuda:
            self.net.load_state_dict(copyStateDict(torch.load(trained_model)))
            self.net = self.net.cuda()
            self.net = torch.nn.DataParallel(self.net)
            cudnn.benchmark = False
        else:
            self.net.load_state_dict(copyStateDict(torch.load(trained_model, map_location='cpu')))
        
        self.net.eval()
        
        # Load RefineNet if needed
        self.refine_net = None
        if self.refine:
            from refinenet import RefineNet
            self.refine_net = RefineNet()
            print(f'Loading weights of refiner from checkpoint ({refiner_model})')
            
            if self.cuda:
                self.refine_net.load_state_dict(copyStateDict(torch.load(refiner_model)))
                self.refine_net = self.refine_net.cuda()
                self.refine_net = torch.nn.DataParallel(self.refine_net)
            else:
                self.refine_net.load_state_dict(copyStateDict(torch.load(refiner_model, map_location='cpu')))
            
            self.refine_net.eval()
            self.poly = True  # Enable polygon output when using refiner

    def test_net(self, image):
        """
        Core detection function adapted from test.py
        """
        # Resize
        img_resized, target_ratio, size_heatmap = imgproc.resize_aspect_ratio(
            image, self.canvas_size, interpolation=cv2.INTER_LINEAR, mag_ratio=self.mag_ratio
        )
        ratio_h = ratio_w = 1 / target_ratio

        # Preprocessing
        x = imgproc.normalizeMeanVariance(img_resized)
        x = torch.from_numpy(x).permute(2, 0, 1)    # [h, w, c] to [c, h, w]
        x = Variable(x.unsqueeze(0))                # [c, h, w] to [b, c, h, w]
        
        if self.cuda:
            x = x.cuda()

        # Forward pass
        with torch.no_grad():
            y, feature = self.net(x)

        # Make score and link map
        score_text = y[0, :, :, 0].cpu().data.numpy()
        score_link = y[0, :, :, 1].cpu().data.numpy()

        # Refine link if refiner is available
        if self.refine_net is not None:
            with torch.no_grad():
                y_refiner = self.refine_net(y, feature)
            score_link = y_refiner[0, :, :, 0].cpu().data.numpy()

        # Post-processing
        boxes, polys = craft_utils.getDetBoxes(
            score_text, score_link, self.text_threshold, 
            self.link_threshold, self.low_text, self.poly
        )

        # Coordinate adjustment
        boxes = craft_utils.adjustResultCoordinates(boxes, ratio_w, ratio_h)
        polys = craft_utils.adjustResultCoordinates(polys, ratio_w, ratio_h)
        
        # Handle None polys
        for k in range(len(polys)):
            if polys[k] is None:
                polys[k] = boxes[k]

        return boxes, polys

    def detect(self, img_bgr: np.ndarray) -> List[np.ndarray]:
        """
        Main detection interface that matches the original API
        Returns list of 4x2 polygons (float32)
        """
        # The imgproc.loadImage equivalent - img_bgr is already loaded
        # Convert BGR to RGB for processing (CRAFT expects RGB)
        image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Run detection
        boxes, polys = self.test_net(image)
        
        # Convert to the expected format: list of 4x2 numpy arrays
        result_polys = []
        for poly in polys:
            if poly is not None:
                # Ensure it's 4x2 shape and float32
                poly_array = np.array(poly, dtype=np.float32)
                if poly_array.shape[0] >= 4:  # Take first 4 points if more
                    poly_array = poly_array[:4]
                result_polys.append(poly_array)
        
        return result_polys


# ----------------------------- Pipeline ----------------------------- #
@dataclass
class PipelineConfig:
    langs: List[str]
    gpu: bool
    lowconf_threshold: float = 0.65  # route to heavy recognizer if below
    temperature: float = 1.2
    printed_model: str = "microsoft/trocr-base-printed"
    handwritten_model: str = "microsoft/trocr-small-handwritten"
    assume_handwritten: bool = False  # if True, send all to handwritten model in heavy pass


class OCRPipeline:
    def __init__(self, cfg: PipelineConfig, lexicon: Optional[List[str]] = None):
        self.cfg = cfg
        self.device = torch.device('cuda' if cfg.gpu and torch.cuda.is_available() else 'cpu')
        self.detector = CraftDetector(cuda=(self.device.type == 'cuda'))
        self.rectifier = TPSRectifier(TPSConfig(), self.device)
        self.rec_light = EasyOCRRecognizer(cfg.langs, use_gpu=(self.device.type == 'cuda'))
        self.rec_heavy_printed = TrOCRRecognizer(cfg.printed_model, self.device)
        self.rec_heavy_hand = TrOCRRecognizer(cfg.handwritten_model, self.device)
        self.lex = LexiconCorrector(lexicon=lexicon, max_dist=2)
        self.cal = TemperatureScaler(T=cfg.temperature)

    def _orientation_fix(self, crop: np.ndarray) -> np.ndarray:
        # Simple heuristic: try 0° and 180°, pick the one with higher light recognizer confidence
        r0 = self.rec_light.recognize_batch([crop])[0]
        crop180 = cv2.rotate(crop, cv2.ROTATE_180)
        r1 = self.rec_light.recognize_batch([crop180])[0]
        return crop180 if r1[1] > r0[1] else crop

    def _route_heavy(self, crops: List[np.ndarray], light_out: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        results: List[Tuple[str, float]] = []
        for crop, (txt, conf) in zip(crops, light_out):
            conf_c = self.cal(conf)
            if conf_c >= self.cfg.lowconf_threshold:
                # accept light result
                txt2 = self.lex.correct(txt)
                results.append((txt2, conf_c))
            else:
                # heavy recognizer: choose printed vs handwritten
                if self.cfg.assume_handwritten:
                    heavy_txt, heavy_conf = self.rec_heavy_hand.recognize_batch([crop])[0]
                else:
                    # Try both; pick better by a crude heuristic: longer strings and smoother shapes favor printed
                    printed_txt, printed_conf = self.rec_heavy_printed.recognize_batch([crop])[0]
                    hand_txt, hand_conf = self.rec_heavy_hand.recognize_batch([crop])[0] # Pick by confidence or string plausibility (prefer higher confidence)
                    if printed_conf >= hand_conf:
                        heavy_txt, heavy_conf = printed_txt, printed_conf
                    else:
                        heavy_txt, heavy_conf = hand_txt, hand_conf
                heavy_conf_c = self.cal(heavy_conf)
                heavy_txt = self.lex.correct(heavy_txt)
                results.append((heavy_txt, heavy_conf_c))
        return results

    def process_image(self, img_path: Path) -> Dict[str, Any]:
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Cannot read image: {img_path}")
        polys = self.detector.detect(img)
        crops: List[np.ndarray] = []
        polys_used: List[np.ndarray] = []
        for poly in polys:
            # Perspective + TPS
            rect = self.rectifier.rectify(img, poly)
            rect = self._orientation_fix(rect)
            crops.append(rect)
            polys_used.append(poly)
        # Light pass
        light_out = self.rec_light.recognize_batch(crops)
        # Route to heavy where needed
        final_out = self._route_heavy(crops, light_out)
        # Build result
        items = []
        for poly, (text, conf) in zip(polys_used, final_out):
            items.append({
                "bbox": poly.astype(float).tolist(),
                "text": text,
                "confidence": float(conf)
            })
        return {
            "image": img_path.name, "items": items
        }


# ----------------------------- CLI ----------------------------- #
def collect_images(input_dir: Path) -> List[Path]:
    files: List[Path] = []
    for ext in SUPPORTED_EXT:
        files.extend(input_dir.glob(f"*{ext}"))
    return sorted(files)


def annotate_and_save(img_path: Path, result: Dict[str, Any], out_dir: Path) -> None:
    img = cv2.imread(str(img_path))
    for item in result["items"]:
        poly = np.array(item["bbox"], dtype=np.int32)
        text = item["text"]
        conf = float(item["confidence"])
        draw_poly_text(img, poly, text, conf)
    out_img = out_dir / f"{img_path.stem}_ocr.png"
    cv2.imwrite(str(out_img), img)


def save_json(result: Dict[str, Any], out_dir: Path) -> None:
    jf = out_dir / f"{Path(result['image']).stem}.json"
    with open(jf, 'w', encoding='utf-8') as f:
        json.dump(result["items"], f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser(description="CRAFT + TPS + Ensemble OCR pipeline")
    ap.add_argument('--input_dir', type=str, default='../sample_images')
    ap.add_argument('--output_dir', type=str, default='./pipeline_result')
    ap.add_argument('--langs', nargs='+', default=['en'])
    ap.add_argument('--gpu', action='store_true', help='Use GPU if available for OCR')
    ap.add_argument('--lexicon', type=str, default='', help='Path to a newline-separated lexicon file (optional)')
    ap.add_argument('--assume_handwritten', action='store_true', help='Route heavy pass to handwritten model by default')
    ap.add_argument('--lowconf', type=float, default=0.65, help='Low-confidence threshold to trigger heavy recognizer')
    ap.add_argument('--temperature', type=float, default=1.2, help='Temperature for probability calibration (>1 lowers confidence)')
    args = ap.parse_args()

    inp = Path(args.input_dir)
    outp = Path(args.output_dir)
    ensure_dir(outp)

    lex = None
    if args.lexicon and Path(args.lexicon).exists():
        with open(args.lexicon, 'r', encoding='utf-8') as f:
            lex = [line.strip() for line in f if line.strip()]

    cfg = PipelineConfig(
        langs=args.langs,
        gpu=args.gpu,
        lowconf_threshold=args.lowconf,
        temperature=args.temperature,
        assume_handwritten=args.assume_handwritten,
    )
    pipe = OCRPipeline(cfg, lexicon=lex)

    images = collect_images(inp)
    if not images:
        print(f"[WARN] No images found in {inp.resolve()}")
        return

    combined: List[Dict[str, Any]] = []

    for img_path in images:
        print(f"[INFO] Processing {img_path.name}")
        try:
            res = pipe.process_image(img_path)
        except Exception as e:
            print(f"[ERROR] {img_path.name}: {e}")
            continue
        save_json(res, outp)
        annotate_and_save(img_path, res, outp)
        for item in res["items"]:
            combined.append({
                "image": res["image"],
                "bbox": item["bbox"],
                "text": item["text"],
                "confidence": item["confidence"],
            })

    with open(outp / 'all_results.json', 'w', encoding='utf-8') as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Outputs written to {outp.resolve()}\n  - Annotated *_ocr.png\n  - Per-image JSON + all_results.json")


if __name__ == '__main__':
    main()

