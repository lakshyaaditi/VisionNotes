"""
Enhanced text OCR that tries multiple engines and picks the best result.

We use EasyOCR and TrOCR, run both, and pick whichever gives us the best
confidence score. EasyOCR is usually better for handwritten stuff, so we
prefer that when it's available.
"""

from typing import List, Tuple, Optional
from PIL import Image
import numpy as np
import cv2
import warnings

# Try to import TrOCR
try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    import torch
    TROCR_AVAILABLE = True
except ImportError:
    TROCR_AVAILABLE = False
    print("Warning: TrOCR not available. Install: pip install transformers torch")

# Try to import EasyOCR
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("Warning: EasyOCR not available. Install: pip install easyocr")

from src.ocr.text_im2latex import escape_latex, calculate_text_confidence


# Cache models so we don't reload them every time (they're big)
_trocr_processor_handwritten = None
_trocr_model_handwritten = None
_trocr_device_handwritten = None
_trocr_processor_printed = None
_trocr_model_printed = None
_trocr_device_printed = None
_easyocr_reader = None


def load_trocr_model(mode: str = "handwritten"):
    """Load a TrOCR model (handwritten or printed). Caches it so we only load once."""
    global _trocr_processor_handwritten, _trocr_model_handwritten, _trocr_device_handwritten
    global _trocr_processor_printed, _trocr_model_printed, _trocr_device_printed
    
    if not TROCR_AVAILABLE:
        return None, None, None
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if mode == "handwritten":
        if _trocr_processor_handwritten is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _trocr_processor_handwritten = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
                _trocr_model_handwritten = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
            _trocr_model_handwritten.to(device)
            _trocr_model_handwritten.eval()
            _trocr_device_handwritten = device
        return _trocr_processor_handwritten, _trocr_model_handwritten, _trocr_device_handwritten
    else:
        if _trocr_processor_printed is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _trocr_processor_printed = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
                _trocr_model_printed = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")
            _trocr_model_printed.to(device)
            _trocr_model_printed.eval()
            _trocr_device_printed = device
        return _trocr_processor_printed, _trocr_model_printed, _trocr_device_printed


def load_easyocr_reader():
    """Load EasyOCR reader (cached)."""
    global _easyocr_reader
    
    if not EASYOCR_AVAILABLE:
        return None
    
    if _easyocr_reader is None:
        # Initialize EasyOCR reader (supports 80+ languages, good for handwritten)
        # Check for GPU availability
        use_gpu = False
        if TROCR_AVAILABLE:
            try:
                use_gpu = torch.cuda.is_available()
            except:
                use_gpu = False
        _easyocr_reader = easyocr.Reader(['en'], gpu=use_gpu)
    
    return _easyocr_reader


def ocr_with_trocr(image: Image.Image, mode: str = "handwritten") -> Optional[str]:
    """OCR using TrOCR model."""
    if not TROCR_AVAILABLE:
        return None
    
    try:
        processor, model, device = load_trocr_model(mode)
        if processor is None:
            return None
        
        # Use original image (no preprocessing) - TrOCR works best with natural images
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                pixel_values,
                max_length=512,
                num_beams=5,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return text.strip() if text.strip() else None
    except Exception as e:
        return None


def add_padding_to_block(image: Image.Image, padding: int = 10) -> Image.Image:
    """Add white padding around block to ensure text isn't cut off."""
    width, height = image.size
    new_width = width + 2 * padding
    new_height = height + 2 * padding
    
    # Create white background
    padded = Image.new('RGB', (new_width, new_height), color='white')
    # Paste original image in center
    padded.paste(image, (padding, padding))
    return padded


def ocr_with_easyocr(image: Image.Image, min_confidence: float = 0.5) -> Optional[str]:
    """OCR using EasyOCR (often better for handwritten text)."""
    if not EASYOCR_AVAILABLE:
        return None
    
    try:
        reader = load_easyocr_reader()
        if reader is None:
            return None
        
        # Add padding to ensure text isn't cut off at edges
        padded_image = add_padding_to_block(image, padding=15)
        
        # Convert PIL to numpy array
        img_array = np.array(padded_image.convert('RGB'))
        
        # EasyOCR expects BGR format
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Run OCR with higher confidence threshold to filter noise
        results = reader.readtext(img_bgr)
        
        # Combine all detected text with confidence filtering
        if results:
            # Extract text from results (format: [([bbox], text, confidence), ...])
            # Use higher confidence threshold to avoid noise
            texts = [result[1] for result in results if result[2] > min_confidence]
            if texts:
                combined_text = ' '.join(texts)
                # Clean up the text
                combined_text = combined_text.strip()
                # Remove common OCR artifacts
                combined_text = combined_text.replace('|', 'I').replace('0', 'O')  # Basic cleanup
                return combined_text if combined_text else None
        
        return None
    except Exception as e:
        return None


def enhance_image_for_ocr(image: Image.Image) -> List[Image.Image]:
    """
    Create multiple enhanced versions of the image for OCR.
    Returns list of images to try.
    """
    images = []
    
    # 1. Original image (best for TrOCR)
    images.append(image.copy())
    
    # 2. Upscaled original (if small)
    if min(image.width, image.height) < 384:
        scale = 384 / min(image.width, image.height)
        upscaled = image.resize(
            (int(image.width * scale), int(image.height * scale)),
            Image.LANCZOS
        )
        images.append(upscaled)
    
    # 3. Grayscale with contrast enhancement
    try:
        img_array = np.array(image.convert('L'))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(img_array)
        normalized = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        images.append(Image.fromarray(normalized).convert("RGB"))
    except:
        pass
    
    # 4. Inverted (for dark text on light background)
    try:
        img_array = np.array(image.convert('L'))
        inverted = 255 - img_array
        images.append(Image.fromarray(inverted).convert("RGB"))
    except:
        pass
    
    return images


def validate_ocr_result(text: str, image: Image.Image) -> bool:
    """
    Validate that OCR result makes sense for the image.
    Filters out obviously wrong results.
    """
    if not text or len(text.strip()) < 2:
        return False
    
    text = text.strip().upper()
    
    # Filter out common OCR hallucinations/errors
    suspicious_patterns = [
        "PRICE INCLUSIVE",
        "RECEIPT FOR",
        "FOLLOW US ON FACEBOOK",
        "WWW.",
        ".COM",
        "HTTP",
        "HTTPS",
        "WWW",
    ]
    
    # If text contains suspicious patterns that don't match typical handwritten content
    for pattern in suspicious_patterns:
        if pattern in text:
            # Check if image is very small (might be picking up wrong content)
            if min(image.width, image.height) < 50:
                return False
            # If text is very long but image is small, it's likely wrong
            if len(text) > 50 and min(image.width, image.height) < 100:
                return False
    
    # Check if result is all caps and very long (often OCR error)
    if text.isupper() and len(text) > 30 and min(image.width, image.height) < 150:
        return False
    
    return True


def recognize_text_multi_engine(image: Image.Image, verbose: bool = False) -> str:
    """
    Recognize text using multiple OCR engines with EasyOCR preferred for handwritten text.
    
    Tries:
    1. EasyOCR (preferred for handwritten text - always used first if available)
    2. TrOCR handwritten (fallback only)
    3. TrOCR printed (fallback only)
    
    Returns EasyOCR result if available, otherwise falls back to best TrOCR result.
    """
    easy_results = []
    trocr_results = []
    
    # Ensure we have a valid image
    if image.width < 10 or image.height < 10:
        if verbose:
            print("  ⚠️ Image too small for OCR")
        return ""
    
    # Add padding to ensure text isn't cut off
    padded_image = add_padding_to_block(image, padding=15)
    
    # Try multiple image versions (with padding)
    image_versions = enhance_image_for_ocr(padded_image)
    # Also try original padded image
    image_versions.insert(0, padded_image)
    
    # Strategy 1: EasyOCR (preferred for handwritten text)
    if EASYOCR_AVAILABLE:
        for img_version in image_versions[:3]:  # Try first 3 versions
            text = ocr_with_easyocr(img_version, min_confidence=0.5)
            if text and validate_ocr_result(text, image):
                confidence = calculate_text_confidence(text)
                easy_results.append(("EasyOCR", text, confidence))
                if verbose:
                    print(f"  EasyOCR: '{text[:60]}...' (confidence: {confidence:.1f})")
    
    # Strategy 2: TrOCR handwritten (fallback only)
    if TROCR_AVAILABLE:
        for img_version in image_versions[:2]:  # Try original and upscaled only
            text = ocr_with_trocr(img_version, mode="handwritten")
            if text and validate_ocr_result(text, image):
                confidence = calculate_text_confidence(text)
                trocr_results.append(("TrOCR-Handwritten", text, confidence))
                if verbose:
                    print(f"  TrOCR-Handwritten: '{text[:60]}...' (confidence: {confidence:.1f})")
    
    # Strategy 3: TrOCR printed (fallback only)
    if TROCR_AVAILABLE:
        for img_version in image_versions[:2]:  # Try original and upscaled only
            text = ocr_with_trocr(img_version, mode="printed")
            if text and validate_ocr_result(text, image):
                confidence = calculate_text_confidence(text)
                trocr_results.append(("TrOCR-Printed", text, confidence))
                if verbose:
                    print(f"  TrOCR-Printed: '{text[:60]}...' (confidence: {confidence:.1f})")
    
    # Selection logic: Prefer EasyOCR results for handwritten text
    if easy_results:
        easy_results.sort(key=lambda x: x[2], reverse=True)  # Sort by confidence
        best_engine, best_text, best_confidence = easy_results[0]
    elif trocr_results:
        trocr_results.sort(key=lambda x: x[2], reverse=True)  # Sort by confidence
        best_engine, best_text, best_confidence = trocr_results[0]
    else:
        if verbose:
            print("  ⚠️ No valid OCR results found")
        return ""
    
    if verbose:
        print(f"  ✓ Selected: {best_engine} (confidence: {best_confidence:.1f})")
        print(f"  Final text: '{best_text[:80]}...'")
    
    return best_text


def text_image_to_latex_enhanced(image: Image.Image, 
                                 verbose: bool = False,
                                 use_easyocr: bool = True,
                                 use_trocr: bool = True) -> str:
    """
    Enhanced text OCR using multiple engines.
    
    Args:
        image: PIL Image object
        verbose: Print debugging information
        use_easyocr: Use EasyOCR (recommended for handwritten)
        use_trocr: Use TrOCR models
    
    Returns:
        LaTeX-formatted string wrapped in \text{...}
    """
    # Ensure image is RGB
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    if verbose:
        print(f"  Image size: {image.width}x{image.height}")
        print("  Trying multiple OCR engines...")
    
    # Recognize text using multiple engines
    recognized_text = recognize_text_multi_engine(image, verbose=verbose)
    
    if not recognized_text:
        if verbose:
            print("  ⚠️ No text recognized by any OCR engine")
        return "\\text{[OCR failed - no text recognized]}"
    
    # Escape LaTeX special characters
    escaped_text = escape_latex(recognized_text)
    
    # Wrap in \text{} for LaTeX
    latex_output = f"\\text{{{escaped_text}}}"
    
    return latex_output

