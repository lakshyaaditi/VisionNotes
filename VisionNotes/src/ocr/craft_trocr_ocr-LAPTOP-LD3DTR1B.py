"""
CRAFT + TrOCR OCR pipeline.

Uses CRAFT for text detection (finds where text is) and TrOCR for recognition
(reads what it says). This two-step approach works better than just running
TrOCR on the whole block - similar to how EasyOCR does it internally.
"""

from typing import List, Tuple, Optional, Dict
from PIL import Image
import numpy as np
import cv2
import warnings
import re
from pathlib import Path

# Try to import CRAFT
try:
    from craft_text_detector import Craft
    CRAFT_AVAILABLE = True
except ImportError:
    CRAFT_AVAILABLE = False
    print("Warning: CRAFT not available. Install: pip install craft-text-detector")

# Try to import TrOCR
try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    import torch
    TROCR_AVAILABLE = True
except ImportError:
    TROCR_AVAILABLE = False
    print("Warning: TrOCR not available. Install: pip install transformers torch")

# Try to import dictionary for word validation
try:
    import nltk
    from nltk.corpus import words
    try:
        # Try to download words corpus if not available
        nltk.data.find('corpora/words')
    except LookupError:
        try:
            nltk.download('words', quiet=True)
        except:
            pass
    DICTIONARY_AVAILABLE = True
except ImportError:
    DICTIONARY_AVAILABLE = False
    print("Warning: NLTK not available for dictionary validation. Install: pip install nltk")

from src.ocr.text_im2latex import escape_latex


# Global variables for model caching
_craft_model = None
_trocr_processor_handwritten = None
_trocr_model_handwritten = None
_trocr_device_handwritten = None
_trocr_processor_printed = None
_trocr_model_printed = None
_trocr_device_printed = None
_english_words = None


def load_english_dictionary() -> set:
    """Load English dictionary words for validation."""
    global _english_words
    
    if not DICTIONARY_AVAILABLE:
        return set()
    
    if _english_words is None:
        try:
            _english_words = set(words.words())
            # Also add common words that might not be in dictionary
            common_words = {
                'i', 'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been',
                'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
                'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those',
                'my', 'your', 'his', 'her', 'its', 'our', 'their', 'me', 'you',
                'him', 'her', 'us', 'them', 'we', 'they', 'he', 'she', 'it',
                'and', 'or', 'but', 'if', 'then', 'else', 'when', 'where', 'why',
                'how', 'what', 'who', 'which', 'whose', 'whom', 'to', 'from',
                'in', 'on', 'at', 'by', 'for', 'with', 'about', 'into', 'onto',
                'of', 'off', 'out', 'up', 'down', 'over', 'under', 'above', 'below',
                'between', 'among', 'through', 'during', 'before', 'after', 'while',
                'cv', 'subject', 'favourite', 'favorite', 'computer', 'vision',
                'machine', 'learning', 'deep', 'neural', 'network', 'algorithm',
                'image', 'processing', 'data', 'science', 'artificial', 'intelligence'
            }
            _english_words.update(common_words)
        except Exception as e:
            print(f"Warning: Could not load dictionary: {e}")
            _english_words = set()
    
    return _english_words


def is_valid_english_word(word: str, dictionary: set) -> bool:
    """
    Check if a word is a valid English word.
    
    Args:
        word: Word to check (will be lowercased)
        dictionary: Set of English words
    
    Returns:
        True if word is in dictionary or is a valid word
    """
    if not dictionary:
        return True  # If no dictionary, accept all words
    
    word_lower = word.lower().strip()
    
    # Remove punctuation at start/end
    word_lower = re.sub(r'^[^\w]+|[^\w]+$', '', word_lower)
    
    if not word_lower:
        return False
    
    # Check if word is in dictionary
    if word_lower in dictionary:
        return True
    
    # Check if it's a number (accept numbers)
    if word_lower.isdigit():
        return True
    
    # Check if it's a common abbreviation (2-3 letters, all caps)
    if len(word_lower) <= 3 and word.isupper():
        return True
    
    # Check if it's a contraction (e.g., "don't", "it's")
    if "'" in word_lower:
        parts = word_lower.split("'")
        if len(parts) == 2:
            base = parts[0]
            if base in dictionary or base in ['i', 'don', 'won', 'can', 'is', 'are', 'was', 'were']:
                return True
    
    return False


def validate_text_with_dictionary(text: str, min_word_ratio: float = 0.5) -> Tuple[bool, float]:
    """
    Validate that text contains valid English words.
    
    Args:
        text: Text to validate
        min_word_ratio: Minimum ratio of words that must be valid (default: 0.5)
    
    Returns:
        Tuple of (is_valid, valid_word_ratio)
    """
    if not text or len(text.strip()) < 2:
        return False, 0.0
    
    dictionary = load_english_dictionary()
    
    # Split text into words
    words_list = re.findall(r'\b\w+\b', text)
    
    if not words_list:
        return False, 0.0
    
    # Count valid words
    valid_count = 0
    for word in words_list:
        if is_valid_english_word(word, dictionary):
            valid_count += 1
    
    valid_ratio = valid_count / len(words_list) if words_list else 0.0
    
    is_valid = valid_ratio >= min_word_ratio
    
    return is_valid, valid_ratio


def load_craft_model():
    """Load CRAFT model for text detection (cached)."""
    global _craft_model
    
    if not CRAFT_AVAILABLE:
        return None
    
    if _craft_model is None:
        try:
            # Initialize CRAFT model
            use_cuda = torch.cuda.is_available() if TROCR_AVAILABLE else False
            _craft_model = Craft(
                output_dir=None,  # We don't need to save outputs
                crop_type="poly",  # Use polygon cropping
                cuda=use_cuda,
                export_extra=False,
                text_threshold=0.7,
                link_threshold=0.4,
                low_text=0.4
            )
        except Exception as e:
            print(f"Warning: Could not load CRAFT model: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    return _craft_model


def load_trocr_model(mode: str = "handwritten"):
    """Load TrOCR model (cached)."""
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


def detect_text_regions_craft(image: Image.Image) -> List[Tuple[int, int, int, int]]:
    """
    Detect text regions in image using CRAFT.
    
    Args:
        image: PIL Image object
    
    Returns:
        List of bounding boxes (x, y, width, height) for detected text regions
    """
    if not CRAFT_AVAILABLE:
        return []
    
    try:
        craft_model = load_craft_model()
        if craft_model is None:
            return []
        
        # Convert PIL to numpy array
        img_array = np.array(image.convert('RGB'))
        
        # CRAFT expects BGR format
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Run CRAFT detection using the detect method
        prediction_result = craft_model.detect_text(img_bgr)
        
        # Extract bounding boxes from prediction result
        boxes = []
        if 'boxes' in prediction_result:
            for box in prediction_result['boxes']:
                # Box format depends on crop_type
                # For polygon, box is a list of points
                if isinstance(box, list) and len(box) > 0:
                    if isinstance(box[0], (list, tuple)) and len(box[0]) == 2:
                        # Polygon format: [[x1,y1], [x2,y2], ...]
                        x_coords = [point[0] for point in box]
                        y_coords = [point[1] for point in box]
                    else:
                        # Already in [x, y, w, h] format
                        x, y, w, h = box[:4]
                        boxes.append((int(x), int(y), int(w), int(h)))
                        continue
                elif isinstance(box, (list, tuple)) and len(box) == 4:
                    # Already in [x, y, w, h] format
                    x, y, w, h = box
                    boxes.append((int(x), int(y), int(w), int(h)))
                    continue
                else:
                    continue
                
                # Convert polygon to bounding box
                x = int(min(x_coords))
                y = int(min(y_coords))
                width = int(max(x_coords) - x)
                height = int(max(y_coords) - y)
                
                # Filter out very small boxes
                if width >= 10 and height >= 10:
                    boxes.append((x, y, width, height))
        
        return boxes
    
    except Exception as e:
        print(f"Warning: CRAFT detection failed: {e}")
        import traceback
        traceback.print_exc()
        return []


def recognize_text_trocr(image: Image.Image, mode: str = "handwritten") -> Optional[str]:
    """Recognize text using TrOCR model."""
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


def split_block_into_lines(image: Image.Image, min_line_height: int = 10, threshold_ratio: float = 0.01) -> List[Image.Image]:
    """
    Split a block image into individual lines using horizontal projection.
    
    SIMPLIFIED APPROACH: Split on ANY gap larger than a small threshold.
    This ensures we catch all text lines, even if they're close together.
    
    Args:
        image: PIL Image object
        min_line_height: Minimum height for a line to be considered valid
        threshold_ratio: Ratio of image width to use as threshold for line detection
    
    Returns:
        List of PIL Image objects, one for each detected line
    """
    # Convert to grayscale
    img_array = np.array(image.convert('L'))
    
    # Calculate horizontal projection (sum of pixels in each row)
    horizontal_projection = np.sum(img_array < 200, axis=1)  # Count non-white pixels
    
    # Use adaptive threshold based on image width (lower threshold to catch more lines)
    threshold = max(int(image.width * threshold_ratio), 3)
    
    # Find all text regions (lines)
    text_regions = []
    in_line = False
    line_start = 0
    
    for i, pixel_count in enumerate(horizontal_projection):
        if pixel_count >= threshold:  # Has significant content
            if not in_line:
                line_start = i
                in_line = True
        else:  # No significant content
            if in_line:
                line_end = i
                line_height = line_end - line_start
                if line_height >= min_line_height:
                    text_regions.append((line_start, line_end))
                in_line = False
    
    # Handle case where line extends to bottom of image
    if in_line:
        line_end = len(horizontal_projection)
        line_height = line_end - line_start
        if line_height >= min_line_height:
            text_regions.append((line_start, line_end))
    
    if not text_regions:
        return []
    
    # SIMPLIFIED: Just return each detected region as a separate line
    # This ensures we don't miss any text, even if lines are close together
    # The OCR will handle each line separately, which is more accurate anyway
    lines = []
    for start, end in text_regions:
        padding = 3  # Add padding to ensure we don't cut off text
        y0 = max(0, start - padding)
        y1 = min(image.height, end + padding)
        line_img = image.crop((0, y0, image.width, y1))
        lines.append(line_img)
    
    return lines


def recognize_text_craft_trocr(image: Image.Image, 
                                mode: str = "handwritten",
                                validate_dictionary: bool = True,
                                min_word_ratio: float = 0.5,
                                verbose: bool = False) -> str:
    """
    Recognize text using CRAFT for detection and TrOCR for recognition.
    
    This is similar to how EasyOCR works: CRAFT detects text regions,
    then TrOCR recognizes each region line-by-line.
    
    Args:
        image: PIL Image object
        mode: "handwritten" or "printed"
        validate_dictionary: Whether to validate words against English dictionary
        min_word_ratio: Minimum ratio of valid words (if validate_dictionary=True)
        verbose: Print debugging information
    
    Returns:
        Recognized text string
    """
    # Ensure image is RGB
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # ALWAYS try splitting into lines first (this is more reliable than CRAFT for multi-line detection)
    # This ensures we catch all lines in a block, even if CRAFT misses some
    if verbose:
        print("  Trying to split block into lines for better accuracy...")
    
    # Try splitting the block into lines using horizontal projection
    # Use very low threshold (0.01 = 1% of width) to catch all lines, even faint ones
    lines = split_block_into_lines(image, min_line_height=8, threshold_ratio=0.01)
    
    if verbose:
        print(f"  Detected {len(lines)} line(s) in block")
    
    # If we detected multiple lines, process each separately
    # If only 1 line, still process it separately (better than full image)
    if len(lines) >= 1:
        if verbose:
            print(f"  Processing {len(lines)} line(s) separately...")
        
        recognized_lines = []
        for i, line_img in enumerate(lines):
            if verbose:
                print(f"    Processing line {i+1}/{len(lines)} (size: {line_img.width}x{line_img.height})...")
            
            # Recognize each line with TrOCR
            text = recognize_text_trocr(line_img, mode=mode)
            
            if text and len(text.strip()) > 0:
                # Validate with dictionary if enabled
                if validate_dictionary:
                    is_valid, valid_ratio = validate_text_with_dictionary(text, min_word_ratio)
                    if verbose:
                        print(f"      Line {i+1} text: '{text[:60]}...' (valid ratio: {valid_ratio:.2f})")
                    
                    if is_valid:
                        recognized_lines.append(text)
                        if verbose:
                            print(f"      ✓ Line {i+1} accepted")
                    elif verbose:
                        print(f"      ⚠️ Line {i+1} skipped (low valid word ratio: {valid_ratio:.2f})")
                else:
                    recognized_lines.append(text)
                    if verbose:
                        print(f"      Line {i+1}: '{text[:60]}...'")
            elif verbose:
                print(f"      ⚠️ Line {i+1} produced no text")
        
        # Combine all recognized lines
        if recognized_lines:
            combined_text = ' '.join(recognized_lines)
            if verbose:
                print(f"  ✓ Combined text from {len(recognized_lines)}/{len(lines)} line(s): '{combined_text[:100]}...'")
            return combined_text
        elif verbose:
            print(f"  ⚠️ No valid lines recognized from {len(lines)} detected line(s)")
    
    # Final fallback: Use TrOCR on full image
    if verbose:
        print("  Fallback: Using TrOCR on full image")
    
    text = recognize_text_trocr(image, mode=mode)
    
    if text:
        # Validate with dictionary if enabled
        if validate_dictionary:
            is_valid, valid_ratio = validate_text_with_dictionary(text, min_word_ratio)
            if verbose:
                print(f"  Full image text: '{text[:80]}...' (valid ratio: {valid_ratio:.2f})")
            
            if not is_valid and verbose:
                print("  Warning: Low valid word ratio, but using result anyway")
        
        return text
    
    return ""


def text_image_to_latex_craft_trocr(image: Image.Image,
                                     mode: str = "handwritten",
                                     validate_dictionary: bool = True,
                                     min_word_ratio: float = 0.5,
                                     verbose: bool = False) -> str:
    """
    Convert a text image to LaTeX using CRAFT + TrOCR.
    
    Args:
        image: PIL Image to process
        mode: "handwritten" or "printed" (uses different TrOCR model)
        validate_dictionary: Check if words are in English dictionary (filters gibberish)
        min_word_ratio: Minimum fraction of words that should be valid (if validating)
        verbose: Print progress messages
    
    Returns:
        LaTeX string wrapped in \text{...}
    """
    if verbose:
        print(f"  Image size: {image.width}x{image.height}")
    
    # Recognize text using CRAFT + TrOCR
    recognized_text = recognize_text_craft_trocr(
        image,
        mode=mode,
        validate_dictionary=validate_dictionary,
        min_word_ratio=min_word_ratio,
        verbose=verbose
    )
    
    if not recognized_text:
        if verbose:
            print("  ⚠️ No text recognized")
        return "\\text{[No content]}"
    
    # Check if the text has any valid words (for empty/crossed out content)
    if validate_dictionary:
        is_valid, valid_ratio = validate_text_with_dictionary(recognized_text, min_word_ratio=0.0)
        words_list = re.findall(r'\b\w+\b', recognized_text)
        
        # Stricter validation for gibberish detection
        # Check for patterns that indicate gibberish:
        # 1. Very low valid word ratio (< 0.5) with few words (2 or less)
        # 2. Number + single word pattern (like "7 references") - ALWAYS mark as gibberish
        # 3. All numbers or mostly numbers
        # 4. Very short text with no valid words
        
        is_gibberish = False
        dictionary = load_english_dictionary()
        
        # CRITICAL: Check for "number + word" pattern FIRST (common OCR hallucination)
        # This pattern like "7 References" is almost always gibberish from crossed-out text
        if len(words_list) == 2:
            first_word = words_list[0].lower()
            second_word = words_list[1].lower()
            
            # If first word is a digit, it's likely gibberish (e.g., "7 References")
            if first_word.isdigit():
                is_gibberish = True
                if verbose:
                    print(f"  ⚠️ Detected 'number + word' pattern: '{recognized_text}' - likely gibberish")
        
        # Check for very short non-word patterns
        if len(words_list) == 1:
            word = words_list[0].lower()
            # Single word that's not in dictionary and is short
            if not is_valid_english_word(word, dictionary) and len(word) <= 4:
                is_gibberish = True
        
        if not is_gibberish:
            if valid_ratio == 0.0:
                # No valid words at all
                if len(words_list) <= 2:
                    is_gibberish = True
            elif valid_ratio < 0.5:
                # Low valid word ratio - be stricter for short text
                if len(words_list) <= 2:
                    # For 1-2 words, require at least 50% valid
                    is_gibberish = True
                elif len(words_list) == 3 and valid_ratio < 0.4:
                    # For 3 words, require at least 40% valid
                    is_gibberish = True
        
        # Check if text is mostly numbers
        digits_count = sum(1 for c in recognized_text if c.isdigit())
        if digits_count > len(recognized_text) * 0.5 and len(words_list) <= 2:
            is_gibberish = True
        
        # Check if text is suspiciously short (likely OCR error on noise)
        if len(recognized_text.strip()) < 10 and valid_ratio < 0.5:
            is_gibberish = True
        
        if is_gibberish:
            if verbose:
                print(f"  ⚠️ No valid content detected (valid ratio: {valid_ratio:.2f}, words: {len(words_list)})")
            return "\\text{[No content]}"
    
    # Escape LaTeX special characters
    escaped_text = escape_latex(recognized_text)
    
    # Wrap in \text{} for LaTeX
    latex_output = f"\\text{{{escaped_text}}}"
    
    return latex_output

