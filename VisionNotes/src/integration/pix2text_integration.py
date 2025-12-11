"""
Pix2Text integration for VisionNotes.

Wraps Pix2Text to do layout analysis and recognition. It's a pretrained model
that's pretty good at figuring out what's math and what's text, and gives us
LaTeX output. We use it as an option - if it's not available, we fall back
to our custom segmentation/classification pipeline.
"""

from typing import List, Dict, Tuple, Optional
from PIL import Image
import re
import os

# Try to import Pix2Text - it's optional
try:
    from pix2text import Pix2Text
    PIX2TEXT_AVAILABLE = True
except ImportError:
    PIX2TEXT_AVAILABLE = False
    print("Warning: Pix2Text not available. Install: pip install pix2text")

# Try to get dictionary validation for checking if text is gibberish
try:
    from src.ocr.craft_trocr_ocr import validate_text_with_dictionary
    DICTIONARY_VALIDATION_AVAILABLE = True
except ImportError:
    DICTIONARY_VALIDATION_AVAILABLE = False

# Cache the model so we don't reload it every time
_p2t_model = None


def get_pix2text_model():
    """Get the Pix2Text model, loading it if needed (cached so we only load once)."""
    global _p2t_model
    
    if not PIX2TEXT_AVAILABLE:
        return None
    
    if _p2t_model is None:
        try:
            # Initialize Pix2Text with default config
            _p2t_model = Pix2Text.from_config()
        except Exception as e:
            print(f"Warning: Could not initialize Pix2Text: {e}")
            return None
    
    return _p2t_model


def escape_latex_text(text: str) -> str:
    """
    Escape special LaTeX characters in text so they don't break compilation.
    
    Args:
        text: Plain text string
    
    Returns:
        Text with LaTeX special chars escaped
    """
    # LaTeX special characters that need escaping
    special_chars = {
        '\\': r'\textbackslash{}',
        '{': r'\{',
        '}': r'\}',
        '$': r'\$',
        '&': r'\&',
        '%': r'\%',
        '#': r'\#',
        '^': r'\textasciicircum{}',
        '_': r'\_',
        '~': r'\textasciitilde{}',
    }
    
    escaped = text
    for char, replacement in special_chars.items():
        escaped = escaped.replace(char, replacement)
    
    return escaped


def is_gibberish(text: str, min_word_ratio: float = 0.3) -> bool:
    """
    Check if text is gibberish or has no meaningful content.
    
    Uses dictionary validation and heuristics to detect:
    - OCR errors on math formulas
    - Crossed-out text
    - Random scribbles
    - Very short or empty text
    
    Args:
        text: Text to check
        min_word_ratio: Minimum ratio of valid words (default: 0.3)
    
    Returns:
        True if text is gibberish/no content, False otherwise
    """
    if not text or len(text.strip()) < 2:
        return True
    
    # Check for suspicious OCR error patterns
    suspicious_patterns = [
        'oct', 'xp', 'catby', 'latby', 'at-b', '--', 'bj.latby', 
        "a't", "ab't", 'acetyle', 'references'
    ]
    text_lower = text.lower()
    if any(pattern in text_lower for pattern in suspicious_patterns):
        return True
    
    # Check for OCR error patterns on math
    ocr_error_patterns = [
        r'[a-z]\s*[pP]\s*\d+',  # "xP 47" instead of "x^2"
        r'[a-z]t\s*-',  # "at-" instead of "a^2"
        r'[a-z]tby',  # "atby", "catby" instead of math
        r'[a-z]--[a-z]',  # "a--b" instead of "a-b"
    ]
    if any(re.search(pattern, text) for pattern in ocr_error_patterns):
        return True
    
    # Use dictionary validation if available
    if DICTIONARY_VALIDATION_AVAILABLE:
        try:
            is_valid, valid_ratio = validate_text_with_dictionary(text, min_word_ratio=0.0)
            words_list = re.findall(r'\b\w+\b', text)
            
            # Check for "number + word" pattern (common OCR hallucination)
            if len(words_list) == 2:
                first_word = words_list[0].lower()
                if first_word.isdigit():
                    return True
            
            # Very low valid word ratio with few words
            if valid_ratio < min_word_ratio and len(words_list) <= 2:
                return True
            
            # Mostly numbers
            digits_count = sum(1 for c in text if c.isdigit())
            if digits_count > len(text) * 0.5 and len(words_list) <= 2:
                return True
            
            # Very short text with low valid ratio
            if len(text.strip()) < 10 and valid_ratio < 0.5:
                return True
        except Exception:
            pass
    
    # Check for very short text (likely noise)
    words = re.findall(r'\b\w+\b', text)
    if len(words) == 0:
        return True
    if len(words) == 1 and len(words[0]) <= 2:
        return True
    
    return False


def recognize_page_blocks(image_path: str, verbose: bool = False) -> List[Dict]:
    """
    Use Pix2Text to analyze a full page image and return blocks in reading order.
    
    Args:
        image_path: Path to page image (JPG/PNG)
    
    Returns:
        List of block dictionaries, each with:
        {
            "bbox": (x0, y0, x1, y1),
            "type": "math" | "text" | "no_content",
            "latex": "<latex_string>",
        }
        
        Blocks are sorted by reading order (top-to-bottom, left-to-right).
    """
    if not PIX2TEXT_AVAILABLE:
        raise ImportError("Pix2Text not available. Install: pip install pix2text")
    
    p2t = get_pix2text_model()
    if p2t is None:
        raise RuntimeError("Could not initialize Pix2Text model")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    try:
        # Initialize blocks list
        blocks = []
        
        # Try recognize_page first for full page layout analysis
        # This returns layout information with positions and types
        layout_items = []
        
        try:
            page_result = p2t.recognize_page(image_path, resized_shape=768)
            
            # Pix2Text recognize_page returns a list of layout items
            # Each item typically has: type, bbox, text (for text) or latex (for math)
            if isinstance(page_result, dict):
                # If result is a dict, extract layout items
                layout_items = page_result.get('layout_items', page_result.get('items', []))
            elif isinstance(page_result, list):
                layout_items = page_result
            elif hasattr(page_result, 'items'):
                # If it's an object with items attribute
                layout_items = page_result.items if hasattr(page_result, 'items') else []
        except Exception as e:
            if verbose:
                print(f"  recognize_page failed: {e}, trying recognize_text_formula...")
        
        # If recognize_page didn't work, fallback to recognize_text_formula
        if not layout_items:
            try:
                # Use recognize_text_formula for mixed math+text
                mixed_result = p2t.recognize_text_formula(image_path, resized_shape=768, return_text=True)
                
                # recognize_text_formula returns a dict with 'text' and 'latex' keys
                if isinstance(mixed_result, dict):
                    # Create a single block from the mixed result
                    text_content = mixed_result.get('text', '')
                    latex_content = mixed_result.get('latex', '')
                    
                    # If both text and latex, create separate blocks
                    if latex_content:
                        layout_items.append({
                            'type': 'formula',
                            'latex': latex_content,
                            'bbox': None  # Will be set to full image
                        })
                    if text_content and not is_gibberish(text_content):
                        layout_items.append({
                            'type': 'text',
                            'text': text_content,
                            'bbox': None  # Will be set to full image
                        })
                elif isinstance(mixed_result, list):
                    layout_items = mixed_result
            except Exception as e:
                if verbose:
                    print(f"  recognize_text_formula also failed: {e}")
        
        # Process each layout item
        for item in layout_items:
            # Extract block information
            block_type = None
            latex_content = None
            bbox = None
            
            # Determine type and content
            item_type = item.get('type', '').lower() if isinstance(item, dict) else ''
            
            if 'formula' in item_type or 'math' in item_type or 'equation' in item_type:
                # Math/formula block
                block_type = "math"
                # Pix2Text returns LaTeX directly for formulas
                latex_content = item.get('latex', item.get('text', ''))
            elif 'text' in item_type or 'paragraph' in item_type:
                # Text block
                block_type = "text"
                text_content = item.get('text', '')
                
                # Check if it's gibberish/no content
                if is_gibberish(text_content):
                    block_type = "no_content"
                    latex_content = "\\text{[No content]}"
                else:
                    # Escape LaTeX and wrap in \text{}
                    escaped_text = escape_latex_text(text_content)
                    latex_content = f"\\text{{{escaped_text}}}"
            else:
                # Unknown type - try to infer from content
                text_content = item.get('text', '')
                latex_content_raw = item.get('latex', '')
                
                # If has LaTeX content, likely math
                if latex_content_raw:
                    block_type = "math"
                    latex_content = latex_content_raw
                elif text_content:
                    # Check if gibberish
                    if is_gibberish(text_content):
                        block_type = "no_content"
                        latex_content = "\\text{[No content]}"
                    else:
                        block_type = "text"
                        escaped_text = escape_latex_text(text_content)
                        latex_content = f"\\text{{{escaped_text}}}"
                else:
                    # No content
                    block_type = "no_content"
                    latex_content = "\\text{[No content]}"
            
            # Extract bounding box
            # Pix2Text may return bbox in different formats
            bbox_raw = item.get('bbox', item.get('position', None))
            if bbox_raw:
                if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) >= 4:
                    # Format: [x0, y0, x1, y1] or [x, y, w, h]
                    if len(bbox_raw) == 4:
                        x0, y0, x1, y1 = bbox_raw[:4]
                        # Check if it's width/height format
                        if x1 < x0 or y1 < y0:
                            # Likely [x, y, w, h] format
                            x, y, w, h = bbox_raw
                            bbox = (x, y, x + w, y + h)
                        else:
                            bbox = (x0, y0, x1, y1)
                elif isinstance(bbox_raw, dict):
                    # Dict format: {'x0': ..., 'y0': ..., 'x1': ..., 'y1': ...}
                    x0 = bbox_raw.get('x0', bbox_raw.get('x', 0))
                    y0 = bbox_raw.get('y0', bbox_raw.get('y', 0))
                    x1 = bbox_raw.get('x1', bbox_raw.get('x1', x0 + bbox_raw.get('w', 0)))
                    y1 = bbox_raw.get('y1', bbox_raw.get('y1', y0 + bbox_raw.get('h', 0)))
                    bbox = (x0, y0, x1, y1)
            
            # If no bbox, try to get from image dimensions
            if bbox is None:
                try:
                    img = Image.open(image_path)
                    # Use full image as bbox (fallback)
                    bbox = (0, 0, img.width, img.height)
                except Exception:
                    bbox = (0, 0, 100, 100)  # Default small bbox
            
            # Ensure bbox is valid (x0 < x1, y0 < y1)
            x0, y0, x1, y1 = bbox
            if x1 <= x0:
                x1 = x0 + 100
            if y1 <= y0:
                y1 = y0 + 100
            bbox = (x0, y0, x1, y1)
            
            # Only add blocks with valid content (skip no_content unless explicitly needed)
            if block_type != "no_content" or latex_content:
                blocks.append({
                    "bbox": bbox,
                    "type": block_type,
                    "latex": latex_content
                })
        
        # If no blocks found, try alternative approach
        if not blocks:
            try:
                # Fallback: use recognize_text_formula for mixed content
                mixed_result = p2t.recognize_text_formula(image_path, resized_shape=768, return_text=True)
                
                # Process mixed result
                if isinstance(mixed_result, dict):
                    text_content = mixed_result.get('text', '')
                    latex_content = mixed_result.get('latex', '')
                    
                    if latex_content:
                        # Has math
                        blocks.append({
                            "bbox": (0, 0, 100, 100),  # Default bbox
                            "type": "math",
                            "latex": latex_content
                        })
                    elif text_content and not is_gibberish(text_content):
                        # Has text
                        escaped_text = escape_latex_text(text_content)
                        blocks.append({
                            "bbox": (0, 0, 100, 100),  # Default bbox
                            "type": "text",
                            "latex": f"\\text{{{escaped_text}}}"
                        })
            except Exception as e:
                print(f"Warning: Pix2Text fallback failed: {e}")
        
        # Sort blocks by reading order: primarily by top y coordinate, secondarily by x
        blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        
        return blocks
    
    except Exception as e:
        print(f"Error in Pix2Text recognition: {e}")
        import traceback
        traceback.print_exc()
        return []


def recognize_page_blocks_simple(image_path: str) -> List[Dict]:
    """
    Simplified version that uses recognize_text_formula for each page.
    
    This is a fallback if recognize_page doesn't work as expected.
    """
    if not PIX2TEXT_AVAILABLE:
        raise ImportError("Pix2Text not available. Install: pip install pix2text")
    
    p2t = get_pix2text_model()
    if p2t is None:
        raise RuntimeError("Could not initialize Pix2Text model")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    try:
        # Use recognize_text_formula for mixed math+text
        result = p2t.recognize_text_formula(image_path, resized_shape=768, return_text=True)
        
        blocks = []
        
        # Extract text and math from result
        if isinstance(result, dict):
            text_content = result.get('text', '')
            latex_content = result.get('latex', '')
            
            # If has math, add as math block
            if latex_content:
                blocks.append({
                    "bbox": (0, 0, 100, 100),  # Default bbox
                    "type": "math",
                    "latex": latex_content
                })
            
            # If has text, add as text block (if not gibberish)
            if text_content and not is_gibberish(text_content):
                escaped_text = escape_latex_text(text_content)
                blocks.append({
                    "bbox": (0, 0, 100, 100),  # Default bbox
                    "type": "text",
                    "latex": f"\\text{{{escaped_text}}}"
                })
        elif isinstance(result, str):
            # Single string result - try to determine if math or text
            if is_gibberish(result):
                return []
            
            # Check if it looks like LaTeX math
            math_indicators = ['=', '\\frac', '\\sqrt', '^', '_', '\\sum', '\\int']
            if any(ind in result for ind in math_indicators):
                blocks.append({
                    "bbox": (0, 0, 100, 100),
                    "type": "math",
                    "latex": result
                })
            else:
                escaped_text = escape_latex_text(result)
                blocks.append({
                    "bbox": (0, 0, 100, 100),
                    "type": "text",
                    "latex": f"\\text{{{escaped_text}}}"
                })
        
        return blocks
    
    except Exception as e:
        print(f"Error in Pix2Text simple recognition: {e}")
        import traceback
        traceback.print_exc()
        return []

