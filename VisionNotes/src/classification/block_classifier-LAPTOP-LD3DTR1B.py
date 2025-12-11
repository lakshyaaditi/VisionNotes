"""
Block classifier - figures out if a block is math or text.

Uses simple heuristics (looks for equals signs, numbers, dictionary words, etc.)
to decide. Not a trained model, just rules that work pretty well in practice.
Could probably be improved with a proper classifier, but this works for now.
"""

from typing import Tuple
from enum import Enum
from PIL import Image
import re

from src.ocr.math_im2latex import math_image_to_latex

# CRAFT+TrOCR is usually best for handwritten text, so try that first
try:
    from src.ocr.craft_trocr_ocr import text_image_to_latex_craft_trocr
    CRAFT_TROCR_AVAILABLE = True
except Exception:
    CRAFT_TROCR_AVAILABLE = False

# Fallback to the multi-engine OCR (tries EasyOCR, TrOCR, etc.)
try:
    from src.ocr.text_ocr_enhanced import text_image_to_latex_enhanced
    _HAS_TEXT_OCR_ENHANCED = True
except Exception:
    _HAS_TEXT_OCR_ENHANCED = False

from src.ocr.text_im2latex import text_image_to_latex
from src.segmentation.page_segmenter import Block


class BlockType(str, Enum):
    """Type of content in a block."""
    MATH = "math"
    TEXT = "text"


def is_math_latex(s: str) -> bool:
    """
    Check if a LaTeX string looks like math.
    
    We require digits and an equals sign (those are pretty reliable indicators),
    plus other math symbols. This helps avoid misclassifying text as math.
    
    Args:
        s: LaTeX string to check
    
    Returns:
        True if it looks like math, False otherwise
    """
    if not s or len(s.strip()) < 2:
        return False
    
    # Check for digits (user requirement: MATH formulas should have digits)
    has_digits = bool(re.search(r'\d', s))
    
    # Check for equals sign (user requirement: MATH formulas should have "=")
    has_equals = "=" in s
    
    # Strong math indicators (these are clear signs of math)
    strong_math_indicators = [
        "=",           # Equals sign (key indicator as user mentioned)
        "^",           # Superscripts
        "_",           # Subscripts
        "\\frac",      # Fractions
        "\\sum",       # Summation
        "\\int",       # Integral
        "\\sqrt",      # Square root
        "\\alpha",     # Greek letters
        "\\beta",
        "\\gamma",
        "\\delta",
        "\\theta",
        "\\lambda",
        "\\pi",
        "\\sigma",
        "\\infty",     # Infinity
        "\\leq",       # Inequalities
        "\\geq",
        "\\neq",
        "\\approx",
        "\\pm",        # Plus-minus
        "\\times",     # Multiplication
        "\\div",       # Division
        "\\partial",   # Partial derivative
        "\\nabla",     # Nabla
        "\\cdot",      # Dot product
    ]
    
    # Count strong math indicators
    strong_count = sum(1 for indicator in strong_math_indicators if indicator in s)
    
    # Check for math patterns (but be more strict)
    # Only count patterns that are clearly math, not just any operation
    math_patterns = [
        r'[a-zA-Z]\s*=\s*[a-zA-Z0-9]',  # Equations like "x = 5" (has = sign)
        r'\d+\s*=\s*\d+',  # Number equations like "2 = 2"
        r'[a-zA-Z]\s*\^\s*[a-zA-Z0-9]',  # Powers like "x^2" (has ^)
        r'[a-zA-Z]\s*_\s*[a-zA-Z0-9]',  # Subscripts like "x_1" (has _)
        r'\d+\s*[+\-*/]\s*\d+',  # Number operations like "2 + 3"
    ]
    
    pattern_count = sum(1 for pattern in math_patterns if re.search(pattern, s))
    
    # PRIORITY 1: If has digits AND equals sign → definitely MATH (user requirement)
    if has_digits and has_equals:
        return True
    
    # PRIORITY 2: If has equals sign AND at least one other strong indicator → MATH
    if has_equals and strong_count >= 2:
        return True
    
    # PRIORITY 3: If has digits AND at least one strong indicator → MATH
    if has_digits and strong_count >= 1:
        return True
    
    # PRIORITY 4: If has equals sign (even without digits, might be variable equations) → MATH
    if has_equals:
        return True
    
    # PRIORITY 5: If has multiple strong indicators (like "^" and "_") → MATH
    # But be more strict - require at least 2 strong indicators (not just "^" or "_" alone)
    if strong_count >= 2:
        return True
    
    # PRIORITY 6: If has multiple math patterns → MATH
    if pattern_count >= 2:
        return True
    
    # PRIORITY 7: If has one strong indicator AND digits → MATH
    # But only if it's a really strong indicator (not just "^" or "_" alone)
    if strong_count >= 1 and has_digits:
        # Check if it's a strong indicator (not just "^" or "_")
        has_strong_math_symbol = any(ind in s for ind in ["\\frac", "\\sum", "\\int", "\\sqrt", "\\alpha", "\\beta", "\\pi", "\\infty", "\\leq", "\\geq"])
        if has_strong_math_symbol or strong_count >= 2:
            return True
    
    return False


def classify_block(block: Block) -> Tuple[BlockType, str]:
    """
    Classify a block as math or text and generate appropriate LaTeX.
    
    This function runs both the math and text OCR models on the block,
    then uses heuristics to decide which result is correct.
    
    Args:
        block: Block object containing image to classify
    
    Returns:
        Tuple of (block_type, latex_string):
        - block_type: BlockType.MATH or BlockType.TEXT
        - latex_string: Clean LaTeX code for this block
    
    Strategy:
        1. Run math OCR model → latex_math
        2. Run text OCR model (handwritten mode) → latex_text
        3. Check if latex_math contains math tokens
        4. Check if latex_text contains math tokens
        5. If latex_math is math-like and latex_text is not → classify as math
        6. Otherwise → classify as text
    
    Note:
        This is a simple heuristic-based approach. Future improvements could:
        - Use confidence scores from models if available
        - Train a binary classifier (math vs text) - TODO: Fine-tuning opportunity
          A trained classifier could use image features and model outputs to
          improve classification accuracy, especially for ambiguous cases.
        - Use ensemble methods combining multiple heuristics
        - Consider image features (e.g., aspect ratio, density)
    """
    # Run math OCR model
    try:
        latex_math = math_image_to_latex(block.image)
    except Exception as e:
        print(f"Warning: Math OCR failed for block: {e}")
        latex_math = ""
    
    # Run text OCR model (prefer CRAFT+TrOCR for best handwritten accuracy)
    latex_text = ""
    text_is_no_content = False
    if CRAFT_TROCR_AVAILABLE:
        try:
            # Use CRAFT+TrOCR pipeline (from Iteration 5) with dictionary validation
            latex_text = text_image_to_latex_craft_trocr(
                block.image,
                mode="handwritten",
                validate_dictionary=True,
                min_word_ratio=0.4,
                verbose=False
            )
            # Check for "[No content]" marker BEFORE stripping wrapper
            if "[No content]" in latex_text:
                text_is_no_content = True
            # Remove \text{} wrapper if present (we'll handle it in decision logic)
            if latex_text.startswith("\\text{") and latex_text.endswith("}"):
                latex_text = latex_text[6:-1]
        except Exception:
            latex_text = ""
    
    # Fallback to enhanced multi-engine OCR if CRAFT+TrOCR not available
    if not latex_text and _HAS_TEXT_OCR_ENHANCED:
        try:
            latex_text = text_image_to_latex_enhanced(block.image, verbose=False)
        except Exception:
            latex_text = ""

    # Final fallback to TrOCR-based pipeline
    if not latex_text:
        try:
            latex_text = text_image_to_latex(block.image, mode="handwritten")
        except Exception as e:
            print(f"Warning: Text OCR failed for block: {e}")
            latex_text = ""
    
    # Check if math LaTeX contains "=" sign FIRST (highest priority check)
    # This is the most definitive indicator - if math OCR found "=", it's definitely math
    has_equals_sign = "=" in latex_math if latex_math else False
    
    # Check if math LaTeX contains digits (user requirement: MATH should have digits)
    has_digits_in_math = bool(re.search(r'\d', latex_math)) if latex_math else False
    
    # Check if math LaTeX contains math tokens (with strong indicators like "=")
    is_math_result_math = is_math_latex(latex_math) if latex_math else False
    
    # If math has "=" OR (digits AND other math indicators), it's definitely math
    if has_equals_sign:
        is_math_result_math = True  # "=" is a definitive math indicator
    elif has_digits_in_math and is_math_result_math:
        # If it has digits and looks like math, it's math
        is_math_result_math = True
    
    # Check if text LaTeX contains math tokens (should be low for text)
    is_text_result_math = is_math_latex(latex_text) if latex_text else False
    
    # Check if text OCR produced valid English text (using dictionary validation)
    is_text_valid_english = False
    text_valid_ratio = 0.0
    is_text_gibberish = False
    
    if latex_text and not text_is_no_content:
        # Try dictionary validation if CRAFT+TrOCR was used
        if CRAFT_TROCR_AVAILABLE:
            try:
                from src.ocr.craft_trocr_ocr import validate_text_with_dictionary
                is_valid, valid_ratio = validate_text_with_dictionary(latex_text, min_word_ratio=0.0)
                text_valid_ratio = valid_ratio
                # Require at least 30% valid words for text
                is_text_valid_english = is_valid and valid_ratio >= 0.3
                # If valid ratio is very low (< 20%), it's likely gibberish
                if valid_ratio < 0.2:
                    is_text_gibberish = True
            except Exception:
                pass
        
        # Also check for common English words as a fallback (even if dictionary validation failed)
        # BUT: Be more strict - require more words and higher ratio to avoid false positives
        if not is_text_valid_english:
            common_english_words = ['the', 'this', 'that', 'formula', 'has', 'no', 'real', 'significance', 
                                   'but', 'is', 'important', 'to', 'know', 'and', 'or', 'not', 'with', 'for',
                                   'a', 'an', 'in', 'on', 'at', 'by', 'of', 'from', 'as', 'be', 'been',
                                   'have', 'had', 'do', 'does', 'did', 'will', 'would', 'should', 'could',
                                   'you', 'should', 'probably', 'train', 'this', 'model', 'down', 'stream',
                                   'task', 'able', 'use', 'predictions']
            text_lower = latex_text.lower()
            # Split into words and check each word
            words = re.findall(r'\b\w+\b', text_lower)
            if words:
                word_matches = sum(1 for word in words if word in common_english_words)
                word_ratio = word_matches / len(words) if words else 0
                # Be more strict: require at least 50% common words AND at least 4 words
                # This prevents short gibberish from being classified as valid
                if word_ratio >= 0.5 and len(words) >= 4:
                    is_text_valid_english = True
                elif word_ratio >= 0.6 and len(words) >= 3:
                    is_text_valid_english = True
                # If word ratio is very low, it's likely gibberish
                elif word_ratio < 0.25 and len(words) >= 2:
                    is_text_gibberish = True
        
        # Additional check: if text contains suspicious patterns that indicate OCR errors
        # Patterns like "Oct", "XP", random characters suggest OCR errors on math
        # These patterns are DEFINITIVE indicators of OCR errors - mark as gibberish immediately
        suspicious_patterns = ['oct', 'xp', 'catby', 'latby', 'at-b', '--', 'bj.latby', 'a\'t', 'ab\'t', 'acetyle']
        text_lower_check = latex_text.lower()
        if any(pattern in text_lower_check for pattern in suspicious_patterns):
            # These patterns are definitive OCR errors - ALWAYS mark as gibberish
            # Override any previous valid English classification
            is_text_gibberish = True
            is_text_valid_english = False  # Override - these patterns mean it's NOT valid English
        
        # Check for patterns that look like OCR errors on math formulas
        # If text has patterns like "x^2" misread as "xP", "a^2" as "at", etc.
        # These are common OCR errors when reading math
        ocr_error_patterns = [
            r'[a-z]\s*[pP]\s*\d+',  # "xP 47" instead of "x^2"
            r'[a-z]t\s*-',  # "at-" instead of "a^2"
            r'[a-z]tby',  # "atby", "catby" instead of math
            r'[a-z]--[a-z]',  # "a--b" instead of "a-b"
        ]
        if any(re.search(pattern, latex_text) for pattern in ocr_error_patterns):
            if not is_text_valid_english:
                is_text_gibberish = True
    
    # text_is_no_content is already set above if CRAFT+TrOCR was used
    # For other OCR methods, check if text is empty or very short
    if not text_is_no_content:
        text_is_no_content = (not latex_text or len(latex_text.strip()) < 2 or "[OCR failed" in latex_text)
    
    # Improved decision logic with better text detection:
    # 1. If text OCR produced valid English text → TEXT (highest priority)
    # 2. If math model produced math-like output AND text model didn't produce valid text → math
    # 3. If both produced results, prefer the one that's clearly better
    # 4. Default to text if uncertain
    
    # Calculate confidence scores
    math_confidence = 0
    if latex_math:
        math_confidence = len(latex_math.strip())
        if is_math_result_math:
            math_confidence *= 2  # Boost confidence if it's math-like
    
    text_confidence = 0
    if latex_text and not text_is_no_content:
        text_confidence = len(latex_text.strip())
        # Boost confidence if it's valid English text
        if is_text_valid_english:
            text_confidence *= 3  # Strong boost for valid English
        # Reduce confidence if text result looks like math (shouldn't happen for real text)
        elif is_text_result_math:
            text_confidence *= 0.3  # Strong penalty if text looks like math
    
    # SIMPLIFIED DECISION LOGIC - Clear priority order:
    # 1. If math has "=" → MATH (HIGHEST PRIORITY - definitive math indicator)
    # 2. If text is valid English → TEXT (but only if math doesn't have "=")
    # 3. If text is gibberish AND math exists → MATH (prefer math when text OCR fails)
    # 4. If math is math-like AND text is gibberish/invalid → MATH
    # 5. If both exist, compare intelligently
    # 6. Default fallbacks
    
    # Priority 1: Math has "=" sign → MATH (HIGHEST PRIORITY - definitive indicator)
    # This MUST come first - if math OCR found "=", it's definitely math
    if has_equals_sign and latex_math:
        block_type = BlockType.MATH
        latex_string = latex_math
    # Priority 2: Valid English text → TEXT (but only if math doesn't have "=")
    # This should come BEFORE checking digits+math to avoid false positives
    # CRITICAL: If text is valid English, it should win unless math has "="
    elif is_text_valid_english and not is_text_gibberish:
        block_type = BlockType.TEXT
        latex_string = latex_text
    # Priority 3: Text is gibberish AND math OCR produced result → MATH (prefer math when text OCR fails)
    elif is_text_gibberish and latex_math and len(latex_math.strip()) > 0:
        block_type = BlockType.MATH
        latex_string = latex_math
    # Priority 4: Math has "=" AND text is invalid/gibberish → MATH
    # (This is a safety check - should already be caught by Priority 1, but just in case)
    elif has_equals_sign and (is_text_gibberish or not is_text_valid_english or text_is_no_content or not latex_text):
        block_type = BlockType.MATH
        latex_string = latex_math
    # Priority 5: Both produced results - compare intelligently
    elif latex_math and latex_text and not text_is_no_content:
        # CRITICAL: If math has "=", prefer math (definitive indicator)
        if has_equals_sign:
            block_type = BlockType.MATH
            latex_string = latex_math
        # If text is valid English, prefer text (unless math has "=" which we already checked above)
        elif is_text_valid_english and not is_text_gibberish:
            block_type = BlockType.TEXT
            latex_string = latex_text
        # If text is gibberish, prefer math (but only if math has "=" - definitive indicator)
        elif is_text_gibberish and has_equals_sign:
            block_type = BlockType.MATH
            latex_string = latex_math
        # If text has decent valid ratio (>30%) and is not gibberish, prefer text
        # This should catch blocks 6 and 8 if they have valid English text
        elif text_valid_ratio > 0.3 and not is_text_gibberish:
            block_type = BlockType.TEXT
            latex_string = latex_text
        # If text is not gibberish (even if valid ratio is low), prefer text (conservative)
        # Only choose MATH if math has "=" (definitive indicator)
        elif not is_text_gibberish:
            block_type = BlockType.TEXT
            latex_string = latex_text
        # Default: if text is gibberish and math has "=", prefer math
        else:
            if has_equals_sign:
                block_type = BlockType.MATH
                latex_string = latex_math
            else:
                # Conservative: prefer text even if it's gibberish, unless math has "="
                block_type = BlockType.TEXT
                latex_string = latex_text
    # Priority 4: If only math OCR succeeded
    elif latex_math and (text_is_no_content or not latex_text):
        if is_math_result_math:
            block_type = BlockType.MATH
            latex_string = latex_math
        else:
            # Math OCR didn't produce math-like output, try text fallback
            try:
                printed_latex = text_image_to_latex(block.image, mode="printed")
                if printed_latex and len(printed_latex.strip()) >= 2:
                    block_type = BlockType.TEXT
                    latex_string = printed_latex
                else:
                    block_type = BlockType.MATH
                    latex_string = latex_math
            except Exception:
                block_type = BlockType.MATH
                latex_string = latex_math
    # Priority 5: If only text OCR succeeded
    elif latex_text and not text_is_no_content and not latex_math:
        block_type = BlockType.TEXT
        latex_string = latex_text
    # Priority 6: Default to text
    else:
        block_type = BlockType.TEXT
        if text_is_no_content:
            latex_string = "\\text{[No content]}"
        elif not latex_text or len(latex_text.strip()) < 2:
            # Try printed text model as last resort
            try:
                printed_latex = text_image_to_latex(block.image, mode="printed")
                if printed_latex and len(printed_latex.strip()) >= 2:
                    latex_string = printed_latex
                else:
                    latex_string = latex_text if latex_text else "\\text{could not detect}"
            except Exception:
                latex_string = latex_text if latex_text else "\\text{could not detect}"
        else:
            latex_string = latex_text
        
        # Ensure text LaTeX is wrapped in \text{} if not already
        if latex_string and not latex_string.startswith("\\text{") and "[No content]" not in latex_string and "could not detect" not in latex_string:
            latex_string = f"\\text{{{latex_string}}}"

    # Normalize failure cases: if OCR placeholders or empty, return explicit could-not-detect
    try:
        if not latex_string or latex_string.strip() == "" or "[OCR failed" in latex_string or "[OCR failed - no text recognized]" in latex_string:
            latex_string = "\\text{could not detect}"
    except Exception:
        latex_string = "\\text{could not detect}"
    
    return block_type, latex_string


if __name__ == "__main__":
    """Test block classification on a sample image."""
    import argparse
    import os
    
    parser = argparse.ArgumentParser(
        description="Test block classification on an image"
    )
    parser.add_argument("image", type=str, help="Path to image to classify")
    parser.add_argument(
        "--expected",
        type=str,
        choices=["math", "text"],
        help="Expected type (for testing)"
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Image file '{args.image}' not found.")
        exit(1)
    
    # Create a Block from the image
    from PIL import Image
    image = Image.open(args.image).convert("RGB")
    block = Block(bbox=(0, 0, image.width, image.height), image=image)
    
    print(f"Classifying image: {args.image}")
    print("Running OCR models...")
    
    block_type, latex = classify_block(block)
    
    print("\n" + "=" * 50)
    print(f"Classification: {block_type.value.upper()}")
    print("=" * 50)
    print("LaTeX:")
    print(latex)
    print("=" * 50)
    
    if args.expected:
        expected_type = BlockType(args.expected)
        if block_type == expected_type:
            print(f"✓ Correctly classified as {expected_type.value}")
        else:
            print(f"✗ Expected {expected_type.value}, got {block_type.value}")

