"""
VisionNotes – Block Classification

Classifies image blocks as math or text using simple heuristic rules.
Uses the math and text OCR models to make decisions.

This is a simple, explainable heuristic-based classifier (not trained).
For future improvements, a trained classifier could be used.
"""

from typing import Tuple
from enum import Enum
from PIL import Image

from math_im2latex import math_image_to_latex
from text_im2latex import text_image_to_latex
from page_segmenter import Block


class BlockType(str, Enum):
    """Type of content in a block."""
    MATH = "math"
    TEXT = "text"


def is_math_latex(s: str) -> bool:
    """
    Check if a LaTeX string contains mathematical notation.
    
    Uses simple heuristics: counts common math tokens. If at least 2
    math tokens are present, the string is likely math.
    
    Args:
        s: LaTeX string to check
    
    Returns:
        True if the string appears to be math, False otherwise
    
    Note:
        This is a simple heuristic. A trained classifier could improve
        accuracy, especially for ambiguous cases.
    """
    # Common math tokens/patterns
    math_tokens = [
        "\\frac",      # Fractions
        "^",           # Superscripts
        "_",           # Subscripts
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
        "\\left",      # Left delimiter
        "\\right",     # Right delimiter
        "\\begin",     # Math environments
        "\\end",
        "\\matrix",
        "\\pmatrix",
        "\\bmatrix",
        "\\vmatrix",
        "\\cases",
        "\\align",
        "\\eqnarray",
    ]
    
    # Count how many math tokens appear in the string
    token_count = sum(1 for token in math_tokens if token in s)
    
    # If at least 2 math tokens are present, classify as math
    return token_count >= 2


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
    
    # Run text OCR model (default to handwritten mode)
    try:
        latex_text = text_image_to_latex(block.image, mode="handwritten")
    except Exception as e:
        print(f"Warning: Text OCR failed for block: {e}")
        latex_text = ""
    
    # Check if math LaTeX contains math tokens
    is_math_result_math = is_math_latex(latex_math) if latex_math else False
    
    # Check if text LaTeX contains math tokens (should be low for text)
    is_text_result_math = is_math_latex(latex_text) if latex_text else False
    
    # Decision logic:
    # If math model produced math-like output and text model didn't → math
    # Otherwise → text
    if is_math_result_math and not is_text_result_math:
        block_type = BlockType.MATH
        latex_string = latex_math
    else:
        # Default to text
        block_type = BlockType.TEXT
        
        # Try printed text model if handwritten didn't work well
        if not latex_text or len(latex_text.strip()) < 2:
            try:
                latex_string = text_image_to_latex(block.image, mode="printed")
            except Exception as e:
                print(f"Warning: Printed text OCR also failed: {e}")
                latex_string = latex_text if latex_text else "\\text{[OCR failed]}"
        else:
            latex_string = latex_text
    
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

