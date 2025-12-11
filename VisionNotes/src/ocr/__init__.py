"""
OCR module for VisionNotes.

Handles optical character recognition for both math and text content.
"""

from .math_im2latex import math_image_to_latex
from .text_im2latex import text_image_to_latex, escape_latex

__all__ = [
    'math_image_to_latex',
    'text_image_to_latex',
    'escape_latex',
]

