"""
Integration module for VisionNotes.

Handles integration with external tools like Pix2Text.
"""

from .pix2text_integration import recognize_page_blocks, PIX2TEXT_AVAILABLE

__all__ = ['recognize_page_blocks', 'PIX2TEXT_AVAILABLE']

