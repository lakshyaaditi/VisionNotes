"""
Classification module for VisionNotes.

Handles block classification (MATH vs TEXT).
"""

from .block_classifier import classify_block, BlockType

__all__ = ['classify_block', 'BlockType']

