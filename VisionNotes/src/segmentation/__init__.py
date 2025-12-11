"""
Segmentation module for VisionNotes.

Handles page segmentation into content blocks and post-processing.
"""

from .page_segmenter import segment_page_into_blocks, Block
from .iteration9_postprocess import (
    postprocess_blocks_for_iteration9,
    is_block_nested_in_other,
    is_block_just_variable,
    is_block_empty,
)

__all__ = [
    'segment_page_into_blocks',
    'Block',
    'postprocess_blocks_for_iteration9',
    'is_block_nested_in_other',
    'is_block_just_variable',
    'is_block_empty',
]

