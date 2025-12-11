"""
Post-processing functions to clean up segmentation results.

These help fix common issues like nested blocks, mixed math+text blocks,
and other segmentation quirks. Added in iteration 9, doesn't break anything
from earlier iterations.
"""

from typing import List, Tuple
from PIL import Image
import numpy as np
import cv2
import re

from src.segmentation.page_segmenter import Block
from src.classification.block_classifier import classify_block, BlockType


def is_block_nested_in_other(block: Block, other_blocks: List[Block], overlap_threshold: float = 0.6) -> bool:
    """
    Check if a block is nested inside another block.
    
    Sometimes segmentation creates a tiny block inside a bigger one (like a stray
    variable inside a sentence). This finds those and marks them for removal.
    
    Args:
        block: The block we're checking
        other_blocks: All the other blocks to check against
        overlap_threshold: How much overlap before we consider it nested (default 60%)
    
    Returns:
        True if this block is nested, False otherwise
    """
    x, y, w, h = block.bbox
    block_area = w * h
    
    for other_block in other_blocks:
        ox, oy, ow, oh = other_block.bbox
        other_area = ow * oh
        
        # Skip if it's the same block or if other block is smaller
        if block_area >= other_area * 0.8:  # Allow some size similarity
            continue
        
        # Calculate intersection
        x_overlap = max(0, min(x + w, ox + ow) - max(x, ox))
        y_overlap = max(0, min(y + h, oy + oh) - max(y, oy))
        overlap_area = x_overlap * y_overlap
        
        # Check if this block is mostly inside the other block
        if block_area > 0:
            overlap_ratio = overlap_area / block_area
            
            # If more than 60% of this block is inside the other, it's nested
            if overlap_ratio > overlap_threshold:
                # Also check if block center is inside other block
                block_center_x = x + w // 2
                block_center_y = y + h // 2
                
                # Check if center is inside (with some margin)
                margin = 5
                if (ox - margin <= block_center_x <= ox + ow + margin and 
                    oy - margin <= block_center_y <= oy + oh + margin):
                    return True
    
    return False


def is_block_just_variable(block: Block) -> bool:
    """
    Check if a block is just a single variable (like "y" from a fraction).
    
    These tiny blocks are usually noise - they're not complete formulas, just
    fragments that got split off. We should discard them.
    
    Args:
        block: Block to check
    
    Returns:
        True if it's just a variable, False otherwise
    """
    try:
        block_type, latex_output = classify_block(block)
        
        # If it's classified as math but has no "=" sign and is very short
        if block_type == BlockType.MATH:
            has_equals = "=" in latex_output
            # Very short output (likely just a variable) and no equals sign
            if not has_equals and len(latex_output.strip()) <= 3:
                return True
            
            # Also check if it's a very small block (likely just a variable)
            if block.width < 30 and block.height < 30 and not has_equals:
                return True
        
        return False
    except:
        return False


def is_block_empty(block: Block, min_content_ratio: float = 0.03) -> bool:
    """
    Check if a block is basically empty or just noise.
    
    Args:
        block: Block to check
        min_content_ratio: Minimum ratio of content pixels (default: 0.03 = 3%)
    
    Returns:
        True if block is empty/noise, False otherwise
    """
    if block.width < 10 or block.height < 10:
        return True
    
    # Convert to grayscale and threshold
    gray = np.array(block.image.convert("L"))
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    
    # Check content ratio
    total_pixels = block.width * block.height
    content_pixels = np.count_nonzero(binary)
    content_ratio = content_pixels / total_pixels if total_pixels > 0 else 0
    
    # Also check if the content is too sparse (scattered noise)
    # Calculate density: content pixels per unit area
    if content_ratio < min_content_ratio:
        return True
    
    # Additional check: if content is very sparse (less than 1% in any significant region)
    # Split into 4 quadrants and check each
    h_mid = block.height // 2
    w_mid = block.width // 2
    quadrants = [
        binary[0:h_mid, 0:w_mid],
        binary[0:h_mid, w_mid:],
        binary[h_mid:, 0:w_mid],
        binary[h_mid:, w_mid:]
    ]
    
    # If all quadrants have very low content, it's likely noise
    all_empty = True
    for quad in quadrants:
        if quad.size > 0:
            quad_ratio = np.count_nonzero(quad) / quad.size
            if quad_ratio > 0.01:  # At least 1% in one quadrant
                all_empty = False
                break
    
    return all_empty


def split_block_by_equals_sign(block: Block) -> List[Block]:
    """
    Split a block if it contains multiple "=" signs (likely multiple formulas).
    
    Uses horizontal projection to find gaps between formulas.
    
    Args:
        block: Block that may contain multiple formulas
    
    Returns:
        List of blocks (may be just the original if no split needed)
    """
    # First verify it actually has multiple "=" signs
    try:
        _, latex_output = classify_block(block)
        equals_count = latex_output.count("=")
        if equals_count < 2:
            return [block]
    except:
        return [block]
    
    # Convert to grayscale and threshold
    gray = np.array(block.image.convert("L"))
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    
    # Horizontal projection to find vertical gaps
    row_sum = np.sum(binary, axis=1)
    
    # Find significant gaps (regions with very little content)
    max_val = np.max(row_sum)
    mean_val = np.mean(row_sum)
    if max_val == 0:
        return [block]
    
    # Use both max-based and mean-based thresholds - take the more aggressive one
    threshold1 = max_val * 0.08  # 8% of max
    threshold2 = mean_val * 0.5   # 50% of mean
    threshold = min(threshold1, threshold2)  # More aggressive
    
    gaps = []
    in_gap = False
    gap_start = 0
    
    for i, val in enumerate(row_sum):
        if val < threshold:
            if not in_gap:
                in_gap = True
                gap_start = i
        else:
            if in_gap:
                in_gap = False
                gap_end = i
                gap_height = gap_end - gap_start
                # Consider gaps that are at least 3% of block height (very aggressive)
                if gap_height > block.height * 0.03:
                    gaps.append((gap_start, gap_end))
    
    # If still in gap at end
    if in_gap:
        gap_end = len(row_sum)
        gap_height = gap_end - gap_start
        if gap_height > block.height * 0.03:
            gaps.append((gap_start, gap_end))
    
    # If no significant gaps found, try vertical projection for horizontal splits
    if not gaps:
        col_sum = np.sum(binary, axis=0)
        max_col_val = np.max(col_sum)
        mean_col_val = np.mean(col_sum)
        if max_col_val > 0:
            col_threshold1 = max_col_val * 0.08
            col_threshold2 = mean_col_val * 0.5
            col_threshold = min(col_threshold1, col_threshold2)
            
            # Find vertical gap (for side-by-side formulas)
            best_gap_x = None
            best_gap_size = 0
            
            for i in range(block.width // 4, 3 * block.width // 4):
                if col_sum[i] < col_threshold:
                    # Check gap size
                    gap_size = 0
                    for j in range(i, min(i + 40, len(col_sum))):
                        if col_sum[j] < col_threshold:
                            gap_size += 1
                        else:
                            break
                    if gap_size > best_gap_size and gap_size >= 3:  # Very aggressive
                        best_gap_size = gap_size
                        best_gap_x = i + gap_size // 2
            
            if best_gap_x:
                x, y, w, h = block.bbox
                left_img = block.image.crop((0, 0, best_gap_x, h))
                right_img = block.image.crop((best_gap_x, 0, w, h))
                left_block = Block((x, y, best_gap_x, h), left_img)
                right_block = Block((x + best_gap_x, y, w - best_gap_x, h), right_img)
                
                # Verify both parts have "=" signs
                try:
                    _, left_latex = classify_block(left_block)
                    _, right_latex = classify_block(right_block)
                    if "=" in left_latex and "=" in right_latex:
                        return [left_block, right_block]
                except:
                    pass
    
    # If no significant gaps found, return original block
    if not gaps:
        return [block]
    
    # Split block at gaps
    x, y, w, h = block.bbox
    split_blocks = []
    current_y = 0
    
    for gap_start, gap_end in gaps:
        # Block before gap
        if gap_start > current_y + 3:  # At least 3 pixels
            block_h = gap_start - current_y
            block_img = block.image.crop((0, current_y, w, gap_start))
            new_bbox = (x, y + current_y, w, block_h)
            split_blocks.append(Block(new_bbox, block_img))
        
        current_y = gap_end
    
    # Final block after last gap
    if current_y < h - 3:
        block_h = h - current_y
        block_img = block.image.crop((0, current_y, w, h))
        new_bbox = (x, y + current_y, w, block_h)
        split_blocks.append(Block(new_bbox, block_img))
    
    # Verify split blocks have "=" signs
    verified_blocks = []
    for split_block in split_blocks:
        try:
            _, split_latex = classify_block(split_block)
            if "=" in split_latex:
                verified_blocks.append(split_block)
        except:
            verified_blocks.append(split_block)
    
    return verified_blocks if len(verified_blocks) > 1 else [block]


def split_block_math_and_text(block: Block) -> List[Block]:
    """
    Split a block based on horizontal whitespace (geometry-based).
    
    This function looks for a clear horizontal "blank band" (whitespace) in the middle
    region of a block and splits it into top and bottom sub-blocks. This is useful for
    cases where a block contains multiple lines (e.g., a math formula on top and text
    on bottom) that should be processed separately.
    
    The split is based primarily on image geometry (horizontal projection profile)
    rather than LaTeX output heuristics, making it more robust.
    
    Args:
        block: Block that may contain multiple lines separated by whitespace
    
    Returns:
        List of blocks (may be just the original if no split needed)
    """
    try:
        # Convert to grayscale and threshold
        gray = np.array(block.image.convert("L"))
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        
        # Compute horizontal projection profile
        row_sum = np.sum(binary, axis=1)  # 1D array, length = block.height
        
        if len(row_sum) == 0:
            return [block]
        
        # Define search region (middle 60% to avoid noise near borders)
        start_y = int(block.height * 0.20)
        end_y = int(block.height * 0.80)
        
        # Compute threshold for blank rows
        max_val = np.max(row_sum)
        mean_val = np.mean(row_sum)
        
        if max_val == 0:
            return [block]
        
        threshold = min(max_val * 0.08, mean_val * 0.4)
        
        # Find the largest contiguous gap (blank band) in the search region
        best_gap_start = None
        best_gap_end = None
        best_gap_size = 0
        
        min_gap = max(8, int(0.03 * block.height))  # Minimum gap size
        
        i = start_y
        while i < end_y:
            if row_sum[i] < threshold:
                # Found start of a potential gap
                gap_start = i
                gap_end = i
                
                # Extend the gap forward
                while gap_end < end_y and row_sum[gap_end] < threshold:
                    gap_end += 1
                
                gap_size = gap_end - gap_start
                
                # Keep the largest gap that meets minimum size
                if gap_size >= min_gap and gap_size > best_gap_size:
                    best_gap_size = gap_size
                    best_gap_start = gap_start
                    best_gap_end = gap_end
                
                i = gap_end
            else:
                i += 1
        
        # If we found a valid gap, split the block
        if best_gap_start is not None and best_gap_end is not None:
            # Compute split line at the middle of the gap
            split_y = (best_gap_start + best_gap_end) // 2
            
            # Create two sub-blocks
            x, y, w, h = block.bbox
            top_img = block.image.crop((0, 0, w, split_y))
            bottom_img = block.image.crop((0, split_y, w, h))
            
            top_block = Block((x, y, w, split_y), top_img)
            bottom_block = Block((x, y + split_y, w, h - split_y), bottom_img)
            
            # Verify both pieces are non-empty
            if is_block_empty(top_block) or is_block_empty(bottom_block):
                return [block]
            
            # Optionally classify each part as a weak confirmation
            # (but don't require different types - keep split if both are content-ful)
            try:
                top_type, top_latex = classify_block(top_block)
                bottom_type, bottom_latex = classify_block(bottom_block)
                
                # If they classify differently, that's a strong signal to keep the split
                if top_type != bottom_type:
                    return [top_block, bottom_block]
                
                # Even if same type, if both look content-ful, keep the split
                # (helps when classifier is noisy but geometry is clear)
                if not is_block_empty(top_block) and not is_block_empty(bottom_block):
                    return [top_block, bottom_block]
            except:
                # If classification fails, still keep the split if geometry is clear
                if not is_block_empty(top_block) and not is_block_empty(bottom_block):
                    return [top_block, bottom_block]
        
        # No valid gap found, return original block
        return [block]
        
    except Exception:
        return [block]


def merge_adjacent_text_blocks(blocks: List[Block]) -> List[Block]:
    """
    Merge adjacent blocks that are both text and should be one sentence.
    
    This merges small adjacent text boxes on the same line or same paragraph,
    but preserves large paragraph blocks that are already continuous.
    
    Args:
        blocks: List of blocks
    
    Returns:
        List of merged blocks
    """
    if len(blocks) < 2:
        return blocks
    
    merged = []
    i = 0
    
    while i < len(blocks):
        current_block = blocks[i]
        x1, y1, w1, h1 = current_block.bbox
        
        # Check if current block is already a large paragraph (don't merge with it)
        # Large blocks (width > 500px or height > 100px) are likely full paragraphs
        is_large_paragraph = (w1 > 500) or (h1 > 100)
        
        # Try to classify current block
        try:
            current_type, _ = classify_block(current_block)
            
            # If it's text, check if next block is also text and close
            if current_type == BlockType.TEXT and i + 1 < len(blocks):
                next_block = blocks[i + 1]
                x2, y2, w2, h2 = next_block.bbox
                
                # Don't merge if current block is already a large paragraph
                if is_large_paragraph:
                    merged.append(current_block)
                    i += 1
                    continue
                
                try:
                    next_type, _ = classify_block(next_block)
                    
                    if next_type == BlockType.TEXT:
                        # Check if blocks are close (likely same sentence/line)
                        # Check vertical distance (same line or adjacent lines)
                        vertical_overlap = min(y1 + h1, y2 + h2) - max(y1, y2)
                        min_height = min(h1, h2)
                        vertical_gap = y2 - (y1 + h1) if y2 > y1 else y1 - (y2 + h2)
                        
                        # Same line (significant vertical overlap) OR adjacent lines (small vertical gap)
                        same_line = vertical_overlap > min_height * 0.5
                        adjacent_lines = (vertical_gap >= 0 and vertical_gap < min_height * 1.5)
                        
                        if same_line or adjacent_lines:
                            # Check horizontal gap
                            if x2 > x1:
                                gap = x2 - (x1 + w1)
                            else:
                                gap = x1 - (x2 + w2)
                            
                            # If gap is small (less than 2x average width), merge
                            avg_width = (w1 + w2) / 2
                            if gap < avg_width * 2 and gap < 100:  # Reasonable gap
                                # Merge blocks
                                new_x = min(x1, x2)
                                new_y = min(y1, y2)
                                new_w = max(x1 + w1, x2 + w2) - new_x
                                new_h = max(y1 + h1, y2 + h2) - new_y
                                
                                # Create merged image
                                merged_img = Image.new('RGB', (new_w, new_h), 'white')
                                merged_img.paste(current_block.image, (x1 - new_x, y1 - new_y))
                                merged_img.paste(next_block.image, (x2 - new_x, y2 - new_y))
                                
                                merged_block = Block((new_x, new_y, new_w, new_h), merged_img)
                                merged.append(merged_block)
                                i += 2  # Skip next block
                                continue
                except:
                    pass
            
            merged.append(current_block)
            i += 1
        except:
            merged.append(current_block)
            i += 1
    
    return merged


def merge_tiny_math_denominators(blocks: List[Block]) -> List[Block]:
    """
    Merge very tiny math blocks that sit directly under a larger math line
    and are fully within its horizontal span. This handles cases where a fraction
    like x/y is accidentally split and the "y" denominator becomes its own tiny block.
    
    Args:
        blocks: List of blocks
    
    Returns:
        List of blocks with tiny denominators merged into their parent blocks
    """
    if len(blocks) < 2:
        return blocks
    
    # Sort by y-coordinate (top to bottom)
    sorted_blocks = sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))
    merged = []
    skip_indices = set()
    
    for i, current_block in enumerate(sorted_blocks):
        if i in skip_indices:
            continue
        
        x1, y1, w1, h1 = current_block.bbox
        
        # Look for tiny blocks below this one
        for j in range(i + 1, len(sorted_blocks)):
            if j in skip_indices:
                continue
            
            x2, y2, w2, h2 = sorted_blocks[j].bbox
            
            # Check if this is a tiny block (small area)
            block2_area = w2 * h2
            block1_area = w1 * h1
            
            # Tiny block should be much smaller (less than 20% of parent)
            if block2_area > block1_area * 0.2:
                continue
            
            # Check if tiny block is directly below (within reasonable vertical gap)
            vertical_gap = y2 - (y1 + h1)
            if vertical_gap < 0 or vertical_gap > h1 * 0.5:  # Not directly below or too far
                continue
            
            # Check if tiny block is fully within horizontal span of parent
            if x2 >= x1 and (x2 + w2) <= (x1 + w1):
                # This is likely a denominator - merge it
                new_x = x1
                new_y = y1
                new_w = w1
                new_h = (y2 + h2) - y1
                
                # Create merged image
                merged_img = Image.new('RGB', (new_w, new_h), 'white')
                merged_img.paste(current_block.image, (0, 0))
                merged_img.paste(sorted_blocks[j].image, (x2 - x1, y2 - y1))
                
                merged_block = Block((new_x, new_y, new_w, new_h), merged_img)
                merged.append(merged_block)
                skip_indices.add(j)
                break
        else:
            # No tiny block found below, keep original
            merged.append(current_block)
    
    return merged


def postprocess_blocks_for_iteration9(blocks: List[Block]) -> List[Block]:
    """
    Post-process blocks for iteration9: filter empty blocks, filter variables,
    remove nested blocks, split multi-formula blocks, split mixed math/text blocks, and merge adjacent text.
    
    This function is specific to iteration9 and does not affect iterations 7 and 8.
    
    Args:
        blocks: List of blocks from segmentation
    
    Returns:
        List of post-processed blocks
    """
    if not blocks:
        return []
    
    # Step 1: First, try to split blocks that need splitting (before removing nested)
    # This ensures we split multi-formula and mixed blocks first
    split_processed = []
    
    for block in blocks:
        # Filter empty blocks
        if is_block_empty(block):
            continue
        
        # Filter variables without "="
        if is_block_just_variable(block):
            continue
        
        # Try to split if contains multiple "=" signs
        try:
            _, latex_output = classify_block(block)
            equals_count = latex_output.count("=")
            
            if equals_count >= 2:
                # Multiple formulas - split it
                split_blocks = split_block_by_equals_sign(block)
                for split_block in split_blocks:
                    if not is_block_empty(split_block) and not is_block_just_variable(split_block):
                        split_processed.append(split_block)
                continue
        except:
            pass
        
        # Try to split based on horizontal whitespace (geometry-based)
        # This handles cases like Block 7 where a tall block contains multiple lines
        # separated by clear whitespace (e.g., math formula on top, text sentence on bottom)
        split_blocks = split_block_math_and_text(block)
        if len(split_blocks) > 1:
            # Only keep the split if both sub-blocks are valid
            valid_split_blocks = []
            for sb in split_blocks:
                if not is_block_empty(sb) and not is_block_just_variable(sb):
                    valid_split_blocks.append(sb)
            
            # If we have at least 2 valid sub-blocks, use them
            if len(valid_split_blocks) >= 2:
                split_processed.extend(valid_split_blocks)
                continue
        
        # If no splitting needed, add original block
        split_processed.append(block)
    
    # Step 2: Remove nested blocks (after splitting)
    # Sort by area (largest first) to check smaller blocks against larger ones
    sorted_blocks = sorted(split_processed, key=lambda b: b.width * b.height, reverse=True)
    non_nested_blocks = []
    
    for i, block in enumerate(sorted_blocks):
        # Check if this block is nested in any larger block
        larger_blocks = sorted_blocks[:i]  # All blocks before this one (larger)
        if not is_block_nested_in_other(block, larger_blocks):
            non_nested_blocks.append(block)
    
    # Step 3: Merge adjacent text blocks (for single sentences split into multiple blocks)
    # This merges small adjacent text boxes but preserves large paragraph blocks
    final_blocks = merge_adjacent_text_blocks(non_nested_blocks)
    
    # Step 4: (Optional) Merge tiny math blocks that are denominators under fractions
    # This handles cases where x/y is split and "y" becomes its own tiny block
    final_blocks = merge_tiny_math_denominators(final_blocks)
    
    return final_blocks

