"""
Page segmentation - finds content blocks on a page.

Uses OpenCV to find contours and group them into blocks. Assumes text is mostly
horizontal (doesn't handle heavy rotation well). Filters out noise and small
components, then sorts blocks top-to-bottom, left-to-right.

It's a simple heuristic-based approach, not deep learning. Works well for most
cases, but might struggle with overlapping content or very tightly packed text.
"""

from typing import List, Tuple
from PIL import Image
import numpy as np
import cv2


class Block:
    """
    A content block from a segmented page.
    
    Attributes:
        bbox: (x, y, w, h) bounding box coordinates
        image: Cropped PIL Image of this block
    """
    
    def __init__(self, bbox: Tuple[int, int, int, int], image: Image.Image):
        """
        Create a new block.
        
        Args:
            bbox: (x, y, width, height) bounding box
            image: Cropped image of this block
        """
        self.bbox = bbox
        self.image = image
    
    @property
    def x(self) -> int:
        """Left coordinate of bounding box."""
        return self.bbox[0]
    
    @property
    def y(self) -> int:
        """Top coordinate of bounding box."""
        return self.bbox[1]
    
    @property
    def width(self) -> int:
        """Width of bounding box."""
        return self.bbox[2]
    
    @property
    def height(self) -> int:
        """Height of bounding box."""
        return self.bbox[3]


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Preprocess image for segmentation: convert to grayscale, remove noise, and apply threshold.
    
    Enhanced preprocessing includes:
    - Background noise reduction
    - Contrast enhancement
    - Morphological operations to connect related components
    
    Args:
        image: PIL Image in RGB or grayscale
    
    Returns:
        Binary numpy array (thresholded image)
    """
    # Convert PIL to numpy array
    img_array = np.array(image.convert('L'))  # Convert to grayscale
    
    # Step 1: Remove background noise using bilateral filter (preserves edges)
    denoised = cv2.bilateralFilter(img_array, 9, 75, 75)
    
    # Step 2: Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    # Step 3: Apply adaptive thresholding for better results with varying lighting
    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,  # Increased block size for better noise handling
        10   # Increased constant for better separation
    )
    
    # Step 4: Remove small noise using morphological opening
    kernel_small = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small, iterations=1)
    
    # Step 5: Connect nearby components (helps merge parts of same formula)
    # Use horizontal dilation to connect horizontally separated components (like equals signs, division bars)
    # Increased for better connection of formula parts (especially for printed formulas)
    kernel_horizontal = np.ones((1, 50), np.uint8)  # Increased from 30 to 50 for better formula connection
    binary = cv2.dilate(binary, kernel_horizontal, iterations=1)
    
    # Step 5b: Also use vertical dilation to connect superscripts/subscripts and square root symbols
    # This helps capture full equations with vertical components (square roots, fractions, division)
    # Increased to better connect vertical formula elements
    kernel_vertical = np.ones((8, 1), np.uint8)  # Increased from 4 to 8 to better connect vertical elements
    binary = cv2.dilate(binary, kernel_vertical, iterations=1)
    
    # Step 6: Apply closing to smooth and connect nearby regions
    # Larger kernel to better connect formula parts
    kernel_close = np.ones((5, 5), np.uint8)  # Increased from 3x3 to 5x5 for better connection
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    
    return binary


def find_content_blocks(binary_image: np.ndarray, min_area: int = 100) -> List[Tuple[int, int, int, int]]:
    """
    Find bounding boxes of content blocks using contour detection.
    
    Enhanced filtering to better handle handwritten content and reduce false positives.
    
    Args:
        binary_image: Binary (thresholded) image
        min_area: Minimum area in pixels to consider as valid content (default: 100)
    
    Returns:
        List of bounding boxes as (x, y, w, h) tuples
    """
    # Find contours
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bounding_boxes = []
    
    # Calculate image dimensions for relative filtering
    img_height, img_width = binary_image.shape
    
    for contour in contours:
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        
        # Filter out very small components (noise)
        area = w * h
        if area < min_area:
            continue
        
        # Filter out components that are too small relative to image size
        relative_area = area / (img_width * img_height)
        if relative_area < 0.0001:  # Less than 0.01% of image
            continue
        
        # Filter out very thin or very short components (likely noise)
        # But be more lenient for handwritten content
        aspect_ratio = w / h if h > 0 else 0
        if aspect_ratio < 0.05 or aspect_ratio > 100:  # More lenient thresholds
            continue
        
        # Filter out components that are too small in either dimension
        # (helps remove stray dots and noise)
        if w < 5 or h < 5:
            continue
        
        # Additional check: contour area vs bounding box area
        # Real content should have reasonable fill ratio
        # Lowered threshold for handwritten content which can be sparser
        contour_area = cv2.contourArea(contour)
        fill_ratio = contour_area / area if area > 0 else 0
        if fill_ratio < 0.05:  # Lowered from 0.1 to 0.05 for handwritten content
            continue
        
        bounding_boxes.append((x, y, w, h))
    
    return bounding_boxes


def merge_overlapping_boxes(boxes: List[Tuple[int, int, int, int]], 
                           overlap_threshold: float = 0.3,  # Reduced to 0.3 for better merging of formula parts
                           horizontal_gap_threshold: float = 100,  # Increased to 100 to better merge formula parts (division, square roots)
                           vertical_gap_threshold: float = 30) -> List[Tuple[int, int, int, int]]:  # Increased to 30 for better vertical merging
    """
    Merge overlapping or nearby bounding boxes that likely belong to the same line/formula.
    
    Enhanced merging logic:
    - Merges boxes with vertical overlap (same line)
    - Merges horizontally close boxes (parts of same formula)
    - Handles gaps between formula components
    
    Args:
        boxes: List of (x, y, w, h) bounding boxes
        overlap_threshold: Minimum overlap ratio to merge boxes (default: 0.3, lowered for better merging)
        horizontal_gap_threshold: Maximum horizontal gap to merge (pixels, default: 50)
        vertical_gap_threshold: Maximum vertical gap to merge (pixels, default: 30)
    
    Returns:
        List of merged bounding boxes
    """
    if not boxes:
        return []
    
    # Sort boxes by y-coordinate (top to bottom), then by x (left to right)
    sorted_boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    
    merged = []
    
    for current_box in sorted_boxes:
        x, y, w, h = current_box
        current_bottom = y + h
        current_right = x + w
        current_center_y = y + h // 2
        current_center_x = x + w // 2
        
        # Try to merge with existing boxes
        merged_with_existing = False
        
        for i, existing_box in enumerate(merged):
            ex, ey, ew, eh = existing_box
            existing_bottom = ey + eh
            existing_right = ex + ew
            existing_center_y = ey + eh // 2
            existing_center_x = ex + ew // 2
            
            # Calculate overlaps and gaps
            vertical_overlap = min(current_bottom, existing_bottom) - max(y, ey)
            horizontal_overlap = min(current_right, existing_right) - max(x, ex)
            min_height = min(h, eh)
            min_width = min(w, ew)
            
            # Check 1: Vertical overlap (same line) - merge if significant overlap
            # But be very strict - only merge if there's substantial overlap (at least 60% of smaller height)
            if vertical_overlap > 0 and min_height > 0:
                overlap_ratio = vertical_overlap / min_height
                # Require higher overlap ratio AND check if boxes are similar in size
                # If boxes are very different in size, they're likely separate blocks
                size_ratio = min(w, ew) / max(w, ew) if max(w, ew) > 0 else 0
                height_ratio = min(h, eh) / max(h, eh) if max(h, eh) > 0 else 0
                
                # Only merge if:
                # 1. High overlap ratio (at least 0.5, but we'll use overlap_threshold)
                # 2. Boxes are similar in size (at least 40% size similarity)
                # 3. Not too far apart horizontally (check horizontal gap)
                horizontal_gap_check = abs(current_center_x - existing_center_x) - (w + ew) / 2
                
                if (overlap_ratio > overlap_threshold and 
                    size_ratio > 0.4 and 
                    height_ratio > 0.4 and
                    horizontal_gap_check < max(w, ew) * 0.5):  # Not too far apart
                    # Merge boxes
                    new_x = min(x, ex)
                    new_y = min(y, ey)
                    new_w = max(current_right, existing_right) - new_x
                    new_h = max(current_bottom, existing_bottom) - new_y
                    merged[i] = (new_x, new_y, new_w, new_h)
                    merged_with_existing = True
                    break
            
            # Check 2: Horizontally close boxes (parts of same formula)
            # Check if boxes are on similar horizontal line and close horizontally
            vertical_distance = abs(current_center_y - existing_center_y)
            avg_height = (h + eh) / 2
            
            # Stricter vertical check - only merge if boxes are on very similar horizontal line
            if vertical_distance < max(vertical_gap_threshold, avg_height * 0.3):  # Reduced from 0.5 to 0.3
                # Check horizontal gap
                if current_right < ex:  # Current is to the left
                    horizontal_gap = ex - current_right
                elif x > existing_right:  # Current is to the right
                    horizontal_gap = x - existing_right
                else:  # They overlap horizontally
                    horizontal_gap = 0
                
                # Calculate minimum gap requirement based on box sizes
                # Separate blocks should have at least this much gap
                min_required_gap = min(w, ew) * 0.1  # At least 10% of smaller box width
                
                # Adaptive horizontal gap threshold based on box sizes
                # Larger boxes can have larger gaps (for formulas with equals signs, division)
                # More aggressive for better formula merging
                adaptive_horizontal_threshold = max(
                    horizontal_gap_threshold,
                    (w + ew) / 2 * 0.25  # Increased to 0.25 (25% of average width) for better formula merging
                )
                
                # Only merge if gap is small AND doesn't exceed minimum required gap for separate blocks
                # Additional checks: boxes should be similar in size and not too far apart
                size_ratio = min(w, ew) / max(w, ew) if max(w, ew) > 0 else 0
                height_ratio = min(h, eh) / max(h, eh) if max(h, eh) > 0 else 0
                
                if (horizontal_gap < adaptive_horizontal_threshold and 
                    horizontal_gap < min_required_gap * 4.0 and  # Increased from 2.5 to 4.0 for better merging
                    size_ratio > 0.2 and  # Reduced from 0.3 to 0.2 - allow more size variation (for formulas with different sized parts)
                    height_ratio > 0.2):  # Reduced from 0.3 to 0.2 - allow more height variation (for square roots, fractions)
                    # Additional check: if gap is significant relative to box sizes, don't merge
                    gap_ratio = horizontal_gap / min(w, ew) if min(w, ew) > 0 else float('inf')
                    if gap_ratio < 0.35:  # Increased from 0.20 to 0.35 - Allow larger gaps for formula parts
                        # Final check: if boxes are very different in aspect ratio, they might be different content types
                        aspect_ratio_1 = w / h if h > 0 else 0
                        aspect_ratio_2 = ew / eh if eh > 0 else 0
                        aspect_ratio_diff = abs(aspect_ratio_1 - aspect_ratio_2) / max(aspect_ratio_1, aspect_ratio_2) if max(aspect_ratio_1, aspect_ratio_2) > 0 else 0
                        
                        # If aspect ratios are very different (>50% difference), don't merge (likely different content)
                        if aspect_ratio_diff < 0.5:
                            # Merge horizontally close boxes
                            new_x = min(x, ex)
                            new_y = min(y, ey)
                            new_w = max(current_right, existing_right) - new_x
                            new_h = max(current_bottom, existing_bottom) - new_y
                            merged[i] = (new_x, new_y, new_w, new_h)
                            merged_with_existing = True
                            break
        
        if not merged_with_existing:
            merged.append(current_box)
    
    # Second pass: merge any remaining close boxes
    # This helps catch cases where first pass didn't merge everything
    if len(merged) > 1:
        final_merged = []
        for current_box in merged:
            x, y, w, h = current_box
            current_bottom = y + h
            current_right = x + w
            current_center_y = y + h // 2
            
            merged_again = False
            for i, existing_box in enumerate(final_merged):
                ex, ey, ew, eh = existing_box
                existing_bottom = ey + eh
                existing_right = ex + ew
                existing_center_y = ey + eh // 2
                
                # Check if boxes are close (within thresholds)
                vertical_distance = abs(current_center_y - existing_center_y)
                avg_height = (h + eh) / 2
                
                # Calculate horizontal gap
                if current_right < ex:  # Current is to the left
                    horizontal_gap = ex - current_right
                elif x > existing_right:  # Current is to the right
                    horizontal_gap = x - existing_right
                else:  # They overlap
                    horizontal_gap = 0
                
                # Adaptive thresholds for second pass
                adaptive_vertical = max(vertical_gap_threshold, avg_height * 0.5)
                adaptive_horizontal = max(
                    horizontal_gap_threshold,
                    (w + ew) / 2 * 0.3
                )
                
                if vertical_distance < adaptive_vertical and horizontal_gap < adaptive_horizontal:
                    new_x = min(x, ex)
                    new_y = min(y, ey)
                    new_w = max(current_right, existing_right) - new_x
                    new_h = max(current_bottom, existing_bottom) - new_y
                    final_merged[i] = (new_x, new_y, new_w, new_h)
                    merged_again = True
                    break
            
            if not merged_again:
                final_merged.append(current_box)
        
        # Third pass: aggressive merging for same-line boxes (handles equals signs)
        # This specifically targets formulas that were split at "="
        if len(final_merged) > 1:
            third_pass_merged = []
            for current_box in final_merged:
                x, y, w, h = current_box
                current_bottom = y + h
                current_right = x + w
                current_center_y = y + h // 2
                
                merged_third = False
                for i, existing_box in enumerate(third_pass_merged):
                    ex, ey, ew, eh = existing_box
                    existing_bottom = ey + eh
                    existing_right = ex + ew
                    existing_center_y = ey + eh // 2
                    
                    # Very lenient check for same-line boxes
                    vertical_distance = abs(current_center_y - existing_center_y)
                    avg_height = (h + eh) / 2
                    
                    # If boxes are on the same line (within 60% of average height)
                    if vertical_distance < avg_height * 0.6:
                        # Check horizontal gap
                        if current_right < ex:
                            horizontal_gap = ex - current_right
                        elif x > existing_right:
                            horizontal_gap = x - existing_right
                        else:
                            horizontal_gap = 0
                        
                        # Very lenient horizontal gap for same-line boxes
                        # This helps merge formulas split at "="
                        max_gap = max(horizontal_gap_threshold * 1.5, (w + ew) / 2 * 0.5)
                        
                        if horizontal_gap < max_gap:
                            new_x = min(x, ex)
                            new_y = min(y, ey)
                            new_w = max(current_right, existing_right) - new_x
                            new_h = max(current_bottom, existing_bottom) - new_y
                            third_pass_merged[i] = (new_x, new_y, new_w, new_h)
                            merged_third = True
                            break
                
                if not merged_third:
                    third_pass_merged.append(current_box)
            
            return third_pass_merged
        
        return final_merged
    
    return merged


def sort_blocks_by_reading_order(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """
    Sort bounding boxes in reading order (top-to-bottom, left-to-right).
    
    Args:
        boxes: List of (x, y, w, h) bounding boxes
    
    Returns:
        Sorted list of bounding boxes
    """
    if not boxes:
        return []
    
    # Group boxes into lines based on y-coordinate
    # Boxes with similar y-coordinates are considered on the same line
    lines: List[List[Tuple[int, int, int, int]]] = []
    tolerance = 20  # Y-coordinate tolerance for grouping into lines
    
    for box in boxes:
        x, y, w, h = box
        box_center_y = y + h // 2
        
        # Find which line this box belongs to
        placed = False
        for line in lines:
            if line:
                # Check if box center is within tolerance of line's y-coordinate
                line_y = line[0][1] + line[0][3] // 2
                if abs(box_center_y - line_y) < tolerance:
                    line.append(box)
                    placed = True
                    break
        
        if not placed:
            lines.append([box])
    
    # Sort lines by y-coordinate (top to bottom)
    lines.sort(key=lambda line: line[0][1])
    
    # Sort boxes within each line by x-coordinate (left to right)
    for line in lines:
        line.sort(key=lambda box: box[0])
    
    # Flatten back to list
    sorted_boxes = []
    for line in lines:
        sorted_boxes.extend(line)
    
    return sorted_boxes


def merge_vertical_adjacent_boxes(boxes: List[Tuple[int, int, int, int]],
                                  max_vertical_gap: int = 20) -> List[Tuple[int, int, int, int]]:
    """
    Merge boxes that are vertically adjacent and likely part of the same paragraph.

    Args:
        boxes: List of (x, y, w, h)
        max_vertical_gap: Maximum vertical gap in pixels to consider merging

    Returns:
        Merged list of boxes
    """
    if not boxes:
        return []

    # Sort by y then x
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    merged = []

    for box in boxes:
        x, y, w, h = box
        if not merged:
            merged.append(box)
            continue

        ex, ey, ew, eh = merged[-1]
        # If vertically close and horizontally overlapping roughly, merge
        vertical_gap = y - (ey + eh)
        horiz_overlap = min(x + w, ex + ew) - max(x, ex)

        # Consider average height to allow adaptive merging
        avg_h = (h + eh) / 2
        
        # Stricter requirements for vertical merging
        # 1. Vertical gap must be small
        # 2. Horizontal overlap must be significant (at least 40% of smaller width - increased from 30%)
        # 3. Gap should be less than 30% of average height (reduced from 40%)
        # 4. Boxes should be similar in width (to avoid merging math with text)
        min_horiz_overlap = min(w, ew) * 0.4  # Increased from 30% to 40% horizontal overlap
        max_allowed_gap = max(max_vertical_gap, avg_h * 0.3)  # Reduced from 0.4 to 0.3
        width_similarity = min(w, ew) / max(w, ew) if max(w, ew) > 0 else 0

        if (vertical_gap >= 0 and 
            vertical_gap <= max_allowed_gap and 
            horiz_overlap > min_horiz_overlap and
            width_similarity > 0.5):  # Boxes should be at least 50% similar in width
            # Additional check: if aspect ratios are very different, don't merge
            aspect_ratio_1 = w / h if h > 0 else 0
            aspect_ratio_2 = ew / eh if eh > 0 else 0
            aspect_ratio_diff = abs(aspect_ratio_1 - aspect_ratio_2) / max(aspect_ratio_1, aspect_ratio_2) if max(aspect_ratio_1, aspect_ratio_2) > 0 else 0
            
            # If aspect ratios are very different (>60% difference), don't merge (likely different content)
            if aspect_ratio_diff < 0.6:
                # merge
                new_x = min(x, ex)
                new_y = min(y, ey)
                new_w = max(x + w, ex + ew) - new_x
                new_h = max(y + h, ey + eh) - new_y
                merged[-1] = (new_x, new_y, new_w, new_h)
            else:
                merged.append(box)
        else:
            merged.append(box)

    return merged


def segment_page_into_blocks(page_image: Image.Image, 
                             min_area: int = 100,
                             merge_overlaps: bool = True,
                             enhance_preprocessing: bool = True) -> List[Block]:
    """
    Segment a full-page image into ordered content blocks.
    
    This is the main function for page segmentation. It processes the image,
    finds content regions, and returns a list of Block objects sorted in
    reading order.
    
    Enhanced version with better noise reduction and merging for handwritten content.
    
    Args:
        page_image: PIL Image of the full page
        min_area: Minimum area (pixels) to consider as valid content (default: 100)
        merge_overlaps: Whether to merge overlapping boxes (default: True)
        enhance_preprocessing: Whether to use enhanced preprocessing (default: True)
    
    Returns:
        List of Block objects sorted top-to-bottom, left-to-right
    
    Example:
        >>> from PIL import Image
        >>> page = Image.open("notes_page.png")
        >>> blocks = segment_page_into_blocks(page)
        >>> for i, block in enumerate(blocks):
        ...     print(f"Block {i}: {block.bbox}")
        ...     block.image.save(f"block_{i}.png")
    """
    # Ensure image is RGB (for consistency)
    if page_image.mode != "RGB":
        page_image = page_image.convert("RGB")
    
    original_array = np.array(page_image)
    
    # Preprocess: convert to binary with enhanced noise reduction
    if enhance_preprocessing:
        binary_image = preprocess_image(page_image)
    else:
        # Fallback to simple preprocessing
        img_array = np.array(page_image.convert('L'))
        binary_image = cv2.adaptiveThreshold(
            img_array, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
    
    # Find content blocks using contours
    bounding_boxes = find_content_blocks(binary_image, min_area=min_area)
    
    # If no contour-based boxes found, return empty
    if not bounding_boxes:
        return []
    
    # If contour-based segmentation produced a very large number of tiny boxes
    # (common with noisy handwriting), fall back to a line-projection segmentation
    # which groups content into horizontal lines/paragraphs. This helps preserve
    # whole sentences that would otherwise be split into many small boxes.
    try:
        areas = [w * h for (_, _, w, h) in bounding_boxes]
        avg_area = sum(areas) / len(areas) if areas else 0
    except Exception:
        avg_area = 0

    if len(bounding_boxes) > 50 or (avg_area > 0 and avg_area < 500):
        # Perform horizontal projection to find text line spans
        row_sum = np.sum(binary_image, axis=1)  # sum across columns
        # row_sum values are proportional to number of ink pixels in the row
        thresh = max(np.mean(row_sum) * 1.2, np.max(row_sum) * 0.02)

        line_ranges = []
        in_line = False
        start_row = 0
        for r, val in enumerate(row_sum):
            if val > thresh and not in_line:
                in_line = True
                start_row = r
            elif val <= thresh and in_line:
                in_line = False
                end_row = r
                # Expand a little vertically to capture ascenders/descenders
                pad = 6
                y0 = max(0, start_row - pad)
                y1 = min(binary_image.shape[0], end_row + pad)
                if y1 - y0 > 4:
                    line_ranges.append((y0, y1))
        # If still in a line at the end
        if in_line:
            end_row = binary_image.shape[0]
            pad = 6
            y0 = max(0, start_row - pad)
            y1 = min(binary_image.shape[0], end_row + pad)
            if y1 - y0 > 4:
                line_ranges.append((y0, y1))

        new_boxes = []
        for (y0, y1) in line_ranges:
            # Find columns with any ink in this row span
            cols = np.any(binary_image[y0:y1, :] > 0, axis=0)
            if not np.any(cols):
                continue
            x_indices = np.where(cols)[0]
            x0 = int(x_indices[0])
            x1 = int(x_indices[-1])
            w = x1 - x0 + 1
            h = y1 - y0
            # Filter out very small boxes
            if w * h >= min_area:
                new_boxes.append((x0, y0, w, h))

        # Use the line-projection boxes if they look reasonable
        if new_boxes and len(new_boxes) < len(bounding_boxes) * 2:
            bounding_boxes = new_boxes
    
    # Merge overlapping boxes if requested
    if merge_overlaps:
        # Use very conservative merging to preserve separate blocks
        # Only merge boxes that are clearly part of the same formula/line
        bounding_boxes = merge_overlapping_boxes(
            bounding_boxes,
            overlap_threshold=0.5,  # Much higher threshold to prevent over-merging separate blocks
            horizontal_gap_threshold=50,  # Further reduced to preserve blocks with clear spacing
            vertical_gap_threshold=20  # Further reduced to preserve separate lines
        )
    
    # Sort in reading order
    sorted_boxes = sort_blocks_by_reading_order(bounding_boxes)
    
    # Merge vertically adjacent boxes ONLY if they're very close (same paragraph)
    # Use very small gap to prevent merging separate blocks
    # Only merge if there's significant horizontal overlap (same column/paragraph)
    merged_boxes = merge_vertical_adjacent_boxes(sorted_boxes, max_vertical_gap=10)  # Further reduced from 12 to preserve separate blocks
    if merged_boxes:
        sorted_boxes = merged_boxes
    
    # Create Block objects with cropped images
    # Add adaptive padding to prevent cutting off content (especially for math equations)
    blocks = []
    for x, y, w, h in sorted_boxes:
        # Calculate adaptive padding based on block size
        # Larger blocks need more padding, but ensure minimum padding for small blocks
        # Padding helps capture superscripts, subscripts, and extended parts of equations
        min_padding = 25  # Minimum padding in pixels
        adaptive_padding_x = max(min_padding, int(w * 0.05))  # 5% of width, min 25px
        adaptive_padding_y = max(min_padding, int(h * 0.10))  # 10% of height, min 25px (more vertical padding for superscripts/subscripts)
        
        # Expand bounding box with padding (before ensuring bounds)
        padded_x = max(0, x - adaptive_padding_x)
        padded_y = max(0, y - adaptive_padding_y)
        padded_w = min(original_array.shape[1] - padded_x, w + 2 * adaptive_padding_x)
        padded_h = min(original_array.shape[0] - padded_y, h + 2 * adaptive_padding_y)
        
        # Ensure we don't go out of bounds
        padded_x = max(0, padded_x)
        padded_y = max(0, padded_y)
        padded_w = min(padded_w, original_array.shape[1] - padded_x)
        padded_h = min(padded_h, original_array.shape[0] - padded_y)
        
        if padded_w > 0 and padded_h > 0:
            # Crop the block from original image with padding
            cropped_array = original_array[padded_y:padded_y+padded_h, padded_x:padded_x+padded_w]
            cropped_image = Image.fromarray(cropped_array)
            
            # Store original bbox (without padding) but use padded image
            block = Block(bbox=(x, y, w, h), image=cropped_image)
            blocks.append(block)
    
    return blocks


if __name__ == "__main__":
    """Test the segmentation on a sample image."""
    import argparse
    import os
    
    parser = argparse.ArgumentParser(
        description="Test page segmentation on an image"
    )
    parser.add_argument("image", type=str, help="Path to page image")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="segmented_blocks",
        help="Directory to save cropped blocks (default: segmented_blocks)"
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=100,
        help="Minimum area for content blocks (default: 100)"
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Image file '{args.image}' not found.")
        exit(1)
    
    # Load and segment
    print(f"Loading image: {args.image}")
    page_image = Image.open(args.image)
    
    print("Segmenting page into blocks...")
    blocks = segment_page_into_blocks(page_image, min_area=args.min_area)
    
    print(f"Found {len(blocks)} content blocks")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save each block
    for i, block in enumerate(blocks):
        output_path = os.path.join(args.output_dir, f"block_{i:03d}.png")
        block.image.save(output_path)
        print(f"Block {i}: bbox={block.bbox}, saved to {output_path}")

