"""
VisionNotes – Page Segmentation

Segments a full-page image into ordered blocks (lines/regions) containing content.
Uses OpenCV for contour detection and basic image processing.

Assumptions:
- Page contains text/math that is relatively horizontal (not heavily rotated)
- Content blocks are separated by whitespace
- Noise and very small components are filtered out
- Blocks are sorted top-to-bottom, left-to-right

Limitations:
- Does not handle heavy rotation (assumes mostly horizontal text)
- May struggle with overlapping or tightly packed content
- Simple heuristic-based approach, not deep learning-based segmentation
"""

from typing import List, Tuple
from PIL import Image
import numpy as np
import cv2


class Block:
    """
    Represents a segmented block from a page image.
    
    Attributes:
        bbox: Tuple of (x, y, w, h) - bounding box coordinates
        image: PIL Image object - cropped block image
    """
    
    def __init__(self, bbox: Tuple[int, int, int, int], image: Image.Image):
        """
        Initialize a Block.
        
        Args:
            bbox: (x, y, w, h) bounding box coordinates
            image: Cropped PIL Image of this block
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
    Preprocess image for segmentation: convert to grayscale and apply threshold.
    
    Args:
        image: PIL Image in RGB or grayscale
    
    Returns:
        Binary numpy array (thresholded image)
    """
    # Convert PIL to numpy array
    img_array = np.array(image.convert('L'))  # Convert to grayscale
    
    # Apply adaptive thresholding for better results with varying lighting
    # This works well for both printed and handwritten text
    binary = cv2.adaptiveThreshold(
        img_array,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,  # Block size for adaptive threshold
        2    # Constant subtracted from mean
    )
    
    return binary


def find_content_blocks(binary_image: np.ndarray, min_area: int = 100) -> List[Tuple[int, int, int, int]]:
    """
    Find bounding boxes of content blocks using contour detection.
    
    Args:
        binary_image: Binary (thresholded) image
        min_area: Minimum area in pixels to consider as valid content (default: 100)
    
    Returns:
        List of bounding boxes as (x, y, w, h) tuples
    """
    # Find contours
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bounding_boxes = []
    
    for contour in contours:
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        
        # Filter out very small components (noise)
        area = w * h
        if area < min_area:
            continue
        
        # Filter out very thin or very short components (likely noise)
        aspect_ratio = w / h if h > 0 else 0
        if aspect_ratio < 0.1 or aspect_ratio > 50:
            continue
        
        bounding_boxes.append((x, y, w, h))
    
    return bounding_boxes


def merge_overlapping_boxes(boxes: List[Tuple[int, int, int, int]], 
                           overlap_threshold: float = 0.5) -> List[Tuple[int, int, int, int]]:
    """
    Merge overlapping or nearby bounding boxes that likely belong to the same line.
    
    Args:
        boxes: List of (x, y, w, h) bounding boxes
        overlap_threshold: Minimum overlap ratio to merge boxes (default: 0.5)
    
    Returns:
        List of merged bounding boxes
    """
    if not boxes:
        return []
    
    # Sort boxes by y-coordinate (top to bottom)
    sorted_boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    
    merged = []
    
    for current_box in sorted_boxes:
        x, y, w, h = current_box
        current_bottom = y + h
        
        # Try to merge with existing boxes
        merged_with_existing = False
        
        for i, existing_box in enumerate(merged):
            ex, ey, ew, eh = existing_box
            existing_bottom = ey + eh
            
            # Check if boxes are on the same line (similar y-coordinates)
            vertical_overlap = min(current_bottom, existing_bottom) - max(y, ey)
            min_height = min(h, eh)
            
            if vertical_overlap > 0 and (vertical_overlap / min_height) > overlap_threshold:
                # Merge boxes
                new_x = min(x, ex)
                new_y = min(y, ey)
                new_w = max(x + w, ex + ew) - new_x
                new_h = max(y + h, ey + eh) - new_y
                
                merged[i] = (new_x, new_y, new_w, new_h)
                merged_with_existing = True
                break
        
        if not merged_with_existing:
            merged.append(current_box)
    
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


def segment_page_into_blocks(page_image: Image.Image, 
                             min_area: int = 100,
                             merge_overlaps: bool = True) -> List[Block]:
    """
    Segment a full-page image into ordered content blocks.
    
    This is the main function for page segmentation. It processes the image,
    finds content regions, and returns a list of Block objects sorted in
    reading order.
    
    Args:
        page_image: PIL Image of the full page
        min_area: Minimum area (pixels) to consider as valid content (default: 100)
        merge_overlaps: Whether to merge overlapping boxes (default: True)
    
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
    
    # Preprocess: convert to binary
    binary_image = preprocess_image(page_image)
    
    # Find content blocks using contours
    bounding_boxes = find_content_blocks(binary_image, min_area=min_area)
    
    if not bounding_boxes:
        return []
    
    # Merge overlapping boxes if requested
    if merge_overlaps:
        bounding_boxes = merge_overlapping_boxes(bounding_boxes)
    
    # Sort in reading order
    sorted_boxes = sort_blocks_by_reading_order(bounding_boxes)
    
    # Create Block objects with cropped images
    blocks = []
    for x, y, w, h in sorted_boxes:
        # Ensure coordinates are within image bounds
        x = max(0, x)
        y = max(0, y)
        w = min(w, original_array.shape[1] - x)
        h = min(h, original_array.shape[0] - y)
        
        if w > 0 and h > 0:
            # Crop the block from original image
            cropped_array = original_array[y:y+h, x:x+w]
            cropped_image = Image.fromarray(cropped_array)
            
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

