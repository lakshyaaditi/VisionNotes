"""
VisionNotes – Multi-Page Processor

Processes multiple page images (handwritten or printed) containing math formulas,
sentences, paragraphs, and converts them into a single clean LaTeX PDF.

This is Iteration 7 of the VisionNotes project.

Pipeline:
1. Load multiple page images
2. For each page:
   - Segment into blocks
   - Classify each block (math or text)
   - Generate LaTeX for each block
3. Combine all pages into a single LaTeX document
4. Compile to PDF
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

from PIL import Image

from src.segmentation import segment_page_into_blocks, Block
from src.classification import classify_block, BlockType
from src.pipeline.page2latex import compile_latex_to_pdf

# Try to import the post-processing stuff - makes segmentation way cleaner
try:
    from src.segmentation.iteration9_postprocess import (
        postprocess_blocks_for_iteration9,
        is_block_nested_in_other,
        is_block_just_variable,
        is_block_empty,
        split_block_by_equals_sign,
        split_block_math_and_text,
    )
    ITERATION9_POSTPROCESS_AVAILABLE = True
except ImportError:
    ITERATION9_POSTPROCESS_AVAILABLE = False
    postprocess_blocks_for_iteration9 = None
    is_block_nested_in_other = None
    is_block_just_variable = None
    is_block_empty = None
    split_block_by_equals_sign = None
    split_block_math_and_text = None

# Pix2Text integration - optional but nice to have
try:
    from src.integration.pix2text_integration import recognize_page_blocks, PIX2TEXT_AVAILABLE
    PIX2TEXT_INTEGRATION_AVAILABLE = PIX2TEXT_AVAILABLE
except ImportError:
    PIX2TEXT_INTEGRATION_AVAILABLE = False
    recognize_page_blocks = None

# Set this to False if you want to use the old pipeline instead of Pix2Text
USE_PIX2TEXT = True

# LaTeX document template for multi-page processing
MULTI_PAGE_LATEX_TEMPLATE = r"""\documentclass[12pt]{article}
\usepackage[utf8]{inputenc}
\usepackage{amsmath, amssymb}
\usepackage[margin=1in]{geometry}
\usepackage{parskip}

\begin{document}

\title{Multi-Page Document: Converted from Images}
\author{VisionNotes OCR Pipeline}
\date{\today}
\maketitle

{content}

\end{document}
"""


def process_single_page(page_image_path: str, 
                       min_area: int = 100,
                       verbose: bool = True) -> List[Tuple[BlockType, str]]:
    """
    Process a single page image and return classified blocks with LaTeX.
    
    Args:
        page_image_path: Path to page image
        min_area: Minimum area for content blocks
        verbose: Whether to print progress messages
    
    Returns:
        List of (block_type, latex_string) tuples in reading order
    """
    if verbose:
        print(f"\n{'='*70}")
        print(f"Processing page: {Path(page_image_path).name}")
        print(f"{'='*70}")
    
    if not os.path.exists(page_image_path):
        raise FileNotFoundError(f"Image file not found: {page_image_path}")
    
    # Load page image
    page_image = Image.open(page_image_path).convert("RGB")
    
    if verbose:
        print(f"Image size: {page_image.width} x {page_image.height} pixels")
    
    # Segment page into blocks
    if verbose:
        print("Segmenting page into blocks...")
    
    blocks = segment_page_into_blocks(page_image, min_area=min_area)
    
    if verbose:
        print(f"Found {len(blocks)} content blocks")
    
    if not blocks:
        if verbose:
            print("Warning: No content blocks found on this page.")
        return []
    
    # Classify and process each block
    if verbose:
        print("Classifying and processing blocks...")
    
    blocks_with_classifications = []
    
    for i, block in enumerate(blocks):
        if verbose:
            print(f"  Processing block {i+1}/{len(blocks)}...")
        
        block_type, latex_string = classify_block(block)
        
        if verbose:
            type_label = "MATH" if block_type == BlockType.MATH else "TEXT"
            preview = latex_string[:50] + "..." if len(latex_string) > 50 else latex_string
            print(f"    Type: {type_label}, LaTeX: {preview}")
        
        blocks_with_classifications.append((block_type, latex_string))
    
    if verbose:
        math_count = sum(1 for bt, _ in blocks_with_classifications if bt == BlockType.MATH)
        text_count = sum(1 for bt, _ in blocks_with_classifications if bt == BlockType.TEXT)
        print(f"✓ Page complete: {math_count} math, {text_count} text")
    
    return blocks_with_classifications


def process_multiple_pages(page_image_paths: List[str],
                           output_tex: str = None,
                           compile_pdf: bool = True,
                           min_area: int = 100,
                           verbose: bool = True) -> str:
    """
    Process multiple page images and generate a single LaTeX document.
    
    Args:
        page_image_paths: List of paths to page images
        output_tex: Path to output .tex file (default: multi_page_output.tex)
        compile_pdf: Whether to compile LaTeX to PDF (default: True)
        min_area: Minimum area for content blocks (default: 100)
        verbose: Whether to print progress messages (default: True)
    
    Returns:
        Path to generated .tex file
    """
    if not page_image_paths:
        raise ValueError("No page images provided")
    
    if verbose:
        print("=" * 70)
        print("VISIONNOTES - MULTI-PAGE PROCESSOR")
        print("=" * 70)
        print(f"Processing {len(page_image_paths)} page(s)...")
        print("=" * 70)
    
    # Process each page
    all_blocks = []
    
    for page_num, page_path in enumerate(page_image_paths, 1):
        if verbose:
            print(f"\n[Page {page_num}/{len(page_image_paths)}]")
        
        try:
            page_blocks = process_single_page(
                page_path,
                min_area=min_area,
                verbose=verbose
            )
            all_blocks.extend(page_blocks)
            
            # Add page break between pages (except after last page)
            if page_num < len(page_image_paths):
                # Add a visual separator in LaTeX
                all_blocks.append((BlockType.TEXT, r"\newpage"))
        
        except Exception as e:
            print(f"Error processing page {page_num} ({page_path}): {e}")
            if verbose:
                import traceback
                traceback.print_exc()
            continue
    
    if not all_blocks:
        print("Warning: No content blocks found in any page.")
        content = "\\text{No content detected in any page.}"
    else:
        # Generate LaTeX content from all blocks
        content_parts = []
        
        for block_type, latex_string in all_blocks:
            if block_type == BlockType.MATH:
                # Display math: use \[ ... \]
                content_parts.append("\\[\n  " + latex_string + "\n\\]\n")
            else:
                # Text: handle page breaks and regular text
                if latex_string == r"\newpage":
                    content_parts.append("\\newpage\n")
                else:
                    # Remove \text{} wrapper if present
                    text_content = latex_string
                    if text_content.startswith("\\text{") and text_content.endswith("}"):
                        text_content = text_content[6:-1]
                    content_parts.append("\\par\n" + text_content + "\\par\n")
        
        content = "\n".join(content_parts)
    
    # Generate complete LaTeX document
    latex_doc = MULTI_PAGE_LATEX_TEMPLATE.format(content=content)
    
    # Determine output path
    if output_tex is None:
        output_tex = "multi_page_output.tex"
    
    # Write LaTeX file
    if verbose:
        print(f"\n{'='*70}")
        print(f"Writing LaTeX document to: {output_tex}")
        print(f"{'='*70}")
    
    with open(output_tex, "w", encoding="utf-8") as f:
        f.write(latex_doc)
    
    print(f"✓ LaTeX document saved: {output_tex}")
    
    # Compile to PDF if requested
    if compile_pdf:
        if verbose:
            print("\nCompiling LaTeX to PDF...")
        
        output_dir = str(Path(output_tex).parent)
        success = compile_latex_to_pdf(output_tex, output_dir)
        
        if success:
            pdf_path = Path(output_dir) / f"{Path(output_tex).stem}.pdf"
            print(f"✓ PDF generated: {pdf_path}")
        else:
            print("Warning: PDF compilation failed, but LaTeX file was saved.")
    
    return output_tex


def main():
    """Main command-line interface."""
    parser = argparse.ArgumentParser(
        description="VisionNotes: Convert multiple page images to a single LaTeX PDF",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process multiple pages and generate PDF
  python multi_page_processor.py --pages page1.png page2.png page3.png

  # Process all images in a directory
  python multi_page_processor.py --directory ./images

  # Generate LaTeX only (no PDF compilation)
  python multi_page_processor.py --pages page1.png page2.png --no-pdf

  # Specify output file
  python multi_page_processor.py --pages page1.png page2.png --output my_document.tex
        """
    )
    
    parser.add_argument(
        "--pages",
        type=str,
        nargs="+",
        help="Paths to page images to process"
    )
    parser.add_argument(
        "--directory",
        type=str,
        help="Directory containing page images (processes all images)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output .tex file (default: multi_page_output.tex)"
    )
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Don't compile LaTeX to PDF (only generate .tex file)"
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=100,
        help="Minimum area (pixels) for content blocks (default: 100)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress messages"
    )
    
    args = parser.parse_args()
    
    # Collect page images
    page_images = []
    
    if args.pages:
        page_images.extend(args.pages)
    
    if args.directory:
        if not os.path.isdir(args.directory):
            print(f"Error: Directory '{args.directory}' not found.")
            sys.exit(1)
        
        # Find all image files in directory
        image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
        for file_path in Path(args.directory).iterdir():
            if file_path.suffix.lower() in image_extensions:
                page_images.append(str(file_path))
        
        # Sort by filename
        page_images.sort()
    
    if not page_images:
        print("Error: No page images provided.")
        print("Use --pages to specify images or --directory to process a directory.")
        sys.exit(1)
    
    # Validate all image paths exist
    for img_path in page_images:
        if not os.path.exists(img_path):
            print(f"Warning: Image file not found: {img_path}")
    
    page_images = [img for img in page_images if os.path.exists(img)]
    
    if not page_images:
        print("Error: No valid image files found.")
        sys.exit(1)
    
    try:
        # Process pages
        output_tex = process_multiple_pages(
            page_image_paths=page_images,
            output_tex=args.output,
            compile_pdf=not args.no_pdf,
            min_area=args.min_area,
            verbose=not args.quiet
        )
        
        print(f"\n{'='*70}")
        print(f"✓ Processing complete! Output: {output_tex}")
        print(f"{'='*70}")
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        if not args.quiet:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

