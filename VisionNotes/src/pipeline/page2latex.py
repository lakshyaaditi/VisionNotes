"""
VisionNotes – Full Page to LaTeX Pipeline

Takes a full-page image of messy notes (handwritten text, handwritten math,
printed text, printed math) and produces a clean LaTeX document.

Pipeline:
1. Load page image
2. Segment page into ordered blocks
3. Classify each block as math or text
4. Generate LaTeX document with proper formatting
5. Optionally compile to PDF
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

from PIL import Image

from src.segmentation import segment_page_into_blocks, Block
from src.classification import classify_block, BlockType


# LaTeX document template
# Note: All literal curly braces must be doubled ({{ and }}) to escape them from Python's .format()
# Only {content} remains single as it's the actual placeholder
LATEX_TEMPLATE = r"""\documentclass[12pt]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage{{amsmath, amssymb}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{parskip}}

\begin{{document}}

{content}

\end{{document}}
"""


def generate_latex_document(blocks_with_classifications: List[Tuple[BlockType, str]]) -> str:
    """
    Generate a complete LaTeX document from classified blocks.
    
    Args:
        blocks_with_classifications: List of (block_type, latex_string) tuples
        in reading order
    
    Returns:
        Complete LaTeX document string
    """
    content_parts = []
    
    for block_type, latex_string in blocks_with_classifications:
        if block_type == BlockType.MATH:
            # Display math: use \[ ... \]
            content_parts.append("\\[\n  " + latex_string + "\n\\]\n")
        else:
            # Text: use paragraphs with \par
            content_parts.append("\\par\n" + latex_string + "\\par\n")
    
    # Join all content
    content = "\n".join(content_parts)
    
    # Insert into template
    latex_doc = LATEX_TEMPLATE.format(content=content)
    
    return latex_doc


def compile_latex_to_pdf(tex_file: str, output_dir: str = None) -> bool:
    """
    Compile a LaTeX file to PDF using pdflatex or tectonic.
    
    Tries tectonic first (modern, fast), falls back to pdflatex.
    
    Args:
        tex_file: Path to .tex file
        output_dir: Directory to put output files (default: same as tex_file)
    
    Returns:
        True if compilation succeeded, False otherwise
    """
    tex_path = Path(tex_file)
    
    if not tex_path.exists():
        print(f"Error: LaTeX file '{tex_file}' not found.")
        return False
    
    # Determine output directory
    if output_dir is None:
        output_dir = str(tex_path.parent)
    else:
        output_dir = str(Path(output_dir))
        os.makedirs(output_dir, exist_ok=True)
    
    tex_file_str = str(tex_path)
    tex_basename = tex_path.stem
    
    # Try tectonic first (modern, fast, handles dependencies automatically)
    try:
        result = subprocess.run(
            ["tectonic", "--outdir", output_dir, tex_file_str],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode == 0:
            pdf_path = Path(output_dir) / f"{tex_basename}.pdf"
            if pdf_path.exists():
                print(f"✓ Successfully compiled PDF: {pdf_path}")
                return True
            else:
                print("Warning: tectonic completed but PDF not found.")
        else:
            print("tectonic failed, trying pdflatex...")
            print(f"tectonic error: {result.stderr}")
    except FileNotFoundError:
        print("tectonic not found, trying pdflatex...")
    except subprocess.TimeoutExpired:
        print("tectonic timed out, trying pdflatex...")
    except Exception as e:
        print(f"tectonic error: {e}, trying pdflatex...")
    
    # Fall back to pdflatex
    try:
        # Change to output directory for pdflatex
        original_cwd = os.getcwd()
        os.chdir(output_dir)
        
        # Run pdflatex (may need multiple passes)
        result1 = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", tex_file_str],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        # Second pass for references/citations
        result2 = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", tex_file_str],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        os.chdir(original_cwd)
        
        if result2.returncode == 0:
            pdf_path = Path(output_dir) / f"{tex_basename}.pdf"
            if pdf_path.exists():
                print(f"✓ Successfully compiled PDF: {pdf_path}")
                return True
            else:
                print("Warning: pdflatex completed but PDF not found.")
                return False
        else:
            print("Error: pdflatex failed.")
            print(f"pdflatex output:\n{result2.stdout}")
            print(f"pdflatex errors:\n{result2.stderr}")
            return False
    
    except FileNotFoundError:
        print("Error: Neither tectonic nor pdflatex found.")
        print("Please install one of them:")
        print("  - tectonic: https://tectonic-typesetting.github.io/")
        print("  - pdflatex: Install TeX Live or MiKTeX")
        return False
    except subprocess.TimeoutExpired:
        print("Error: pdflatex timed out.")
        return False
    except Exception as e:
        print(f"Error: pdflatex failed: {e}")
        return False


def process_page_image(page_image_path: str, 
                      output_tex: str = None,
                      compile_pdf: bool = False,
                      min_area: int = 100,
                      verbose: bool = True) -> str:
    """
    Process a full-page image and generate LaTeX document.
    
    Args:
        page_image_path: Path to page image
        output_tex: Path to output .tex file (default: same name as image)
        compile_pdf: Whether to compile LaTeX to PDF (default: False)
        min_area: Minimum area for content blocks (default: 100)
        verbose: Whether to print progress messages (default: True)
    
    Returns:
        Path to generated .tex file
    """
    # Load page image
    if verbose:
        print(f"Loading page image: {page_image_path}")
    
    if not os.path.exists(page_image_path):
        raise FileNotFoundError(f"Image file not found: {page_image_path}")
    
    page_image = Image.open(page_image_path).convert("RGB")
    
    # Segment page into blocks
    if verbose:
        print("Segmenting page into blocks...")
    
    blocks = segment_page_into_blocks(page_image, min_area=min_area)
    
    if verbose:
        print(f"Found {len(blocks)} content blocks")
    
    if not blocks:
        print("Warning: No content blocks found. Check image quality or min_area parameter.")
        # Create empty document
        latex_doc = LATEX_TEMPLATE.format(content="\\text{No content detected.}")
    else:
        # Classify and process each block
        if verbose:
            print("Classifying and processing blocks...")
        
        blocks_with_classifications = []
        
        for i, block in enumerate(blocks):
            if verbose:
                print(f"  Processing block {i+1}/{len(blocks)}...")
            
            block_type, latex_string = classify_block(block)
            
            if verbose:
                print(f"    Type: {block_type.value}, LaTeX preview: {latex_string[:50]}...")
            
            blocks_with_classifications.append((block_type, latex_string))
        
        # Generate LaTeX document
        if verbose:
            print("Generating LaTeX document...")
        
        latex_doc = generate_latex_document(blocks_with_classifications)
    
    # Determine output path
    if output_tex is None:
        image_path = Path(page_image_path)
        output_tex = str(image_path.with_suffix(".tex"))
    
    # Write LaTeX file
    if verbose:
        print(f"Writing LaTeX to: {output_tex}")
    
    with open(output_tex, "w", encoding="utf-8") as f:
        f.write(latex_doc)
    
    print(f"✓ LaTeX document saved: {output_tex}")
    
    # Compile to PDF if requested
    if compile_pdf:
        if verbose:
            print("Compiling LaTeX to PDF...")
        
        output_dir = str(Path(output_tex).parent)
        success = compile_latex_to_pdf(output_tex, output_dir)
        
        if not success:
            print("Warning: PDF compilation failed, but LaTeX file was saved.")
    
    return output_tex


def main():
    """Main command-line interface."""
    parser = argparse.ArgumentParser(
        description="VisionNotes: Convert full-page images of notes to LaTeX documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate LaTeX only
  python page2latex.py --image notes_page.png

  # Generate LaTeX and compile to PDF
  python page2latex.py --image notes_page.png --pdf

  # Specify output file
  python page2latex.py --image notes_page.png --output output.tex --pdf

  # Adjust segmentation sensitivity
  python page2latex.py --image notes_page.png --min-area 200
        """
    )
    
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input page image"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output .tex file (default: same name as image with .tex extension)"
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Compile LaTeX to PDF after generation"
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
    
    # Validate image path
    if not os.path.exists(args.image):
        print(f"Error: Image file '{args.image}' not found.")
        sys.exit(1)
    
    try:
        # Process page
        output_tex = process_page_image(
            page_image_path=args.image,
            output_tex=args.output,
            compile_pdf=args.pdf,
            min_area=args.min_area,
            verbose=not args.quiet
        )
        
        print(f"\n✓ Processing complete! Output: {output_tex}")
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        if not args.quiet:
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

