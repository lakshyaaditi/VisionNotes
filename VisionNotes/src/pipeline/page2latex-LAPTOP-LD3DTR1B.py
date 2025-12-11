"""
LaTeX document generation and PDF compilation.

Takes classified blocks and turns them into a LaTeX document, then optionally
compiles it to PDF. Handles the LaTeX formatting (equations for math, paragraphs
for text) and tries to compile using tectonic or pdflatex.
"""

import argparse
import os
import subprocess
import sys
import shutil
from pathlib import Path
from typing import List, Tuple

from PIL import Image

from src.segmentation.page_segmenter import segment_page_into_blocks, Block
from src.classification.block_classifier import classify_block, BlockType


# LaTeX document template
# Using doubled braces {{ }} to escape them from Python's .format()
# Only {content} is a real placeholder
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
    Build a LaTeX document from the classified blocks.
    
    Args:
        blocks_with_classifications: List of (block_type, latex_string) tuples in reading order
    
    Returns:
        Complete LaTeX document as a string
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
    Compile a LaTeX file to PDF.
    
    Tries tectonic first (it's faster and easier), falls back to pdflatex if needed.
    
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
    # Check multiple possible locations for tectonic
    current_dir = Path.cwd()
    tex_dir = Path(tex_file).parent
    
    # Try to get script directory (may not be available in notebooks)
    try:
        script_dir = Path(__file__).parent
    except NameError:
        script_dir = current_dir
    
    tectonic_candidates = [
        "tectonic",  # In PATH
        "tectonic.exe",  # In PATH (Windows)
        str(current_dir / "tectonic.exe"),  # In current working directory
        str(current_dir / "VisionNotes - Copy - Copy - Copy" / "tectonic.exe"),  # Nested folder from cwd
        str(script_dir / "tectonic.exe"),  # In same directory as script
        str(script_dir / "VisionNotes - Copy - Copy - Copy" / "tectonic.exe"),  # Nested folder from script
        str(tex_dir / "tectonic.exe"),  # In same directory as tex file
        str(tex_dir / "VisionNotes - Copy - Copy - Copy" / "tectonic.exe"),  # Nested folder from tex file
    ]
    
    # Remove duplicates while preserving order
    seen = set()
    unique_candidates = []
    for candidate in tectonic_candidates:
        if candidate not in seen:
            seen.add(candidate)
            unique_candidates.append(candidate)
    tectonic_candidates = unique_candidates
    
    tectonic_path = None
    print("Searching for tectonic.exe in the following locations:")
    for candidate in tectonic_candidates:
        candidate_path = Path(candidate)
        exists = candidate_path.exists() if candidate_path.is_absolute() else False
        status = "✓ exists" if exists else "✗ not found"
        print(f"  {candidate} {status}")
        
        try:
            check_result = subprocess.run(
                [candidate, "--version"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if check_result.returncode == 0:
                tectonic_path = candidate
                print(f"\n✓ Found tectonic: {candidate} (version: {check_result.stdout.strip()})")
                break
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
        except Exception as e:
            # Skip other errors and continue searching
            continue
    
    if tectonic_path:
        try:
            print(f"Compiling {tex_file_str} to PDF using tectonic...")
            
            result = subprocess.run(
                [tectonic_path, "--outdir", output_dir, tex_file_str],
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
                    print(f"Expected PDF at: {pdf_path}")
                    print(f"tectonic stdout:\n{result.stdout}")
                    print(f"tectonic stderr:\n{result.stderr}")
            else:
                print("tectonic failed, trying pdflatex...")
                print(f"tectonic return code: {result.returncode}")
                print(f"tectonic stdout:\n{result.stdout}")
                print(f"tectonic stderr:\n{result.stderr}")
        except subprocess.TimeoutExpired:
            print("tectonic timed out, trying pdflatex...")
        except Exception as e:
            print(f"tectonic error: {e}, trying pdflatex...")
            import traceback
            traceback.print_exc()
    else:
        print("tectonic not found, trying pdflatex...")
        print("To use tectonic:")
        print("  - Windows: Place tectonic.exe in the project directory or add to PATH")
        print("  - Linux/Mac: Install via cargo or download from https://tectonic-typesetting.github.io/")
    
    # Fall back to pdflatex
    # First, try to find pdflatex in PATH using shutil.which
    pdflatex_path = None
    
    # Check PATH first (most common case)
    pdflatex_in_path = shutil.which("pdflatex")
    if pdflatex_in_path:
        try:
            check_result = subprocess.run(
                [pdflatex_in_path, "--version"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if check_result.returncode == 0:
                pdflatex_path = pdflatex_in_path
                print(f"✓ Found pdflatex in PATH: {pdflatex_in_path}")
        except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
            pass
    
    # If not in PATH, check common installation locations (Windows)
    if not pdflatex_path and sys.platform == "win32":
        # Check multiple possible MiKTeX and TeX Live installation paths
        common_paths = []
        
        # MiKTeX paths (check multiple versions and architectures)
        for arch in ["x64", "win32"]:
            for year in range(2020, 2026):
                common_paths.extend([
                    rf"C:\Program Files\MiKTeX {year}\miktex\bin\{arch}\pdflatex.exe",
                    rf"C:\Program Files (x86)\MiKTeX {year}\miktex\bin\{arch}\pdflatex.exe",
                ])
        common_paths.extend([
            r"C:\Program Files\MiKTeX\miktex\bin\x64\pdflatex.exe",
            r"C:\Program Files\MiKTeX\miktex\bin\win32\pdflatex.exe",
            r"C:\Program Files (x86)\MiKTeX\miktex\bin\x64\pdflatex.exe",
            r"C:\Program Files (x86)\MiKTeX\miktex\bin\win32\pdflatex.exe",
        ])
        
        # TeX Live paths (check multiple years)
        for year in range(2020, 2026):
            common_paths.extend([
                rf"C:\texlive\{year}\bin\win32\pdflatex.exe",
                rf"C:\texlive\{year}\bin\x64\pdflatex.exe",
            ])
        
        # Also check user's AppData (common for portable installations)
        user_profile = os.environ.get("USERPROFILE", "")
        if user_profile:
            common_paths.extend([
                rf"{user_profile}\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe",
                rf"{user_profile}\AppData\Local\Programs\MiKTeX\miktex\bin\win32\pdflatex.exe",
            ])
        
        print("Searching for pdflatex in common Windows installation paths...")
        for candidate in common_paths:
            if os.path.exists(candidate):
                try:
                    check_result = subprocess.run(
                        [candidate, "--version"],
                        capture_output=True,
                        text=True,
                        timeout=5
                    )
                    if check_result.returncode == 0:
                        pdflatex_path = candidate
                        print(f"✓ Found pdflatex: {candidate}")
                        break
                except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
                    continue
    
    if not pdflatex_path:
        print("Error: Neither tectonic nor pdflatex found.")
        print("Please install one of them:")
        print("  - tectonic: https://tectonic-typesetting.github.io/")
        print("  - pdflatex: Install TeX Live (https://www.tug.org/texlive/) or MiKTeX (https://miktex.org/)")
        return False
    
    try:
        # Use absolute path for tex file
        tex_file_for_pdflatex = str(tex_path.resolve())
        
        # Run pdflatex (may need multiple passes)
        # Use output_dir as working directory so auxiliary files are created there
        print(f"Compiling {tex_file_str} to PDF using pdflatex...")
        
        # Change to output directory for pdflatex (it will look for the .tex file relative to cwd)
        original_cwd = os.getcwd()
        try:
            os.chdir(output_dir)
            # Use relative path from output_dir to tex file, or absolute path
            tex_file_relative = os.path.relpath(tex_file_for_pdflatex, output_dir)
            
            result1 = subprocess.run(
                [pdflatex_path, "-interaction=nonstopmode", tex_file_relative],
                capture_output=True,
                text=True,
                timeout=60
            )
            
            # Second pass for references/citations
            result2 = subprocess.run(
                [pdflatex_path, "-interaction=nonstopmode", tex_file_relative],
                capture_output=True,
                text=True,
                timeout=60
            )
        finally:
            os.chdir(original_cwd)
        
        if result2.returncode == 0:
            pdf_path = Path(output_dir) / f"{tex_basename}.pdf"
            if pdf_path.exists():
                print(f"✓ Successfully compiled PDF: {pdf_path}")
                return True
            else:
                print("Warning: pdflatex completed but PDF not found.")
                print(f"Expected PDF at: {pdf_path}")
                print(f"pdflatex stdout:\n{result2.stdout[-500:]}")  # Last 500 chars
                if result2.stderr:
                    print(f"pdflatex stderr:\n{result2.stderr[-500:]}")
                return False
        else:
            print("Error: pdflatex failed.")
            print(f"pdflatex return code: {result2.returncode}")
            print(f"pdflatex output (last 500 chars):\n{result2.stdout[-500:]}")
            if result2.stderr:
                print(f"pdflatex errors (last 500 chars):\n{result2.stderr[-500:]}")
            return False
    
    except subprocess.TimeoutExpired:
        print("Error: pdflatex timed out.")
        if 'original_cwd' in locals():
            try:
                os.chdir(original_cwd)
            except:
                pass
        return False
    except Exception as e:
        print(f"Error: pdflatex failed: {e}")
        if 'original_cwd' in locals():
            try:
                os.chdir(original_cwd)
            except:
                pass
        import traceback
        traceback.print_exc()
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

