"""
VisionNotes – Math Formula to LaTeX

Converts printed or handwritten math formula images into LaTeX code.
Uses pretrained breezedeus/pix2text-mfr from Hugging Face (no training required).

TODO: Future fine-tuning could improve accuracy for specific notation styles,
domain-specific symbols, or mixed handwritten/printed formulas. Fine-tuning would
involve creating a dataset of (image, LaTeX) pairs and training the model's
decoder with domain-specific data.
"""

from PIL import Image
from transformers import TrOCRProcessor
from optimum.onnxruntime import ORTModelForVision2Seq
from typing import Optional
import argparse
import os
import warnings


# Global model cache to avoid reloading on every call
_math_processor: Optional[TrOCRProcessor] = None
_math_model: Optional[ORTModelForVision2Seq] = None


def _load_math_model(model_name: str = "breezedeus/pix2text-mfr") -> tuple[TrOCRProcessor, ORTModelForVision2Seq]:
    """
    Load the math OCR model (pix2text-mfr) with caching.
    
    Args:
        model_name: Hugging Face model name (default: breezedeus/pix2text-mfr)
    
    Returns:
        processor: TrOCRProcessor instance
        model: ORTModelForVision2Seq instance (ONNX runtime optimized)
    """
    global _math_processor, _math_model
    
    if _math_processor is None or _math_model is None:
        print(f"Loading math OCR model: {model_name}...")
        print("(This may take a moment on first run - model will be cached for future use)")
        try:
            # Suppress warnings about slow processor
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _math_processor = TrOCRProcessor.from_pretrained(model_name)
                _math_model = ORTModelForVision2Seq.from_pretrained(model_name, use_cache=False)
            print("✓ Math model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("\nTroubleshooting:")
            print("1. Check your internet connection")
            print("2. Try again - the model will be cached after first download")
            raise
    
    return _math_processor, _math_model


def math_image_to_latex(image: Image.Image, model_name: str = "breezedeus/pix2text-mfr") -> str:
    """
    Convert a PIL image of a single math formula to LaTeX code.
    
    This function takes a PIL Image object (not a file path) and is designed
    for use in pipelines where images are already loaded in memory.
    
    Args:
        image: PIL Image object containing a math formula (printed or handwritten)
        model_name: Hugging Face model name (default: breezedeus/pix2text-mfr)
    
    Returns:
        LaTeX string representing the formula
    
    Example:
        >>> from PIL import Image
        >>> img = Image.open("formula.png").convert("RGB")
        >>> latex = math_image_to_latex(img)
        >>> print(latex)
    """
    # Ensure image is RGB
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # Load model (with caching)
    processor, model = _load_math_model(model_name)
    
    # Preprocess with TrOCR processor
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    
    # Run the ONNX model to generate LaTeX
    generated_ids = model.generate(pixel_values)
    
    # Decode to LaTeX string
    latex = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    return latex


def main():
    """Command-line interface for math formula recognition."""
    parser = argparse.ArgumentParser(
        description="VisionNotes: Convert math formula images (printed/handwritten) to LaTeX",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python math_im2latex.py formula.png
  python math_im2latex.py --image equation.png --model breezedeus/pix2text-mfr
        """
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image containing a single math formula"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="breezedeus/pix2text-mfr",
        help="Hugging Face model name (default: breezedeus/pix2text-mfr)"
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Image file '{args.image}' not found.")
        return
    
    # Load image and convert
    image = Image.open(args.image).convert("RGB")
    latex = math_image_to_latex(image, args.model)
    
    print("\n" + "=" * 50)
    print("Predicted LaTeX:")
    print("=" * 50)
    print(latex)
    print("=" * 50)


if __name__ == "__main__":
    main()

