"""
VisionNotes – Text to LaTeX (Printed & Handwritten)

Converts printed or handwritten text images into LaTeX code.
Uses pretrained TrOCR models from Hugging Face (no training required).

TODO: Future fine-tuning could improve accuracy for specific handwriting styles,
fonts, or domain-specific text (e.g., medical notes, legal documents).
Fine-tuning would involve collecting domain-specific text images and their
transcriptions, then fine-tuning the VisionEncoderDecoderModel on this data.
"""

from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch
import argparse
import os
from typing import Optional
import warnings


def escape_latex(text: str) -> str:
    """
    Escape LaTeX special characters in the recognized text.
    
    Escapes: _, %, &, $, #, {, }, ^, ~, \
    
    Args:
        text: Raw text from OCR
    
    Returns:
        Escaped text safe for LaTeX compilation
    """
    # Mapping of LaTeX special characters to their escaped versions
    # Note: Backslash must be handled first, but since we're checking individual
    # characters in order, the order in the dict doesn't matter
    escape_map = {
        '\\': r'\textbackslash{}',
        '{': r'\{',
        '}': r'\}',
        '$': r'\$',
        '&': r'\&',
        '%': r'\%',
        '#': r'\#',
        '^': r'\textasciicircum{}',
        '_': r'\_',
        '~': r'\textasciitilde{}',
    }
    
    escaped = ""
    for char in text:
        if char in escape_map:
            escaped += escape_map[char]
        else:
            escaped += char
    
    return escaped


# Global model cache to avoid reloading on every call
_text_processor_printed: Optional[TrOCRProcessor] = None
_text_model_printed: Optional[VisionEncoderDecoderModel] = None
_text_device_printed: Optional[torch.device] = None

_text_processor_handwritten: Optional[TrOCRProcessor] = None
_text_model_handwritten: Optional[VisionEncoderDecoderModel] = None
_text_device_handwritten: Optional[torch.device] = None


def load_text_model(mode: str, model_name: str | None = None, verbose: bool = True):
    """
    Load the appropriate TrOCR model and processor for text recognition.
    Uses caching to avoid reloading models on every call.
    
    Args:
        mode: "printed" or "handwritten"
        model_name: Optional override for the default model name
        verbose: Whether to print loading messages (default: True)
    
    Returns:
        processor: TrOCRProcessor instance
        model: VisionEncoderDecoderModel instance
        device: torch.device (CPU or CUDA)
    """
    global _text_processor_printed, _text_model_printed, _text_device_printed
    global _text_processor_handwritten, _text_model_handwritten, _text_device_handwritten
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Choose default model based on mode if not provided
    if model_name is None:
        if mode.lower() == "printed":
            model_name = "microsoft/trocr-base-printed"
        elif mode.lower() == "handwritten":
            # Use base model by default - fast (~300MB) and accurate
            # For faster performance, users can override with --model-name microsoft/trocr-small-handwritten
            model_name = "microsoft/trocr-base-handwritten"
        else:
            raise ValueError(f"Invalid mode: {mode}. Must be 'printed' or 'handwritten'.")
    
    # Use cached models if available
    if mode.lower() == "printed":
        if _text_processor_printed is None or _text_model_printed is None:
            if verbose:
                print(f"Loading model: {model_name}...")
                print("(This may take a moment on first run - model will be cached for future use)")
            try:
                # Suppress warnings about slow processor
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _text_processor_printed = TrOCRProcessor.from_pretrained(model_name)
                    _text_model_printed = VisionEncoderDecoderModel.from_pretrained(model_name)
                _text_model_printed.to(device)
                _text_model_printed.eval()
                _text_device_printed = device
                if verbose:
                    print("✓ Model loaded successfully.")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("\nTroubleshooting:")
                print("1. Check your internet connection")
                print("2. Try again - the model will be cached after first download")
                print("3. For faster performance, ensure you have a stable connection")
                raise
        return _text_processor_printed, _text_model_printed, _text_device_printed
    else:  # handwritten
        if _text_processor_handwritten is None or _text_model_handwritten is None:
            if verbose:
                print(f"Loading model: {model_name}...")
                if "large" in model_name.lower():
                    print("(Warning: Large model is ~2.2GB and slow. Consider using base or small models instead)")
                else:
                    print("(This may take a moment on first run - model will be cached for future use)")
            try:
                # Suppress warnings about slow processor
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _text_processor_handwritten = TrOCRProcessor.from_pretrained(model_name)
                    _text_model_handwritten = VisionEncoderDecoderModel.from_pretrained(model_name)
                _text_model_handwritten.to(device)
                _text_model_handwritten.eval()
                _text_device_handwritten = device
                if verbose:
                    print("✓ Model loaded successfully.")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("\nTroubleshooting:")
                print("1. Check your internet connection")
                print("2. Try again - the model will be cached after first download")
                print("3. Default uses base models for good balance of speed and accuracy")
                raise
        return _text_processor_handwritten, _text_model_handwritten, _text_device_handwritten


def text_image_to_latex(image: Image.Image, mode: str = "handwritten") -> str:
    """
    Convert a PIL image of text to LaTeX code wrapped in \\text{{...}}.
    
    This function takes a PIL Image object (not a file path) and is designed
    for use in pipelines where images are already loaded in memory.
    
    Args:
        image: PIL Image object containing text (printed or handwritten)
        mode: "printed" or "handwritten" (default: "handwritten")
    
    Returns:
        LaTeX-formatted string wrapped in \\text{{...}} with escaped special characters
    
    Example:
        >>> from PIL import Image
        >>> img = Image.open("text.png").convert("RGB")
        >>> latex = text_image_to_latex(img, mode="handwritten")
        >>> print(latex)
    """
    # Ensure image is RGB
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # Load model (with caching, non-verbose for pipeline use)
    processor, model, device = load_text_model(mode, model_name=None, verbose=False)
    
    # Preprocess image with processor
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    
    # Generate text with model
    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
        recognized_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # Escape LaTeX special characters
    escaped_text = escape_latex(recognized_text)
    
    # Wrap in \text{} for LaTeX
    latex_output = f"\\text{{{escaped_text}}}"
    
    return latex_output


def predict_text_as_latex(image_path: str, processor, model, device) -> str:
    """
    Predict text from an image and wrap it in LaTeX-friendly format.
    
    Args:
        image_path: Path to input image
        processor: TrOCRProcessor instance
        model: VisionEncoderDecoderModel instance
        device: torch.device (CPU or CUDA)
    
    Returns:
        LaTeX-formatted string wrapped in \text{...} with escaped special characters
    """
    # Open and convert image to RGB
    image = Image.open(image_path).convert('RGB')
    
    # Preprocess image with processor
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    
    # Generate text with model
    print("Recognizing text...")
    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
        recognized_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # Escape LaTeX special characters
    escaped_text = escape_latex(recognized_text)
    
    # Wrap in \text{} for LaTeX
    latex_output = f"\\text{{{escaped_text}}}"
    
    return latex_output


def main():
    """Main entry point for command-line interface."""
    parser = argparse.ArgumentParser(
        description="VisionNotes: Convert printed or handwritten text images to LaTeX code"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image containing text"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="printed",
        choices=["printed", "handwritten"],
        help="Mode: 'printed' for printed text, 'handwritten' for handwritten text (default: printed)"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional: Override default Hugging Face model name. "
             "For handwritten mode, default is microsoft/trocr-base-handwritten (fast). "
             "For faster performance: microsoft/trocr-small-handwritten (~100-150MB)"
    )
    
    args = parser.parse_args()
    
    # Validate image path
    if not os.path.exists(args.image):
        print(f"Error: Image file '{args.image}' not found.")
        return
    
    # Load model
    processor, model, device = load_text_model(args.mode, args.model_name)
    
    # Predict text as LaTeX
    latex_output = predict_text_as_latex(args.image, processor, model, device)
    
    # Print formatted output
    print("\n" + "=" * 50)
    print("Predicted LaTeX:")
    print("=" * 50)
    print(latex_output)
    print("=" * 50)


if __name__ == "__main__":
    main()

