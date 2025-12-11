"""
Text OCR - converts text images to LaTeX.

Uses TrOCR models from Hugging Face. There are two models - one for handwritten
text and one for printed text. Both are pretrained, so no training needed.
Works well for most cases, though fine-tuning could help with specific handwriting
styles or domains.
"""

from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch
import argparse
import os
from typing import Optional, List, Tuple
import warnings
import numpy as np
import cv2


def escape_latex(text: str) -> str:
    """
    Escape special LaTeX characters so they don't break compilation.
    
    Handles: _, %, &, $, #, {, }, ^, ~, \
    
    Args:
        text: Raw text from OCR
    
    Returns:
        Text with LaTeX special characters properly escaped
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


def preprocess_text_image(image: Image.Image, mode: str = "handwritten") -> Image.Image:
    """
    Preprocess text image for better OCR accuracy.
    
    Uses different strategies for handwritten vs printed text.
    For handwritten: preserves more detail, enhances contrast gently
    For printed: more aggressive binarization
    
    Args:
        image: PIL Image object
        mode: "handwritten" or "printed" to adjust preprocessing
    
    Returns:
        Preprocessed PIL Image
    """
    # Ensure minimum size for better OCR (TrOCR works better with larger images)
    min_size = 384  # TrOCR default size
    if min(image.width, image.height) < min_size:
        scale_factor = min_size / min(image.width, image.height)
        new_width = int(image.width * scale_factor)
        new_height = int(image.height * scale_factor)
        image = image.resize((new_width, new_height), Image.LANCZOS)
    
    # Convert to numpy array (grayscale)
    img_array = np.array(image.convert('L'))
    
    if mode == "handwritten":
        # For handwritten: gentle preprocessing that preserves details
        
        # Step 1: Gentle noise reduction (preserves edges better)
        denoised = cv2.bilateralFilter(img_array, 5, 50, 50)
        
        # Step 2: Enhance contrast using CLAHE (gentle)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Step 3: Normalize to improve contrast without losing information
        normalized = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        
        # Step 4: Convert back to RGB (TrOCR expects RGB)
        return Image.fromarray(normalized).convert("RGB")
    else:
        # For printed: more aggressive binarization
        # Step 1: Remove noise
        denoised = cv2.bilateralFilter(img_array, 9, 75, 75)
        
        # Step 2: Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Step 3: Adaptive thresholding for printed text
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        return Image.fromarray(binary).convert("RGB")


def calculate_text_confidence(text: str) -> float:
    """
    Calculate confidence score for recognized text.
    Higher score = more likely to be correct text.
    """
    text = text.strip()
    if not text or text in ['000', '00', '0', '']:
        return 0.0
    
    # Base score: length (longer is generally better)
    score = len(text)
    
    # Penalize if it's all digits (likely noise)
    if len(text) < 10 and all(c.isdigit() or c.isspace() for c in text):
        score *= 0.1
    
    # Bonus for having letters (actual text)
    if any(c.isalpha() for c in text):
        score *= 1.5
    
    # Penalize very short results (likely incomplete)
    if len(text) < 3:
        score *= 0.3
    
    # Bonus for having spaces (complete sentences)
    if ' ' in text:
        score *= 1.2
    
    # Penalize single words that are too short
    if len(text.split()) == 1 and len(text) < 5:
        score *= 0.5
    
    return score


def text_image_to_latex_ensemble(image: Image.Image, 
                                 mode: str = "handwritten",
                                 processor=None,
                                 model=None,
                                 device=None) -> List[Tuple[str, float]]:
    """
    Try multiple preprocessing strategies and return all results with confidence scores.
    
    Tries original image FIRST (TrOCR models are trained on natural images, preprocessing may hurt).
    
    Args:
        image: PIL Image object
        mode: "handwritten" or "printed"
        processor: Optional pre-loaded processor
        model: Optional pre-loaded model
        device: Optional device
    
    Returns:
        List of (recognized_text, confidence_score) tuples, sorted by confidence
    """
    if processor is None or model is None or device is None:
        processor, model, device = load_text_model(mode, model_name=None, verbose=False)
    
    results = []
    
    # Strategy 1: Original image (NO preprocessing) - TrOCR models are trained on natural images
    # This is often the BEST approach
    try:
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model.generate(
                pixel_values,
                max_length=512,
                num_beams=5,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            if text.strip():
                confidence = calculate_text_confidence(text)
                results.append((text, confidence))
    except Exception as e:
        pass
    
    # Strategy 2: Upscaled original (for small text) - NO preprocessing
    try:
        if min(image.width, image.height) < 384:
            scale = max(2.0, 384 / min(image.width, image.height))
            upscaled = image.resize(
                (int(image.width * scale), int(image.height * scale)),
                Image.LANCZOS
            )
            pixel_values = processor(images=upscaled, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                generated_ids = model.generate(
                    pixel_values,
                    max_length=512,
                    num_beams=5,
                    early_stopping=True,
                    no_repeat_ngram_size=2
                )
                text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                if text.strip():
                    confidence = calculate_text_confidence(text)
                    results.append((text, confidence))
    except:
        pass
    
    # Strategy 3: Preprocessed image (only if original didn't work well)
    try:
        processed = preprocess_text_image(image, mode=mode)
        pixel_values = processor(images=processed, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model.generate(
                pixel_values,
                max_length=512,
                num_beams=5,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            if text.strip():
                confidence = calculate_text_confidence(text)
                results.append((text, confidence))
    except:
        pass
    
    # Strategy 4: Light preprocessing (just contrast enhancement, no filtering)
    try:
        img_array = np.array(image.convert('L'))
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(img_array)
        normalized = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        light_processed = Image.fromarray(normalized).convert("RGB")
        
        pixel_values = processor(images=light_processed, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model.generate(
                pixel_values,
                max_length=512,
                num_beams=5,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            if text.strip():
                confidence = calculate_text_confidence(text)
                results.append((text, confidence))
    except:
        pass
    
    # Remove duplicates and sort by confidence
    seen = set()
    unique_results = []
    for text, conf in results:
        if text not in seen:
            seen.add(text)
            unique_results.append((text, conf))
    
    unique_results.sort(key=lambda x: x[1], reverse=True)
    return unique_results


def text_image_to_latex(image: Image.Image, 
                       mode: str = "handwritten",
                       preprocess: bool = True,
                       try_both_modes: bool = True,
                       use_ensemble: bool = True) -> str:
    """
    Convert a PIL image of text to LaTeX code wrapped in \\text{{...}}.
    
    Enhanced version with preprocessing and fallback modes for better accuracy.
    
    This function takes a PIL Image object (not a file path) and is designed
    for use in pipelines where images are already loaded in memory.
    
    Args:
        image: PIL Image object containing text (printed or handwritten)
        mode: "printed" or "handwritten" (default: "handwritten")
        preprocess: Whether to preprocess image for better OCR (default: True)
        try_both_modes: If OCR fails or produces poor results, try other mode (default: True)
    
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
    
    # ALWAYS use ensemble approach for better accuracy
    # Tries original image first (best for TrOCR), then preprocessing strategies
    recognized_text = ""
    best_confidence = 0.0
    
    if use_ensemble:
        try:
            ensemble_results = text_image_to_latex_ensemble(image, mode, processor, model, device)
            if ensemble_results:
                # Results are already sorted by confidence
                recognized_text = ensemble_results[0][0]
                best_confidence = ensemble_results[0][1]
        except Exception as e:
            pass
    
    # If ensemble didn't produce good results, try simple approach
    if not recognized_text or best_confidence < 5.0:
        # Try original image (no preprocessing) - often best for TrOCR
        try:
            pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                generated_ids = model.generate(
                    pixel_values,
                    max_length=512,
                    num_beams=5,
                    early_stopping=True,
                    no_repeat_ngram_size=2
                )
                text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                if text.strip():
                    conf = calculate_text_confidence(text)
                    if conf > best_confidence:
                        recognized_text = text
                        best_confidence = conf
        except:
            pass
    
    # If still no good result and preprocessing is enabled, try preprocessed
    if (not recognized_text or best_confidence < 5.0) and preprocess:
        try:
            processed_image = preprocess_text_image(image, mode=mode)
            pixel_values = processor(images=processed_image, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                generated_ids = model.generate(
                    pixel_values,
                    max_length=512,
                    num_beams=5,
                    early_stopping=True,
                    no_repeat_ngram_size=2
                )
                text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                if text.strip():
                    conf = calculate_text_confidence(text)
                    if conf > best_confidence:
                        recognized_text = text
                        best_confidence = conf
        except:
            pass
    
    # ALWAYS try both modes if enabled - compare results and pick best
    if try_both_modes:
        other_mode = "printed" if mode == "handwritten" else "handwritten"
        try:
            other_processor, other_model, other_device = load_text_model(
                other_mode, model_name=None, verbose=False
            )
            
            # Try other mode with ensemble approach
            other_ensemble_results = text_image_to_latex_ensemble(
                image, other_mode, other_processor, other_model, other_device
            )
            
            if other_ensemble_results:
                other_text = other_ensemble_results[0][0]
                other_confidence = other_ensemble_results[0][1]
                
                # Use the result with higher confidence
                if other_confidence > best_confidence:
                    recognized_text = other_text
                    best_confidence = other_confidence
            
            # Also try simple original image approach with other mode
            try:
                other_pixel_values = other_processor(images=image, return_tensors="pt").pixel_values.to(other_device)
                with torch.no_grad():
                    other_generated_ids = other_model.generate(
                        other_pixel_values,
                        max_length=512,
                        num_beams=5,
                        early_stopping=True,
                        no_repeat_ngram_size=2
                    )
                    other_text = other_processor.batch_decode(other_generated_ids, skip_special_tokens=True)[0]
                    if other_text.strip():
                        other_conf = calculate_text_confidence(other_text)
                        if other_conf > best_confidence:
                            recognized_text = other_text
                            best_confidence = other_conf
            except:
                pass
        except:
            pass  # Keep original result if fallback fails
    
    # If we still don't have a good result, use what we have
    if not recognized_text:
        recognized_text = ""  # Return empty if nothing worked
    
    # Escape LaTeX special characters
    escaped_text = escape_latex(recognized_text) if recognized_text else ""
    
    # Wrap in \text{} for LaTeX (or empty if no text)
    if escaped_text:
        latex_output = f"\\text{{{escaped_text}}}"
    else:
        latex_output = "\\text{[OCR failed - no text recognized]}"
    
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

