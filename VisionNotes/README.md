# VisionNotes - Math and Text to LaTeX Converter

Takes images of handwritten or printed pages with math formulas and text, and converts them into clean LaTeX documents and PDFs. Basically, you give it a photo of your notes and it spits out a nicely formatted PDF.

## What it does

- **Segments pages**: Breaks down images into individual blocks (one formula or one sentence per block)
- **Classifies content**: Figures out whether each block is math or text
- **Runs OCR**: Uses different OCR engines depending on what it finds
  - Math formulas → specialized math OCR
  - Text → tries EasyOCR first (best for handwriting), falls back to TrOCR if needed
- **Post-processing**: Cleans up the results - removes noise, splits mixed blocks, merges fragments
- **Generates PDF**: Compiles everything into a LaTeX document and spits out a PDF

## Project layout

```
VisionNotes/
├── README.md
├── requirements.txt
├── src/                      # All the actual code
│   ├── segmentation/        # Finding blocks on the page
│   ├── classification/      # Math vs text decision making
│   ├── ocr/                 # The OCR engines
│   ├── integration/         # Pix2Text integration (optional)
│   └── pipeline/            # Main processing logic
├── notebooks/               
│   └── final_demo.ipynb  # Demo notebook - run this!
├── data/
│   └── test_images/         # Put your images here
└── output/                   # Generated LaTeX and PDF files
```

## Getting started

### Install dependencies

```bash
pip install -r requirements.txt
```

This will install PyTorch, transformers, OpenCV, and all the other stuff we need. First time setup downloads some models (~1-1.5GB), but they get cached so it's faster next time.

### Add your images

Drop your test images (JPG or PNG) into `data/test_images/`. The notebook will pick them up automatically.

### Run the demo

```bash
jupyter notebook notebooks/final_demo.ipynb
```

Just run all the cells. The notebook will:
1. Load all images from `data/test_images/`
2. Segment each page into blocks
3. Classify each block (math or text)
4. Run OCR on each block
5. Generate a LaTeX document
6. Compile to PDF (if you have a LaTeX compiler installed)

## Requirements

### Python packages

Most of these are in requirements.txt:
- `torch` - For the deep learning models
- `transformers` - For TrOCR
- `opencv-python` - For image processing
- `matplotlib` - For visualizations in the notebook
- `jupyter` - For the notebook

Optional but recommended:
- `easyocr` - Really helps with handwritten text recognition
- `pix2text` - Better layout analysis (optional, we have a fallback)
- `craft-text-detector` - Better text detection
- `nltk` - For dictionary validation

### LaTeX compiler (for PDF generation)

You need one of these to generate PDFs:
- **tectonic** (recommended): https://tectonic-typesetting.github.io/ - easier to install
- **pdflatex**: Part of TeX Live or MiKTeX

If you don't have a LaTeX compiler, you can still generate the `.tex` file and upload it to Overleaf or similar.

## How to use it

### The notebook way (easiest)

1. Open `notebooks/final_demo.ipynb`
2. Run all cells
3. Check `output/` for your LaTeX and PDF files

### Using it as a Python library

```python
from src.pipeline.multi_page_processor import process_multiple_pages
from src.pipeline.page2latex import compile_latex_to_pdf

# Process a bunch of images
image_paths = ["data/test_images/page1.jpg", "data/test_images/page2.jpg"]
latex_doc = process_multiple_pages(image_paths, output_tex="output/document.tex")

# Compile to PDF
compile_latex_to_pdf("output/document.tex", output_dir="output")
```

## How it works (the gory details)

1. **Segmentation**: Uses OpenCV to find contours and group them into blocks. Tries to be smart about noise and overlapping content.

2. **Post-processing**: This is where we clean things up:
   - Removes tiny nested blocks (like a stray variable inside a sentence)
   - Splits blocks that have multiple equations
   - Splits blocks that mix math and text (like a formula followed by a sentence)
   - Merges text fragments that got split up

3. **Classification**: Decides if each block is math or text. Uses simple heuristics:
   - Math: Has numbers, equals signs, superscripts, etc.
   - Text: Has dictionary words, sentences, etc.

4. **OCR**: 
   - Math blocks → math OCR (Pix2Text or our custom model)
   - Text blocks → tries EasyOCR first (great for handwriting), falls back to TrOCR or CRAFT+TrOCR

5. **LaTeX generation**: Wraps everything in proper LaTeX environments (equations for math, paragraphs for text)

6. **PDF compilation**: Runs tectonic or pdflatex to compile the LaTeX

## Output files

After running, you'll find:
- `output/iteration9_output.tex` - The LaTeX source (you can edit this if needed)
- `output/iteration9_output.pdf` - The compiled PDF (if LaTeX compiler is available)

## Troubleshooting

**Import errors?**
Make sure you're running from the project root directory. The imports assume you're in the VisionNotes folder.

**LaTeX won't compile?**
- Check that tectonic or pdflatex is installed and in your PATH
- Look at `output/iteration9_output.tex` - sometimes the OCR produces weird LaTeX that needs fixing
- Common issue: undefined commands like `\T` (we try to fix these, but sometimes things slip through)

**OCR not working well?**
- For handwritten text, install EasyOCR: `pip install easyocr` - it makes a huge difference
- For better layout analysis, install Pix2Text: `pip install pix2text`
- Some images just need better preprocessing - you might need to adjust thresholds in the segmentation code

**Models downloading slowly?**
First run downloads the models (TrOCR, math OCR, etc.). They're cached after that, so subsequent runs are much faster. Be patient on first run!

## Credits

Built using:
- Pix2Text by breezedeus (for math OCR)
- TrOCR by Microsoft (for text OCR)
- EasyOCR (for handwritten text)
- CRAFT text detector

## License

Part of the VisionNotes project. Use it however you want.
