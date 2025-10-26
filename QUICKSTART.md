# DeepSeek-OCR Quick Start Guide

## ✅ Setup Complete!

Your DeepSeek-OCR installation is ready to use on your RTX 4090 GPU.

## Basic Usage

### Simple OCR Script

Create a file `my_ocr.py`:

```python
#!/usr/bin/env python3
from transformers import AutoModel, AutoTokenizer
import torch
import os

# Setup
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
model_name = 'deepseek-ai/DeepSeek-OCR'

# Load model (first time will download from HuggingFace)
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_name,
    _attn_implementation='eager',  # Works without flash-attn
    trust_remote_code=True,
    use_safetensors=True,
    torch_dtype=torch.bfloat16
)
model = model.eval().cuda()
print("Model loaded!")

# Run OCR
image_path = "your_image.jpg"
prompt = "<image>\nFree OCR."  # Simple OCR
# prompt = "<image>\n<|grounding|>Convert the document to markdown."  # Markdown

result = model.infer(
    tokenizer,
    prompt=prompt,
    image_file=image_path,
    output_path="./output",
    base_size=1024,      # Resolution: 512 (tiny), 640 (small), 1024 (base), 1280 (large)
    image_size=640,
    crop_mode=True,      # Use dynamic resolution (Gundam mode)
    save_results=True,
    test_compress=False
)
```

## Prompt Templates

### 1. Basic OCR
```python
prompt = "<image>\nFree OCR."
```
Extracts all text from the image without formatting.

### 2. Markdown Conversion
```python
prompt = "<image>\n<|grounding|>Convert the document to markdown."
```
Converts document to markdown with headers, lists, and structure.

### 3. Spatial Grounding (Find Text)
```python
prompt = "<image>\nLocate <|ref|>search text<|/ref|> in the image."
```
Finds specific text and returns its coordinates.

### 4. General OCR with Layout
```python
prompt = "<image>\n<|grounding|>OCR this image."
```
Extracts text with layout information and bounding boxes.

### 5. Parse Figures/Charts
```python
prompt = "<image>\nParse the figure."
```
Specialized for extracting text from charts and figures.

## Resolution Modes

Choose based on your needs:

| Mode | base_size | image_size | crop_mode | Tokens | Use Case |
|------|-----------|------------|-----------|--------|----------|
| Tiny | 512 | 512 | False | 64 | Quick/simple docs |
| Small | 640 | 640 | False | 100 | Standard docs |
| Base | 1024 | 1024 | False | 256 | Detailed docs |
| Large | 1280 | 1280 | False | 400 | High-res docs |
| Gundam | 1024 | 640 | True | Variable | Complex layouts |

**Recommended:** Base mode (1024x1024) or Gundam mode for most use cases.

## Performance Tips

1. **Batch Processing**: Load model once, process multiple images
2. **GPU Memory**: Base mode uses ~5-8GB VRAM
3. **Speed**: ~30-60 seconds per image depending on complexity
4. **Image Quality**: Higher resolution input = better results

## Example: Batch Processing

```python
import glob

# Load model once
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, ...).eval().cuda()

# Process multiple images
for image_file in glob.glob("images/*.jpg"):
    print(f"Processing {image_file}...")
    model.infer(
        tokenizer,
        prompt="<image>\nFree OCR.",
        image_file=image_file,
        output_path="./results",
        base_size=1024,
        image_size=640,
        crop_mode=True,
        save_results=True
    )
```

## Output Files

Results are saved in the `output_path` directory:
- `result.mmd` - Extracted text/markdown
- `result_with_boxes.jpg` - Image with bounding boxes
- `images/` - Processed image tiles

## Troubleshooting

### Issue: "CUDA out of memory"
**Solution**: Use smaller resolution mode (e.g., base_size=640 instead of 1024)

### Issue: "Model not found"
**Solution**: Ensure you have internet connection for first-time download

### Issue: "Flash attention warning"
**Solution**: Ignore it! The model works fine with eager attention

### Issue: Slow processing
**Solution**:
- Ensure GPU is being used: `torch.cuda.is_available()` should return `True`
- Check GPU usage: `nvidia-smi`
- First run is slower (model loading + compilation)

## Supported Document Types

✅ Receipts and invoices
✅ Business documents
✅ Scientific papers
✅ Mathematical documents (LaTeX support)
✅ Multi-language documents (100+ languages)
✅ Tables and forms
✅ Handwritten text (some support)
✅ Charts and figures

## Advanced Features

### Custom Temperature
```python
# Not supported via infer() directly
# Use transformers.generate() for custom sampling parameters
```

### Save Text Only
```python
# After running infer, read the result file:
with open("output/result.mmd", "r") as f:
    text = f.read()
    print(text)
```

## Next Steps

1. Test with your own images in `samples/`
2. Adjust resolution modes for your use case
3. Try different prompts for better results
4. Integrate into your workflow/application

## Support

- GitHub: https://github.com/deepseek-ai/DeepSeek-OCR
- HuggingFace: https://huggingface.co/deepseek-ai/DeepSeek-OCR
- Paper: https://arxiv.org/abs/2510.18234

## Test Scripts in This Directory

- `test_deepseek_ocr.py` - Comprehensive test suite
- `simple_ocr_test.py` - Simple test script
- `samples/` - Sample images for testing
- `results/` - OCR output files

---
**Status: ✅ READY FOR PRODUCTION USE**
