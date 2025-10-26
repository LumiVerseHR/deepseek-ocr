#!/usr/bin/env python3
"""
Test script for DeepSeek-OCR
This script tests the OCR functionality on sample images
"""

import torch
import os
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
from PIL import Image
import sys

def check_environment():
    """Check if the environment is properly set up"""
    print("=" * 60)
    print("Environment Check")
    print("=" * 60)
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    # Check for flash-attn
    try:
        import flash_attn
        print(f"Flash Attention available: Yes (version {flash_attn.__version__})")
        use_flash_attn = True
    except ImportError:
        print("Flash Attention available: No (will use eager attention)")
        use_flash_attn = False

    print("=" * 60)
    return use_flash_attn

def load_model(use_flash_attn=False):
    """Load the DeepSeek-OCR model and tokenizer"""
    print("\nLoading DeepSeek-OCR model...")
    model_name = 'deepseek-ai/DeepSeek-OCR'

    try:
        # Set CUDA device
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'

        # Load tokenizer
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        # Load model with appropriate attention implementation
        print(f"Loading model (attention: {'flash_attention_2' if use_flash_attn else 'eager'})...")

        if use_flash_attn:
            attn_implementation = 'flash_attention_2'
        else:
            attn_implementation = 'eager'

        model = AutoModel.from_pretrained(
            model_name,
            _attn_implementation=attn_implementation,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16
        )

        model = model.eval().cuda()

        print("Model loaded successfully!")
        return model, tokenizer

    except Exception as e:
        print(f"Error loading model: {e}")
        raise

def test_ocr(model, tokenizer, image_path, prompt, output_dir, base_size=1024, image_size=640):
    """Run OCR on a single image"""
    print(f"\n{'='*60}")
    print(f"Testing: {Path(image_path).name}")
    print(f"Prompt: {prompt}")
    print(f"Config: base_size={base_size}, image_size={image_size}")
    print(f"{'='*60}")

    try:
        # Check if image exists
        if not os.path.exists(image_path):
            print(f"ERROR: Image not found at {image_path}")
            return None

        # Check image
        img = Image.open(image_path)
        print(f"Image size: {img.size}, mode: {img.mode}")

        # Run inference
        print("Running inference...")
        result = model.infer(
            tokenizer,
            prompt=prompt,
            image_file=image_path,
            output_path=output_dir,
            base_size=base_size,
            image_size=image_size,
            crop_mode=True,
            save_results=True,
            test_compress=False
        )

        print("\nOCR Result:")
        print("-" * 60)
        if result:
            # Truncate long results for display
            result_str = str(result)
            if len(result_str) > 500:
                print(result_str[:500] + f"\n... (truncated, total {len(result_str)} characters)")
            else:
                print(result_str)
        else:
            print("No result returned")
        print("-" * 60)

        return result

    except Exception as e:
        print(f"ERROR during inference: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main test function"""
    print("\n" + "=" * 60)
    print("DeepSeek-OCR Test Script")
    print("=" * 60)

    # Check environment
    use_flash_attn = check_environment()

    # Setup paths
    script_dir = Path(__file__).parent
    samples_dir = script_dir / "samples"
    output_dir = script_dir / "results"
    output_dir.mkdir(exist_ok=True)

    # Load model
    try:
        model, tokenizer = load_model(use_flash_attn=use_flash_attn)
    except Exception as e:
        print(f"\nFailed to load model: {e}")
        return 1

    # Test prompts
    test_cases = [
        {
            "image": "receipt1.jpg",
            "prompt": "<image>\nFree OCR.",
            "base_size": 1024,
            "image_size": 640
        },
        {
            "image": "show1.jpg",
            "prompt": "<image>\n<|grounding|>Convert the document to markdown.",
            "base_size": 1024,
            "image_size": 640
        },
        {
            "image": "show2.jpg",
            "prompt": "<image>\n<|grounding|>OCR this image.",
            "base_size": 1024,
            "image_size": 640
        }
    ]

    # Run tests
    results = []
    for i, test_case in enumerate(test_cases):
        image_path = samples_dir / test_case["image"]

        if not image_path.exists():
            print(f"\nSkipping {test_case['image']} - file not found")
            continue

        result = test_ocr(
            model,
            tokenizer,
            str(image_path),
            test_case["prompt"],
            str(output_dir),
            base_size=test_case["base_size"],
            image_size=test_case["image_size"]
        )

        results.append({
            "image": test_case["image"],
            "success": result is not None,
            "result_length": len(str(result)) if result else 0
        })

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    successful = sum(1 for r in results if r["success"])
    print(f"Total tests: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(results) - successful}")

    print("\nResults saved to:", output_dir)

    print("\nDetailed results:")
    for r in results:
        status = "✓ PASS" if r["success"] else "✗ FAIL"
        print(f"  {status} - {r['image']} ({r['result_length']} chars)")

    print("=" * 60)

    return 0 if successful == len(results) else 1

if __name__ == "__main__":
    exit(main())
