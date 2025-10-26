#!/usr/bin/env python3
"""
DeepSeek-OCR Demo Script
Simple demonstration of OCR capabilities
"""

from transformers import AutoModel, AutoTokenizer
import torch
import os
from pathlib import Path

def print_header(text):
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)

def main():
    print_header("🚀 DeepSeek-OCR Demo")

    # Setup
    os.environ["CUDA_VISIBLE_DEVICES"] = '0'
    model_name = 'deepseek-ai/DeepSeek-OCR'

    print("\n📋 Configuration:")
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Model: {model_name}")
    print(f"   Mode: Eager Attention (no flash-attn required)")

    # Load model
    print("\n⏳ Loading model (this may take a moment)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name,
        _attn_implementation='eager',
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16
    )
    model = model.eval().cuda()
    print("✅ Model loaded successfully!")

    # Prepare samples
    samples_dir = Path("samples")
    output_dir = Path("demo_results")
    output_dir.mkdir(exist_ok=True)

    # Demo configurations
    demos = [
        {
            "name": "Receipt OCR",
            "image": "receipt1.jpg",
            "prompt": "<image>\nFree OCR.",
            "description": "Extract all text from a receipt"
        },
        {
            "name": "Document to Markdown",
            "image": "show1.jpg",
            "prompt": "<image>\n<|grounding|>Convert the document to markdown.",
            "description": "Convert document to structured markdown"
        }
    ]

    # Run demos
    for i, demo in enumerate(demos, 1):
        print_header(f"Demo {i}/{len(demos)}: {demo['name']}")
        print(f"   Description: {demo['description']}")
        print(f"   Image: {demo['image']}")
        print(f"   Prompt: {demo['prompt'][:50]}...")

        image_path = samples_dir / demo['image']
        if not image_path.exists():
            print(f"   ⚠️  Image not found, skipping...")
            continue

        print(f"\n   🔍 Processing...")

        try:
            result = model.infer(
                tokenizer,
                prompt=demo['prompt'],
                image_file=str(image_path),
                output_path=str(output_dir / f"demo{i}"),
                base_size=1024,
                image_size=640,
                crop_mode=True,
                save_results=True,
                test_compress=False
            )

            # Check output
            output_file = output_dir / f"demo{i}" / "result.mmd"
            if output_file.exists():
                with open(output_file, 'r') as f:
                    content = f.read()
                print(f"   ✅ SUCCESS! Extracted {len(content)} characters")
                print(f"   📄 Results saved to: {output_file}")

                # Show preview
                if len(content) > 200:
                    print(f"\n   Preview (first 200 chars):")
                    print(f"   {content[:200]}...")
                else:
                    print(f"\n   Full result:")
                    print(f"   {content}")
            else:
                print(f"   ⚠️  Output file not created, but OCR text was printed above")

        except Exception as e:
            print(f"   ❌ Error: {e}")

    # Summary
    print_header("✅ Demo Complete!")
    print(f"\n📁 Results saved to: {output_dir}/")
    print(f"\n💡 Next steps:")
    print(f"   1. Check the results in {output_dir}/")
    print(f"   2. Try your own images by placing them in samples/")
    print(f"   3. Read QUICKSTART.md for more examples")
    print(f"   4. Modify this script for your use case")
    print("\n🎉 DeepSeek-OCR is ready for production use!\n")

if __name__ == "__main__":
    main()
