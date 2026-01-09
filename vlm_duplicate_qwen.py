"""
VLM-based duplicate detection using local Qwen 2.5-VL model.
Compares two images and determines if they are duplicates (SDR/HDR pair).
"""

import torch
from PIL import Image
from pathlib import Path
import json
import re
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, AutoModelForVision2Seq
from qwen_vl_utils import process_vision_info

def load_qwen_model(model_name="Qwen/Qwen2-VL-7B-Instruct", device="cuda"):
    """
    Load Qwen 2.5-VL model.

    Args:
        model_name: Model identifier (can use 2B, 7B, or 72B variants)
        device: 'cuda' or 'cpu'

    Returns:
        model, processor
    """
    print(f"Loading model: {model_name}")
    print(f"This may take a while on first run...")

    # Determine model class based on model name
    # Qwen2.5-VL uses a different architecture than Qwen2-VL
    if "Qwen2.5" in model_name or "qwen2.5" in model_name.lower():
        model_class = AutoModelForVision2Seq
    else:
        model_class = Qwen2VLForConditionalGeneration

    # Load model
    model = model_class.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None
    )

    # Load processor
    processor = AutoProcessor.from_pretrained(model_name)

    print(f"Model loaded successfully on {device}")
    return model, processor

def check_duplicates_with_qwen(image1_path, image2_path, model=None, processor=None, model_name="Qwen/Qwen2-VL-7B-Instruct"):
    """
    Use Qwen 2.5-VL to determine if two images are duplicates.

    Args:
        image1_path: Path to first image
        image2_path: Path to second image
        model: Pre-loaded model (optional)
        processor: Pre-loaded processor (optional)
        model_name: Model to use if not pre-loaded

    Returns:
        dict with 'is_duplicate', 'confidence', and 'reasoning'
    """
    # Load model if not provided
    if model is None or processor is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, processor = load_qwen_model(model_name, device)

    prompt = """You are analyzing two photographs to determine if they are duplicates - specifically if they show the exact same scene but one might be an HDR (High Dynamic Range) version and the other an SDR (Standard Dynamic Range) version.

Two images are considered DUPLICATES if:
1. They show the exact same scene/composition
2. They appear to be taken at the same moment (or near-identical moments in a burst)
3. The subject, framing, and perspective are identical
4. The only differences might be in exposure, dynamic range, brightness, or color processing

Two images are NOT duplicates if:
- They show different scenes or subjects
- They have different camera angles or framing
- They were taken at noticeably different times
- They show motion or change in the scene

Analyze these two images and respond in JSON format:
{
    "is_duplicate": true/false,
    "confidence": 0.0-1.0,
    "reasoning": "brief explanation of your decision",
    "differences_noted": "any visible differences (exposure, brightness, etc.)"
}

Respond with ONLY the JSON, no other text."""

    # Prepare messages with both images
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image1_path)},
                {"type": "image", "image": str(image2_path)},
                {"type": "text", "text": prompt}
            ]
        }
    ]

    # Prepare for inference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    )

    # Move inputs to device
    device = next(model.parameters()).device
    inputs = inputs.to(device)

    # Generate response
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=500,
            temperature=0.1,  # Low temperature for consistency
            do_sample=False
        )

    # Trim input tokens from output
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    # Decode response
    response_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    # Parse JSON response
    try:
        # Remove markdown code blocks if present
        cleaned_text = response_text
        if "```json" in cleaned_text:
            cleaned_text = cleaned_text.split("```json")[1].split("```")[0].strip()
        elif "```" in cleaned_text:
            cleaned_text = cleaned_text.split("```")[1].split("```")[0].strip()

        result = json.loads(cleaned_text)
    except json.JSONDecodeError:
        # Fallback parsing if JSON fails
        print(f"Warning: Could not parse JSON. Raw response:\n{response_text}\n")

        # Try to extract information from text
        is_dup = any(word in response_text.lower() for word in ["duplicate", "same scene", "identical"])

        result = {
            "is_duplicate": is_dup,
            "confidence": 0.5,
            "reasoning": response_text,
            "differences_noted": "Could not parse structured response"
        }

    return result

def batch_check_duplicates(image_pairs, model_name="Qwen/Qwen2-VL-7B-Instruct"):
    """
    Check multiple image pairs for duplicates using pre-loaded model.

    Args:
        image_pairs: List of tuples [(img1, img2), ...]
        model_name: Model to use

    Returns:
        List of results for each pair
    """
    # Load model once for all pairs
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_qwen_model(model_name, device)

    results = []

    for i, (img1, img2) in enumerate(image_pairs):
        print(f"\nAnalyzing pair {i+1}/{len(image_pairs)}: {Path(img1).name} vs {Path(img2).name}")

        try:
            result = check_duplicates_with_qwen(img1, img2, model, processor)
            result['image1'] = str(img1)
            result['image2'] = str(img2)
            results.append(result)

            print(f"  Duplicate: {result['is_duplicate']} (confidence: {result.get('confidence', 'N/A')})")
            print(f"  Reasoning: {result.get('reasoning', 'N/A')}")

        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                'image1': str(img1),
                'image2': str(img2),
                'error': str(e)
            })

    return results

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Detect duplicate images using Qwen 2.5-VL')
    parser.add_argument('image1', help='Path to first image')
    parser.add_argument('image2', help='Path to second image')
    parser.add_argument('--model', default='Qwen/Qwen2-VL-7B-Instruct',
                      help='Model name (Qwen/Qwen2-VL-2B-Instruct, Qwen/Qwen2-VL-7B-Instruct, or Qwen/Qwen2-VL-72B-Instruct)')
    parser.add_argument('--output', help='Save result to JSON file')
    parser.add_argument('--cpu', action='store_true', help='Use CPU instead of GPU')

    args = parser.parse_args()

    # Check if images exist
    if not Path(args.image1).exists():
        print(f"Error: Image not found: {args.image1}")
        exit(1)
    if not Path(args.image2).exists():
        print(f"Error: Image not found: {args.image2}")
        exit(1)

    # Check device
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device == "cpu":
        print("Warning: Running on CPU will be very slow. Consider using a GPU.")

    print(f"\nAnalyzing images:")
    print(f"  Image 1: {args.image1}")
    print(f"  Image 2: {args.image2}")
    print()

    # Load model and check duplicates
    model, processor = load_qwen_model(args.model, device)
    result = check_duplicates_with_qwen(args.image1, args.image2, model, processor)

    print(f"\nResult:")
    print(f"  Is Duplicate: {result['is_duplicate']}")
    print(f"  Confidence: {result.get('confidence', 'N/A')}")
    print(f"  Reasoning: {result.get('reasoning', 'N/A')}")
    print(f"  Differences: {result.get('differences_noted', 'N/A')}")

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nResult saved to: {args.output}")
