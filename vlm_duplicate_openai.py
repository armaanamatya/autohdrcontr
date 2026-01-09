"""
VLM-based duplicate detection using OpenAI's GPT-4 Vision API.
Compares two images and determines if they are duplicates (SDR/HDR pair).
"""

import base64
import os
from pathlib import Path
from openai import OpenAI
import json

def encode_image(image_path):
    """Encode image to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def check_duplicates_with_gpt4v(image1_path, image2_path, api_key=None):
    """
    Use GPT-4 Vision to determine if two images are duplicates.

    Args:
        image1_path: Path to first image
        image2_path: Path to second image
        api_key: OpenAI API key (or set OPENAI_API_KEY env variable)

    Returns:
        dict with 'is_duplicate', 'confidence', and 'reasoning'
    """
    client = OpenAI(api_key=api_key or os.getenv('OPENAI_API_KEY'))

    # Encode both images
    base64_image1 = encode_image(image1_path)
    base64_image2 = encode_image(image2_path)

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
}"""

    response = client.chat.completions.create(
        model="gpt-4o",  # Using GPT-4o which has vision capabilities
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image1}",
                            "detail": "high"
                        }
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image2}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ],
        max_tokens=500,
        temperature=0.1  # Low temperature for more consistent results
    )

    # Parse the response
    result_text = response.choices[0].message.content

    # Try to extract JSON from the response
    try:
        # Remove markdown code blocks if present
        if "```json" in result_text:
            result_text = result_text.split("```json")[1].split("```")[0].strip()
        elif "```" in result_text:
            result_text = result_text.split("```")[1].split("```")[0].strip()

        result = json.loads(result_text)
    except json.JSONDecodeError:
        # Fallback if JSON parsing fails
        result = {
            "is_duplicate": "duplicate" in result_text.lower() or "same scene" in result_text.lower(),
            "confidence": 0.5,
            "reasoning": result_text,
            "differences_noted": "Parse error - see reasoning"
        }

    return result

def batch_check_duplicates(image_pairs, api_key=None):
    """
    Check multiple image pairs for duplicates.

    Args:
        image_pairs: List of tuples [(img1, img2), ...]
        api_key: OpenAI API key

    Returns:
        List of results for each pair
    """
    results = []

    for i, (img1, img2) in enumerate(image_pairs):
        print(f"\nAnalyzing pair {i+1}/{len(image_pairs)}: {Path(img1).name} vs {Path(img2).name}")

        try:
            result = check_duplicates_with_gpt4v(img1, img2, api_key)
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

    parser = argparse.ArgumentParser(description='Detect duplicate images using OpenAI GPT-4 Vision')
    parser.add_argument('image1', help='Path to first image')
    parser.add_argument('image2', help='Path to second image')
    parser.add_argument('--api-key', help='OpenAI API key (or set OPENAI_API_KEY env var)')
    parser.add_argument('--output', help='Save result to JSON file')

    args = parser.parse_args()

    # Check if API key is available
    api_key = args.api_key or os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: OpenAI API key required. Set OPENAI_API_KEY environment variable or use --api-key")
        exit(1)

    # Check if images exist
    if not os.path.exists(args.image1):
        print(f"Error: Image not found: {args.image1}")
        exit(1)
    if not os.path.exists(args.image2):
        print(f"Error: Image not found: {args.image2}")
        exit(1)

    print(f"Analyzing images:")
    print(f"  Image 1: {args.image1}")
    print(f"  Image 2: {args.image2}")
    print()

    result = check_duplicates_with_gpt4v(args.image1, args.image2, api_key)

    print(f"\nResult:")
    print(f"  Is Duplicate: {result['is_duplicate']}")
    print(f"  Confidence: {result.get('confidence', 'N/A')}")
    print(f"  Reasoning: {result.get('reasoning', 'N/A')}")
    print(f"  Differences: {result.get('differences_noted', 'N/A')}")

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nResult saved to: {args.output}")
