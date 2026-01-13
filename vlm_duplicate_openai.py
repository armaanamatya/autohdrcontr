"""
VLM-based duplicate detection using OpenAI's GPT-4 Vision API.
Compares two images and determines if they are duplicates (SDR/HDR pair).
"""

import base64
import os
from pathlib import Path
from openai import OpenAI
import json

# Load environment variables from .env file if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, will rely on system environment variables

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

    prompt = """You are analyzing real estate photographs to find HDR/exposure bracket duplicates. These are photos taken from the SAME spot with different camera settings (exposure, HDR processing).

## YOUR GOAL
Find photos that are essentially the SAME SHOT with different exposure/processing. Real estate photographers often take multiple exposures to merge into HDR - we want to KEEP only one of these.

## MARK AS DUPLICATE IF:
- The images show the SAME SCENE from approximately the SAME POSITION
- The main difference is LIGHTING, EXPOSURE, HDR PROCESSING, or BRIGHTNESS
- Minor camera shake or slight repositioning (a few inches) is OK - still a DUPLICATE
- One looks brighter/darker than the other but shows the same view = DUPLICATE
- Same room, same walls visible, same objects in frame = likely DUPLICATE

## MARK AS DIFFERENT (KEEP BOTH) IF:
- Camera SIGNIFICANTLY moved (different corner of room, different side of house)
- Showing DIFFERENT WALLS or DIFFERENT PARTS of the room
- Substantially DIFFERENT ANGLE (more than ~30 degrees)
- Different ROOMS entirely
- Clearly DIFFERENT COMPOSITIONS showing different content

## KEY INSIGHT FOR HDR DETECTION
HDR/exposure bracket pairs often have:
- One image darker, one brighter
- Same furniture/objects in same positions
- Same walls visible
- Slight color/contrast differences
- Windows may look very different (blown out vs detailed)

These are DUPLICATES - the photographer intended to merge them.

## FEW-SHOT EXAMPLES

Example 1 - DUPLICATE (HDR pair):
Image A: Kitchen, normal exposure, windows slightly overexposed
Image B: Same kitchen, darker exposure, window details visible
→ DUPLICATE: Same position, same framing, exposure bracket pair

Example 2 - DUPLICATE (slight movement OK):
Image A: Living room shot
Image B: Same living room, camera moved 6 inches, slightly brighter
→ DUPLICATE: Essentially same shot with minor repositioning

Example 3 - NOT DUPLICATE:
Image A: Bedroom from doorway
Image B: Same bedroom from window side
→ DIFFERENT: Camera in completely different position

Example 4 - DUPLICATE (processing difference):
Image A: Exterior house, flat colors
Image B: Same exterior, enhanced HDR, vivid colors
→ DUPLICATE: Same shot, different post-processing

Example 5 - NOT DUPLICATE:
Image A: Kitchen facing stove
Image B: Kitchen facing sink
→ DIFFERENT: Different walls visible, different view

## BE GENEROUS WITH DUPLICATES
If two images look like they could be from the same photo session, same position, and the main difference is lighting/processing - mark as DUPLICATE.

Photographers don't need 3 shots of the same view with different exposures.

## OUTPUT FORMAT (JSON)

{
    "is_duplicate": true/false,
    "confidence": 0.0-1.0,
    "reasoning": {
        "camera_position": "same" | "different" | "uncertain",
        "angle": "same" | "slightly_different" | "very_different",
        "subject": "identical" | "similar" | "different",
        "composition": "identical" | "slightly_different" | "different",
        "main_difference": "lighting_only" | "exposure_only" | "angle" | "position" | "subject" | "composition",
        "explanation": "Detailed explanation of your decision"
    },
    "decision_factors": [
        "List the key factors that led to this decision"
    ]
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
        max_tokens=800,  # Increased for more detailed reasoning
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
        
        # Handle new structured reasoning format while maintaining backward compatibility
        if isinstance(result.get('reasoning'), dict):
            # New structured format - extract explanation for backward compatibility
            reasoning_dict = result['reasoning']
            explanation = reasoning_dict.get('explanation', str(reasoning_dict))
            # Keep both structured and simple reasoning
            result['reasoning'] = explanation
            result['reasoning_structured'] = reasoning_dict
        # If reasoning is already a string, keep it as is
        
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
        print("Error: OpenAI API key required.")
        print("\nSet your API key using one of these methods:")
        print("  1. Create a .env file: OPENAI_API_KEY=sk-your-key-here")
        print("  2. Set environment variable: export OPENAI_API_KEY='sk-your-key-here'")
        print("  3. Use --api-key option")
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
