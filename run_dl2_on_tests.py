"""Run DL2 Siamese duplicate detection on test_1 through test_5.

Usage (from project root, with env that has torch/torchvision):
  python run_dl2_on_tests.py
  python run_dl2_on_tests.py --threshold 0.98
  python run_dl2_on_tests.py --threshold 0.95 --checkpoint dl2/checkpoints/best_model.pth
  python run_dl2_on_tests.py --no-viz   # skip pairwise visualizations

Results are written to dl2/results/test_1, dl2/results/test_2, ... (duplicate_pairs.json,
duplicate_clusters.json, similarity_matrix.npy, and visualizations/ per folder).
"""

import sys
from pathlib import Path
from typing import List, Tuple

# Allow importing from dl2/scripts
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "dl2" / "scripts"))

from inference import (
    load_model,
    generate_embeddings,
    compute_similarity_matrix,
    find_duplicates,
    cluster_duplicates,
    save_results,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
TEST_FOLDERS = ["test_1", "test_2", "test_3", "test_4", "test_5"]
DEFAULT_THRESHOLD = 0.98
VIZ_MAX_HEIGHT = 500
NEAR_MISS_COUNT = 5  # number of high-similarity non-duplicate pairs to visualize for comparison


def _safe_font(size: int):
    try:
        from PIL import ImageFont
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return None


def create_pair_visualization(
    img1_path: Path,
    img2_path: Path,
    similarity: float,
    is_duplicate: bool,
    output_path: Path,
) -> None:
    """Create a side-by-side image with similarity and prediction label."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        img1 = Image.open(img1_path).convert("RGB")
        img2 = Image.open(img2_path).convert("RGB")
    except Exception:
        return

    target_h = min(VIZ_MAX_HEIGHT, img1.height, img2.height)
    r1 = target_h / img1.height
    r2 = target_h / img2.height
    w1 = int(img1.width * r1)
    w2 = int(img2.width * r2)
    img1_r = img1.resize((w1, target_h), Image.Resampling.LANCZOS)
    img2_r = img2.resize((w2, target_h), Image.Resampling.LANCZOS)

    gap = 16
    label_h = 80
    total_w = w1 + gap + w2
    total_h = target_h + label_h
    canvas = Image.new("RGB", (total_w, total_h), color=(40, 40, 40))
    canvas.paste(img1_r, (0, 0))
    canvas.paste(img2_r, (w1 + gap, 0))

    draw = ImageDraw.Draw(canvas)
    font = _safe_font(14)
    font_small = _safe_font(12)
    if font is None:
        font = font_small or ImageFont.load_default()
    if font_small is None:
        font_small = font

    y = target_h + 8
    draw.text((0, y), f"L: {img1_path.name}", fill=(220, 220, 220), font=font_small)
    draw.text((w1 + gap, y), f"R: {img2_path.name}", fill=(220, 220, 220), font=font_small)
    y += 22
    sim_text = f"Similarity: {similarity:.4f}  |  Threshold: duplicate if >= threshold"
    draw.text((0, y), sim_text, fill=(180, 180, 180), font=font_small)
    y += 22
    pred_color = (100, 255, 100) if is_duplicate else (255, 150, 100)
    pred_text = "DL2 prediction: DUPLICATE" if is_duplicate else "DL2 prediction: not duplicate"
    draw.text((0, y), pred_text, fill=pred_color, font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


def create_pair_visualizations(
    image_paths: List[Path],
    duplicates: List[Tuple[int, int, float]],
    similarity_matrix,
    threshold: float,
    output_dir: Path,
) -> None:
    """Write pairwise visualizations for predicted duplicates and a few near-misses."""
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    n = len(image_paths)
    # Predicted duplicate pairs
    for idx, (i, j, sim) in enumerate(duplicates):
        out_name = f"pair_{idx + 1:03d}_sim{sim:.4f}_{image_paths[i].stem}_{image_paths[j].stem}.jpg"
        create_pair_visualization(
            image_paths[i],
            image_paths[j],
            sim,
            is_duplicate=True,
            output_path=viz_dir / out_name,
        )
    created = len(duplicates)

    # Near-miss: pairs with high similarity but below threshold (for comparison)
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(similarity_matrix[i, j])
            if threshold > sim >= threshold - 0.10:  # within 0.10 of threshold
                candidates.append((sim, i, j))
    candidates.sort(key=lambda x: -x[0])
    for rank, (sim, i, j) in enumerate(candidates[:NEAR_MISS_COUNT]):
        out_name = f"near_miss_{rank + 1:02d}_sim{sim:.4f}_{image_paths[i].stem}_{image_paths[j].stem}.jpg"
        create_pair_visualization(
            image_paths[i],
            image_paths[j],
            sim,
            is_duplicate=False,
            output_path=viz_dir / out_name,
        )
        created += 1

    print(f"  Visualizations: {viz_dir} ({len(duplicates)} pairs + {min(NEAR_MISS_COUNT, len(candidates))} near-miss)")


def main(
    threshold: float = DEFAULT_THRESHOLD,
    checkpoint_path: Path = None,
    batch_size: int = 32,
    create_visualizations: bool = True,
) -> None:
    if checkpoint_path is None:
        checkpoint_path = PROJECT_ROOT / "dl2" / "checkpoints" / "best_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading model from {checkpoint_path}")
    model = load_model(checkpoint_path)
    print(f"Threshold: {threshold}\n")

    for folder_name in TEST_FOLDERS:
        images_dir = PROJECT_ROOT / folder_name
        if not images_dir.is_dir():
            print(f"Skipping {folder_name} (not a directory)")
            continue

        image_paths = [
            p
            for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not image_paths:
            print(f"Skipping {folder_name} (no images)")
            continue

        print(f"--- {folder_name} ({len(image_paths)} images) ---")
        embeddings = generate_embeddings(model, image_paths, batch_size=batch_size)
        similarity_matrix = compute_similarity_matrix(embeddings)
        duplicates = find_duplicates(image_paths, similarity_matrix, threshold=threshold)
        clusters = cluster_duplicates(duplicates, len(image_paths))

        output_dir = PROJECT_ROOT / "dl2" / "results" / folder_name
        save_results(output_dir, image_paths, duplicates, clusters, similarity_matrix)
        print(f"  Duplicate pairs: {len(duplicates)}, clusters: {len(clusters)}")

        if create_visualizations:
            create_pair_visualizations(
                image_paths,
                duplicates,
                similarity_matrix,
                threshold,
                output_dir,
            )
        print()

    print("Done. Results in dl2/results/test_1 .. test_5")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run DL2 on test_1 to test_5")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Cosine similarity threshold (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to checkpoint (default: dl2/checkpoints/best_model.pth)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Skip creating pairwise comparison visualizations",
    )
    args = parser.parse_args()

    main(
        threshold=args.threshold,
        checkpoint_path=args.checkpoint,
        batch_size=args.batch_size,
        create_visualizations=not args.no_viz,
    )
