import argparse
import html
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry

CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
CHECKPOINT_NAME = "sam_vit_b_01ec64.pth"


def get_args():
    parser = argparse.ArgumentParser(description="Lab 6 SAM demo")
    parser.add_argument("--image", type=Path, default=Path("notebooks/images/truck.jpg"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def download_weights(path):
    if path.exists() and path.stat().st_size > 100_000_000:
        return path
    tmp = path.with_suffix(".pth.tmp")
    print(f"Downloading {CHECKPOINT_NAME}...")
    urllib.request.urlretrieve(CHECKPOINT_URL, tmp)
    tmp.replace(path)
    return path


def get_device(mode):
    if mode == "cpu":
        return torch.device("cpu"), "CPU"
    if torch.cuda.is_available():
        return torch.device("cuda"), "CUDA"
    if mode == "cuda":
        raise RuntimeError("CUDA is not available")
    return torch.device("cpu"), "CPU (CUDA not found)"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def plot_auto_masks(image, masks, elapsed, save_path):
    h, w = image.shape[:2]
    sorted_masks = sorted(masks, key=lambda x: x["area"], reverse=True)
    rng = np.random.default_rng(42)
    overlay = np.zeros((h, w, 4), dtype=np.float32)
    for m in sorted_masks:
        color = np.concatenate([rng.uniform(0.15, 0.95, 3), [0.48]])
        overlay[m["segmentation"]] = color

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    axes[0].imshow(image)
    axes[0].set_title(f"Original ({w}x{h})")
    axes[0].axis("off")

    axes[1].imshow(image)
    axes[1].imshow(overlay)
    axes[1].set_title(f"SamAutomaticMaskGenerator ({len(masks)} masks, {elapsed:.2f}s)")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_prompt_masks(image, point, masks, scores, save_path):
    h, w = image.shape[:2]
    colors = [
        np.array([0.12, 0.56, 1.0, 0.5]),
        np.array([0.2, 0.78, 0.45, 0.5]),
        np.array([0.95, 0.52, 0.15, 0.5]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    ax = axes.ravel()

    ax[0].imshow(image)
    ax[0].scatter(point[:, 0], point[:, 1], color="lime", marker="*", s=350, edgecolor="white", linewidth=1.2)
    ax[0].set_title(f"Input + point ({int(point[0, 0])}, {int(point[0, 1])})")
    ax[0].axis("off")

    order = np.argsort(scores)[::-1]
    for i, idx in enumerate(order[:3]):
        m = masks[idx]
        rgba = m.astype(np.float32)[..., None] * colors[i].reshape(1, 1, 4)
        ax[i + 1].imshow(image)
        ax[i + 1].imshow(rgba)
        ax[i + 1].scatter(point[:, 0], point[:, 1], color="lime", marker="*", s=280, edgecolor="white", linewidth=1.0)
        ax[i + 1].set_title(f"Mask {i + 1} | IoU: {scores[idx]:.3f} | Area: {int(m.sum()):,} px")
        ax[i + 1].axis("off")

    fig.suptitle("SamPredictor (multimask_output=True)", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def write_html(out_dir, info, log_text):
    page = f"""<!DOCTYPE html>
<html lang="uk">
<head>
  <meta charset="UTF-8">
  <title>Lab 6 - Segment Anything Demo</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      max-width: 1360px;
      margin: 16px auto;
      padding: 0 18px;
      background: #f7f8fa;
      color: #222;
    }}
    h1 {{ font-size: 20px; margin: 0 0 8px; }}
    h2 {{ font-size: 15px; margin: 0 0 10px; }}
    .info {{
      background: #fff;
      border: 1px solid #ddd;
      padding: 10px 14px;
      border-radius: 6px;
      margin-bottom: 14px;
      font-size: 13.5px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      margin-bottom: 14px;
      align-items: start;
    }}
    .box {{
      background: #fff;
      border: 1px solid #ddd;
      padding: 12px;
      border-radius: 6px;
    }}
    img {{ width: 100%; height: auto; display: block; }}
    pre {{
      background: #1e2430;
      color: #eaeef5;
      padding: 12px;
      border-radius: 6px;
      overflow-x: auto;
      font-size: 12.5px;
      line-height: 1.4;
      margin: 0;
    }}
  </style>
</head>
<body>
  <h1>Лабораторна робота №6: Демонстрація Segment Anything (SAM)</h1>
  <div class="info">
    Модель: <b>vit_b</b> ({html.escape(CHECKPOINT_NAME)}) |
    Зображення: <b>{html.escape(info['image'])}</b> ({info['w']}x{info['h']}) |
    Пристрій: <b>{html.escape(info['device'])}</b> |
    Завантаження: {info['load_time']:.3f} с |
    Режим A: {info['auto_count']} масок ({info['auto_time']:.3f} с) |
    Режим B: encoder {info['enc_time']:.3f} с, decoder {info['dec_time'] * 1000:.2f} мс
  </div>

  <div class="grid">
    <div class="box">
      <h2>Режим A: Автоматична сегментація (SamAutomaticMaskGenerator)</h2>
      <img src="demo_auto_result.png" alt="Auto segmentation">
    </div>

    <div class="box">
      <h2>Режим B: Сегментація за точковим промптом (SamPredictor)</h2>
      <img src="demo_prompt_result.png" alt="Prompt segmentation">
    </div>
  </div>

  <div class="box">
    <h2>Вивід консолі (outputs/demo_output.txt)</h2>
    <pre>{html.escape(log_text)}</pre>
  </div>
</body>
</html>
"""
    (out_dir / "demo_preview.html").write_text(page, encoding="utf-8")


def main():
    args = get_args()
    root = Path(__file__).resolve().parent
    img_path = args.image if args.image.is_absolute() else (Path.cwd() / args.image)
    if not img_path.exists():
        img_path = root / args.image

    out_dir = args.output_dir if args.output_dir.is_absolute() else (Path.cwd() / args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = download_weights(root / CHECKPOINT_NAME)
    device, dev_name = get_device(args.device)

    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    logs = []

    def out(text=""):
        print(text)
        logs.append(text)

    out("Lab 6: Segment Anything (SAM) Demo")
    out(f"PyTorch: {torch.__version__}")
    out(f"Device: {dev_name}")
    out(f"Image: {args.image.as_posix()} ({w}x{h})")

    t0 = time.perf_counter()
    sam = sam_model_registry["vit_b"](checkpoint=str(ckpt))
    sam.to(device=device)
    sync(device)
    load_time = time.perf_counter() - t0
    out(f"Model load time: {load_time:.3f} s")

    out("\n--- Mode A: SamAutomaticMaskGenerator ---")
    out("Params: points_per_side=16, pred_iou_thresh=0.88, stability_score_thresh=0.92")
    generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=16,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.92,
    )
    sync(device)
    t1 = time.perf_counter()
    auto_masks = generator.generate(image)
    sync(device)
    auto_time = time.perf_counter() - t1

    top_masks = sorted(auto_masks, key=lambda m: m["area"], reverse=True)
    out(f"Masks count: {len(auto_masks)}")
    out(f"Inference time: {auto_time:.3f} s")
    out("Top-5 largest masks:")
    for i, m in enumerate(top_masks[:5], start=1):
        out(
            f"  {i}. area={m['area']} px, "
            f"predicted_iou={m['predicted_iou']:.4f}, "
            f"stability_score={m['stability_score']:.4f}"
        )

    auto_img = out_dir / "demo_auto_result.png"
    plot_auto_masks(image, auto_masks, auto_time, auto_img)

    out("\n--- Mode B: SamPredictor ---")
    px, py = w // 2, h // 2
    point = np.array([[px, py]])
    label = np.array([1])
    out(f"Prompt point: ({px}, {py}), label=1")

    predictor = SamPredictor(sam)
    sync(device)
    t2 = time.perf_counter()
    predictor.set_image(image)
    sync(device)
    enc_time = time.perf_counter() - t2

    sync(device)
    t3 = time.perf_counter()
    masks, scores, _ = predictor.predict(
        point_coords=point,
        point_labels=label,
        multimask_output=True,
    )
    sync(device)
    dec_time = time.perf_counter() - t3

    out(f"Image encoder time: {enc_time:.3f} s")
    out(f"Mask decoder time: {dec_time * 1000:.2f} ms")
    out(f"Total Mode B time: {enc_time + dec_time:.3f} s")
    for idx in np.argsort(scores)[::-1]:
        out(
            f"  Mask idx={idx}: predicted_iou={float(scores[idx]):.4f}, "
            f"area={int(masks[idx].sum())} px"
        )

    prompt_img = out_dir / "demo_prompt_result.png"
    plot_prompt_masks(image, point, masks, scores, prompt_img)

    log_text = "\n".join(logs) + "\n"
    (out_dir / "demo_output.txt").write_text(log_text, encoding="utf-8")

    write_html(
        out_dir,
        {
            "image": args.image.as_posix(),
            "w": w,
            "h": h,
            "device": dev_name,
            "load_time": load_time,
            "auto_count": len(auto_masks),
            "auto_time": auto_time,
            "enc_time": enc_time,
            "dec_time": dec_time,
        },
        log_text,
    )


if __name__ == "__main__":
    main()
