from pathlib import Path
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid
from dataset import make_dataloader
from generate import load_model, p_sample
from train import make_noise_schedule, q_sample


NOISE_STEPS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000)
OUTPUT_PATH = Path("outputs/evaluation.png")


def save_comparison(rows, output_path):
    tile_size = 128
    padding = 8
    label_width = 64
    header_height = 32
    titles = ("Original", "Noisy input", "Reconstruction")

    images = F.interpolate(torch.cat(rows), size=(tile_size, tile_size), mode="nearest")
    grid = to_pil_image(make_grid(images, nrow=len(titles), padding=padding, pad_value=1.0))
    canvas = Image.new("RGB", (label_width + grid.width, header_height + grid.height), "white")
    canvas.paste(grid, (label_width, header_height))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    draw.text((label_width // 2, header_height // 2), "Step", fill="black", font=font, anchor="mm")
    for column, title in enumerate(titles):
        x = label_width + padding + column * (tile_size + padding) + tile_size // 2
        draw.text((x, header_height // 2), title, fill="black", font=font, anchor="mm")
    for row, step in enumerate(NOISE_STEPS):
        y = header_height + padding + row * (tile_size + padding) + tile_size // 2
        draw.text((label_width // 2, y), str(step), fill="black", font=font, anchor="mm")

    output_path.parent.mkdir(exist_ok=True)
    canvas.save(output_path)


if __name__ == "__main__":
    model = load_model()
    dataset = make_dataloader(train=False, batch_size=1, class_name="automobile").dataset
    original, _ = dataset[3]
    original = original.unsqueeze(0)
    betas, alphas, alpha_bars = make_noise_schedule()
    rows = []

    print(f"CIFAR-10 test image {dataset.indices[0]} (automobile)")
    print(f"{'Step':>5} {'Noisy MSE':>12} {'Restored MSE':>14}")
    for step in NOISE_STEPS:
        torch.manual_seed(0)
        start = step - 1
        noisy, _ = q_sample(original, torch.tensor([start]), alpha_bars)

        restored = noisy
        for timestep in range(start, -1, -1):
            restored = p_sample(model, restored, timestep, betas, alphas, alpha_bars)

        row = (torch.cat((original, noisy, restored)).clamp(-1.0, 1.0) + 1.0) / 2.0
        rows.append(row)
        noisy_mse = F.mse_loss(row[1], row[0]).item()
        restored_mse = F.mse_loss(row[2], row[0]).item()
        print(f"{step:>5} {noisy_mse:>12.6f} {restored_mse:>14.6f}")

    save_comparison(rows, OUTPUT_PATH)