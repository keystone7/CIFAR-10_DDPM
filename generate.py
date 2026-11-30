import torch
from model import UNet
from train import make_noise_schedule
from pathlib import Path
from torchvision.utils import save_image

def load_model(checkpoint_path="checkpoints/ddpm.pt"):
    model = UNet()
    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.eval()

def p_sample(model, x_t, step, betas, alphas, alpha_bars):
    with torch.inference_mode():
        t = torch.full((x_t.shape[0],), step, dtype=torch.long, device=x_t.device)
        predicted_noise = model(x_t, t)

        alpha_bar = alpha_bars[step]
        pred_x0 = ((x_t - (1.0 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()).clamp(-1.0, 1.0)

        if step == 0:
            return pred_x0

        prev_alpha_bar = alpha_bars[step - 1]
        x0_weight = betas[step] * prev_alpha_bar.sqrt()
        xt_weight = alphas[step].sqrt() * (1.0 - prev_alpha_bar)
        mean = (x0_weight * pred_x0 + xt_weight * x_t) / (1.0 - alpha_bar)
        return mean + betas[step].sqrt() * torch.randn_like(x_t)

if __name__ == "__main__":
    model = load_model()
    x_t = torch.randn(64, 3, 32, 32)
    betas, alphas, alpha_bars = make_noise_schedule()
    for step in reversed(range(len(betas))):
        x_t = p_sample(model, x_t, step, betas, alphas, alpha_bars)

    output_path = Path("outputs") / "sample.png"
    output_path.parent.mkdir(exist_ok=True)
    image = (x_t.clamp(-1.0, 1.0) + 1.0) / 2.0
    save_image(image, output_path)
