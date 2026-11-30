import torch
from model import UNet
from dataset import make_dataloader
from torch.nn import functional as F
from pathlib import Path
from tqdm import tqdm

def make_noise_schedule(num_steps=1000):
    betas = torch.linspace(1e-4, 0.02, num_steps)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars

def q_sample(x_0, t, alpha_bars):
    alpha_bar_t = alpha_bars[t].view(-1, 1, 1, 1)
    noise = torch.randn_like(x_0)
    x_t = alpha_bar_t.sqrt() * x_0 + (1.0 - alpha_bar_t).sqrt() * noise
    return x_t, noise

def ddpm_loss(model, x_0, alpha_bars):
    t = torch.randint(0, len(alpha_bars), (x_0.shape[0],), device=x_0.device)
    x_t, noise = q_sample(x_0, t, alpha_bars)
    predicted_noise = model(x_t, t)
    return F.mse_loss(predicted_noise, noise)

if __name__ == "__main__":
    num_epochs = 10
    _, _, alpha_bars = make_noise_schedule()
    loader = make_dataloader()
    model = UNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)

    for epoch in range(1, num_epochs + 1):
        total_loss = 0.0
        total_images = 0

        with tqdm(loader, desc=f"Epoch {epoch}/{num_epochs}", unit="batch") as progress:
            for x_0, _ in progress:
                optimizer.zero_grad()
                loss = ddpm_loss(model, x_0, alpha_bars)
                loss.backward()
                optimizer.step()

                batch_loss = loss.item()
                batch_size = x_0.shape[0]
                total_loss += batch_loss * batch_size
                total_images += batch_size
                progress.set_postfix(loss=f"{batch_loss:.4f}", refresh=False)

        mean_loss = total_loss / total_images
        print(f"Epoch {epoch}/{num_epochs} | mean loss={mean_loss:.4f}")

    checkpoint_path = Path("checkpoints/ddpm.pt")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
