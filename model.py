import torch
from torch import nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(8, out_channels)
        self.activation = nn.SiLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        return x

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block1 = ConvBlock(channels, channels)
        self.block2 = ConvBlock(channels, channels)
        self.time_proj = nn.Linear(128, channels)

    def forward(self, x, t_emb):
        h = self.block1(x)
        time_features = self.time_proj(t_emb)[:, :, None, None]
        h = self.block2(h + time_features)
        return x + h

class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.res = ResBlock(in_channels)
        self.down = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x, t_emb):
        skip = self.res(x, t_emb)
        return self.down(skip), skip

class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.merge = ConvBlock(in_channels + out_channels, out_channels)
        self.res = ResBlock(out_channels)

    def forward(self, x, skip, t_emb):
        x = self.up(x)
        x = torch.cat((x, skip), dim=1)
        x = self.merge(x)
        return self.res(x, t_emb)

class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)

    def forward(self, x):
        x = self.norm(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return self.to_q(x), self.to_k(x), self.to_v(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvBlock(3, 32)
        self.down = DownBlock(32, 64)
        self.down2 = DownBlock(64, 128)
        self.middle = ResBlock(128)
        self.up2 = UpBlock(128, 64)
        self.up = UpBlock(64, 32)
        self.head = nn.Conv2d(32, 3, kernel_size=1)

    def forward(self, x_t, t):
        t_emb = timestep_embedding(t)
        x_t = self.stem(x_t)
        h, skip32 = self.down(x_t, t_emb)
        h, skip16 = self.down2(h, t_emb)
        h = self.middle(h, t_emb)
        h = self.up2(h, skip16, t_emb)
        h = self.up(h, skip32, t_emb)
        return self.head(h)

def timestep_embedding(t):
    frequencies = torch.logspace(0, -4, steps=64, device=t.device)
    angles = t[:, None] * frequencies[None, :]
    return torch.cat((angles.sin(), angles.cos()), dim=1)

if __name__ == "__main__":
    x_t = torch.randn(3, 3, 32, 32)
    t = torch.tensor([1, 10, 100])
    print(UNet()(x_t, t).shape)
