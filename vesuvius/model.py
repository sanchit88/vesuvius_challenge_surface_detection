import torch
from torch import nn

from .utils import get_device


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1
            ),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        return x


class UpBlock(nn.Module):
    """Upsample x2 with a transposed conv, concatenate the skip connection, then ConvBlock."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels * 2, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNet3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        deep_supervision: bool = True,
    ):

        super().__init__()
        self.deep_supervision = deep_supervision

        # Encoder                                          # resolution
        self.enc1 = ConvBlock(in_channels, 32)  # 1
        self.enc2 = ConvBlock(32, 64, stride=2)  # 1/2
        self.enc3 = ConvBlock(64, 128, stride=2)  # 1/4
        self.enc4 = ConvBlock(128, 256, stride=2)  # 1/8
        self.bottleneck = ConvBlock(256, 320, stride=2)  # 1/16

        # Decoder
        self.dec4 = UpBlock(320, 256)  # 1/8
        self.dec3 = UpBlock(256, 128)  # 1/4
        self.dec2 = UpBlock(128, 64)  # 1/2
        self.dec1 = UpBlock(64, 32)  # 1

        # Output heads
        self.out = nn.Conv3d(32, num_classes, kernel_size=1)
        if deep_supervision:
            self.out2 = nn.Conv3d(64, num_classes, kernel_size=1)  # 1/2
            self.out3 = nn.Conv3d(128, num_classes, kernel_size=1)  # 1/4
            self.out4 = nn.Conv3d(256, num_classes, kernel_size=1)  # 1/8

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        logits = self.out(d1)

        if self.deep_supervision and self.training:
            # full res first, then 1/2, 1/4, 1/8
            return [logits, self.out2(d2), self.out3(d3), self.out4(d4)]
        return logits


if __name__ == "__main__":
    device = get_device()
    print("device:", device)

    model = (
        UNet3D(in_channels=1, num_classes=2, deep_supervision=True).to(device).train()
    )
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    x = torch.randn(2, 1, 64, 64, 64).to(
        device
    )  # (batch, channels, depth, height, width)
    model.eval()
    with torch.no_grad():
        print("output:", model(x).shape)

    print("deep supervision:", [o.shape for o in model(x)])
