"""1D U-Net for sleep-arousal detection, with one prediction per second.

Input : (batch, n_channels, n_samples)  e.g. (1, 12, 9_097_500) at 250 Hz
Output: (batch, n_seconds)              e.g. (1, 36_390) logits, one per second

Architecture
------------
1. Sub-second encoder: conv blocks + max pooling with factors (5, 5, 5, 2),
   whose product is 250, so 250 Hz -> 50 -> 10 -> 2 -> 1 Hz.
   These levels learn the fast patterns (EEG rhythms, EMG bursts).
2. Second-level U-Net: `depth` more levels with pooling factor 2
   (1 Hz -> 1/2 Hz -> ... -> 1/2**depth Hz). This is where long-range context
   is learned. The decoder upsamples back to 1 Hz, with skip connections.
3. Head: a 1x1 convolution gives one logit per second.

The decoder stops at 1 Hz because the labels are per second: there is no need
to go back to 250 Hz.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvolutionalBlock(nn.Module):
    """conv -> BN -> ReLU -> conv -> BN -> ReLU. The length is unchanged."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd so that 'same' padding keeps the length")
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """ConvolutionalBlock then max pooling. Returns (features before pooling, pooled)."""

    def __init__(self, in_channels: int, out_channels: int, pool: int, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = ConvolutionalBlock(in_channels, out_channels, kernel_size)
        self.pool = nn.MaxPool1d(kernel_size=pool, stride=pool)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.conv(x)
        return features, self.pool(features)


class UpBlock(nn.Module):
    """Upsample x2, concatenate the skip connection, then ConvolutionalBlock."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int,
                 scale: int = 2, kernel_size: int = 7) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=scale, mode="nearest")
        self.conv = ConvolutionalBlock(in_channels + skip_channels, out_channels, kernel_size)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)   # stack along the channel axis
        return self.conv(x)


class CNN_arousal_Encoder(nn.Module):
    """Sub-second levels (250 Hz -> 1 Hz), then `depth` second-level levels."""

    def __init__(self, in_channels: int, sub_second_channels: list[int],
                 sub_second_pools: list[int], second_channels: list[int],
                 kernel_size: int = 7) -> None:
        super().__init__()
        if len(sub_second_channels) != len(sub_second_pools):
            raise ValueError("one channel count is needed per sub-second pooling")

        # 1) Sub-second levels: no skip connections (the output is per second).
        self.sub_second = nn.ModuleList()
        c_in = in_channels
        for c_out, pool in zip(sub_second_channels, sub_second_pools):
            self.sub_second.append(DownBlock(c_in, c_out, pool, kernel_size))
            c_in = c_out

        # 2) Second-level levels: their outputs are kept as skip connections.
        self.second_level = nn.ModuleList()
        for c_out in second_channels[:-1]:
            self.second_level.append(DownBlock(c_in, c_out, 2, kernel_size))
            c_in = c_out

        # 3) Bottleneck: the most compressed representation.
        self.bottleneck = ConvolutionalBlock(c_in, second_channels[-1], kernel_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        for block in self.sub_second:
            _, x = block(x)            # 250 Hz -> 50 -> 10 -> 2 -> 1 Hz
        skips = []
        for block in self.second_level:
            skip, x = block(x)         # 1 Hz -> 1/2 -> 1/4 -> ...
            skips.append(skip)
        return self.bottleneck(x), skips


class CNN_arousal(nn.Module):
    """1D U-Net giving one arousal logit per second.

    Args:
        in_channels: number of input signals (12 for your data).
        fs: sampling rate in Hz. Must equal the product of sub_second_pools.
        sub_second_pools: pooling factors going from fs down to 1 Hz.
        sub_second_channels: channel counts of the sub-second levels.
        depth: number of x2 poolings below 1 Hz. One bottleneck position then
            covers 2**depth seconds (128 s for depth=7).
        base_channels: channels at 1 Hz; doubled at each level, capped at max_channels.
        kernel_size: convolution kernel size (odd).
    """

    def __init__(self, in_channels: int = 12, fs: int = 250,
                 sub_second_pools: tuple[int, ...] = (5, 5, 5, 2),
                 sub_second_channels: tuple[int, ...] = (16, 24, 32, 48),
                 depth: int = 7, base_channels: int = 64, max_channels: int = 256,
                 kernel_size: int = 7) -> None:
        super().__init__()
        product = 1
        for p in sub_second_pools:
            product *= p
        if product != fs:
            raise ValueError(f"the product of sub_second_pools ({product}) must equal fs ({fs})")

        self.fs = fs
        self.depth = depth
        # Channels of the second-level levels + bottleneck: 64, 128, 256, 256, ...
        second_channels = [min(base_channels * 2 ** i, max_channels) for i in range(depth + 1)]

        self.encoder = CNN_arousal_Encoder(in_channels, list(sub_second_channels),
                                           list(sub_second_pools), second_channels, kernel_size)

        # Decoder: mirror of the second-level levels, back up to 1 Hz.
        self.decoder = nn.ModuleList()
        c_in = second_channels[-1]
        for skip_c in reversed(second_channels[:-1]):
            self.decoder.append(UpBlock(c_in, skip_c, skip_c, 2, kernel_size))
            c_in = skip_c

        self.head = nn.Conv1d(c_in, 1, kernel_size=1)   # one logit per second

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, channels, n_samples), with n_samples a multiple of fs."""
        batch, _, n_samples = x.shape
        if n_samples % self.fs != 0:
            raise ValueError(f"n_samples ({n_samples}) must be a multiple of fs ({self.fs})")
        n_seconds = n_samples // self.fs

        # Pad with zeros so the number of seconds is divisible by 2**depth,
        # then cut the output back to the real length.
        multiple = 2 ** self.depth
        padded_seconds = -(-n_seconds // multiple) * multiple       # ceiling to a multiple
        if padded_seconds != n_seconds:
            x = F.pad(x, (0, (padded_seconds - n_seconds) * self.fs))

        bottom, skips = self.encoder(x)
        y = bottom
        for up, skip in zip(self.decoder, reversed(skips)):
            y = up(y, skip)
        logits = self.head(y).squeeze(1)            # (batch, padded_seconds)
        return logits[:, :n_seconds]                # (batch, n_seconds)


def masked_bce_loss(logits: torch.Tensor, labels: torch.Tensor,
                    pos_weight: float | None = None) -> torch.Tensor:
    """Binary cross-entropy that ignores labels equal to -1 (unscored seconds and padding).

    logits, labels: (batch, n_seconds); labels in {-1, 0, 1}.
    pos_weight: weight of the arousal class, e.g. (number of 0 labels) / (number of 1 labels)
        on the training nights (~30 here). Without it the network learns to predict
        "no arousal" everywhere, since only ~3 % of the seconds are arousals.
    """
    mask = labels >= 0
    if not mask.any():
        return logits.sum() * 0.0                   # no scored second in this batch
    pw = None if pos_weight is None else torch.as_tensor(pos_weight, dtype=logits.dtype,
                                                         device=logits.device)
    return F.binary_cross_entropy_with_logits(logits[mask], labels[mask].to(logits.dtype),
                                              pos_weight=pw)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = CNN_arousal(in_channels=12, fs=250)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")

    # Short example: 2 crops of 1,000 seconds (not a multiple of 2**7, to test the padding).
    x = torch.randn(2, 12, 1000 * 250)
    labels = torch.randint(-1, 2, (2, 1000))
    logits = model(x)
    loss = masked_bce_loss(logits, labels)
    loss.backward()
    print(f"input {tuple(x.shape)} -> output {tuple(logits.shape)}, loss {loss.item():.4f}")