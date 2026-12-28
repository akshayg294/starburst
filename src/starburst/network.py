"""The learned detectors: a CNN and a Transformer with the same skeleton.

Both are U-Nets. The image is made smaller step by step, so that each value sees a larger part of
it, and then brought back to full detail with the help of the earlier steps. The two differ only in
the building block, convolutions or attention, which makes the comparison fair.
"""

from functools import partial
from itertools import pairwise

import torch
from torch import Tensor, nn
from torch.nn import functional

from starburst.config import Network

CHANNELS = {"centre": 2, "offset": 2, "direction": 2, "length": 1, "mask": 1}


class ConvBlock(nn.Module):
    """Two convolutions of 3 x 3 pixels with a shortcut around them.

    The block only has to learn what to change in its input, which makes training stable.
    """

    def __init__(self, width: int) -> None:
        """Build a block with ``width`` channels."""
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply the block. The shape (batch, channels, rows, columns) stays the same."""
        return functional.relu(x + self.body(x))


class AttentionBlock(nn.Module):
    """Attention between all pixels of a small square window.

    Attention lets every pixel look at every other one, and its memory grows with the square of the
    number of pixels. A tile of 1024 pixels has 262,144 pixels at half resolution, far too many.
    Inside windows of ``window`` x ``window`` pixels it is cheap. Every second block shifts the
    windows by half their size, so that information can pass from one window to the next. A
    convolution of 3 x 3 pixels at the start tells the block how the pixels are arranged, which
    attention alone ignores.
    """

    def __init__(self, width: int, heads: int, window: int, shift: int) -> None:
        """Build a block with ``width`` channels, split among ``heads``, and the given window and
        shift.
        """
        super().__init__()
        self.heads, self.window, self.shift = heads, window, shift
        self.position = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.attention_norm, self.mlp_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.query_key_value, self.project = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def _attend(self, x: Tensor) -> Tensor:
        """Cut the image into windows, apply attention inside each and join them again."""
        batch, rows, columns, width = x.shape
        size = self.window
        tiles = x.reshape(batch, rows // size, size, columns // size, size, width).transpose(2, 3)
        split = self.query_key_value(tiles).reshape(-1, size**2, 3, self.heads, width // self.heads)
        mixed = functional.scaled_dot_product_attention(*split.permute(2, 0, 3, 1, 4))
        mixed = self.project(mixed.transpose(1, 2).reshape(tiles.shape))
        return mixed.transpose(2, 3).reshape(x.shape)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the block. The image is padded so that whole windows fit, and cut back at the
        end.
        """
        rows, columns = x.shape[-2:]
        x = x + self.position(x)
        x = functional.pad(x, (0, -columns % self.window, 0, -rows % self.window))
        x = x.permute(0, 2, 3, 1)
        shifted = torch.roll(self.attention_norm(x), (-self.shift, -self.shift), (1, 2))
        x = x + torch.roll(self._attend(shifted), (self.shift, self.shift), (1, 2))
        x = x + self.mlp(self.mlp_norm(x))
        return x.permute(0, 3, 1, 2)[..., :rows, :columns]


class Detector(nn.Module):
    """A U-Net that predicts, for each pixel of the image at half size, the maps named in
    ``CHANNELS``.

    * ``centre``: two maps, one for blobs and one for streaks. A peak means that the middle of an
      object of this class is there.
    * ``offset``: where exactly the middle is inside the pixel, in x and y.
    * ``direction``: the direction of a streak as (cos 2a, sin 2a). The factor 2 is needed because
      a streak at 0 and one at 180 degrees are the same.
    * ``length``: the logarithm of the length of a streak.
    * ``mask``: which pixels belong to a streak. It is only used in training, as an extra task that
      gives every pixel of a streak something to learn from.

    The network works at half size because stars are only 2 to 8 pixels wide. At a quarter of the
    size neighbours would merge.
    """

    def __init__(self, cfg: Network, kind: str) -> None:
        """Build the network. ``kind`` is ``cnn`` or ``transformer``.

        The first layer does not lose detail: it turns each square of 2 x 2 pixels into four
        channels. The last line sets the first guess to "nearly nothing is an object". Without it,
        the first steps of the training would be spent on learning just that.
        """
        super().__init__()
        self.cfg, widths = cfg, cfg.widths

        def blocks(width: int, depth: int) -> nn.Sequential:
            """The blocks of one level. A Transformer level has twice as many, in pairs."""
            if kind == "cnn":
                return nn.Sequential(*(ConvBlock(width) for _ in range(depth)))
            build = partial(AttentionBlock, width, width // cfg.head_width, cfg.window)
            return nn.Sequential(*(build(i % 2 * cfg.window // 2) for i in range(2 * depth)))

        steps = list(pairwise(widths))
        self.stem = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(4, widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        self.encoders = nn.ModuleList(map(blocks, widths, cfg.depths))
        self.downs = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in steps)
        self.reductions = nn.ModuleList(nn.Conv2d(b, a, 1) for a, b in steps)
        self.decoders = nn.ModuleList(map(blocks, widths[:-1], cfg.depths))
        self.head = nn.Sequential(
            nn.Conv2d(widths[0], widths[0], 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(widths[0], sum(CHANNELS.values()), 1),
        )
        nn.init.constant_(self.head[-1].bias[:2], cfg.start_logit)

    def forward(self, snr: Tensor) -> Tensor:
        """Predict the maps for a batch of SNR images of shape (batch, 1, rows, columns).

        The SNR spans from 1 to more than 1000. The function asinh keeps faint light as it is and
        compresses bright light like a logarithm. The number of rows and columns must be even.
        """
        x = self.stem(torch.asinh(snr.clamp(*self.cfg.clip) / self.cfg.softening))
        skips = []
        for encode, down in zip(self.encoders, self.downs, strict=False):
            skips.append(encode(x))
            x = down(skips[-1])
        x = self.encoders[-1](x)
        for reduce, decode in zip(self.reductions[::-1], self.decoders[::-1], strict=True):
            skip = skips.pop()
            x = decode(functional.interpolate(reduce(x), skip.shape[-2:]) + skip)
        return self.head(x)


def split_maps(maps: Tensor) -> dict[str, Tensor]:
    """Split the output of the network into a dictionary with one entry per map."""
    parts = maps.split(list(CHANNELS.values()), dim=-3)
    return dict(zip(CHANNELS, parts, strict=True))
