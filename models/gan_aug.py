"""DCGAN-based hard-sample augmentation.

Synthesises additional "fake"-class samples to harden the deepfake classifier
against generator artefacts it has not seen. Small enough to train on CPU for a
sanity run; scale `ngf/ndf` up on a GPU.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class Generator(nn.Module):
    """DCGAN generator.

    `out_res=64` adds one more transposed-conv stage so samples are synthesised at
    the classifier's working resolution. This matters: at `out_res=32` every sample
    has to be bilinearly upsampled to 64 before use, and that resampling removes
    the high-frequency transposed-conv artefacts that make a hard negative useful
    in the first place.
    """

    def __init__(self, z=100, ngf=32, ch=3, out_res=32):
        super().__init__()
        assert out_res in (32, 64), out_res
        blocks = [
            nn.ConvTranspose2d(z, ngf * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 4), nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2), nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf), nn.ReLU(True),
        ]
        if out_res == 64:
            blocks += [nn.ConvTranspose2d(ngf, ngf, 4, 2, 1, bias=False),
                       nn.BatchNorm2d(ngf), nn.ReLU(True)]
        blocks += [nn.ConvTranspose2d(ngf, ch, 4, 2, 1, bias=False), nn.Tanh()]
        self.net = nn.Sequential(*blocks)
        self.out_res = out_res

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, ndf=32, ch=3, in_res=32):
        super().__init__()
        assert in_res in (32, 64), in_res
        blocks = [nn.Conv2d(ch, ndf, 4, 2, 1, bias=False),
                  nn.LeakyReLU(0.2, True)]
        if in_res == 64:
            blocks += [nn.Conv2d(ndf, ndf, 4, 2, 1, bias=False),
                       nn.BatchNorm2d(ndf), nn.LeakyReLU(0.2, True)]
        blocks += [
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 4, 1, 4, 1, 0, bias=False)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x).view(-1)


@torch.no_grad()
def sample_hard(generator, n, z=100, device="cpu", out_size=32):
    generator.eval()
    noise = torch.randn(n, z, 1, 1, device=device)
    imgs = generator(noise)                       # (-1,1), 32x32
    imgs = (imgs + 1) / 2
    if imgs.shape[-1] != out_size:
        imgs = torch.nn.functional.interpolate(imgs, out_size, mode="bilinear",
                                               align_corners=False)
    return imgs.clamp(0, 1)
