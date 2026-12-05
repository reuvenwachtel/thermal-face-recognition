"""
thesis_models.py -- networks and losses for IR -> visible face translation.

Generators
  Pix2PixUNet      : the baseline Pix2Pix generator (8-level U-Net, BatchNorm,
                     dropout in the first 3 decoder stages) -- Isola et al., CVPR 2017.
  HybridTransUNet  : proposed generator. A convolutional U-Net whose two
                     lowest resolutions (32x32 and 16x16) are processed by
                     transformer blocks with GLOBAL self-attention. Convolutions
                     keep fine texture (they have the right inductive bias for a
                     small dataset); attention at low resolution lets every
                     position see the whole face, which is needed to infer
                     visible-only cues (hair/skin/eye colour, eyebrows) from a
                     thermal image. Fits a 4 GB GPU with bf16 autocast, batch 2.

Discriminators
  PatchDiscriminator     : 70x70 PatchGAN (baseline).
  MultiScaleDiscriminator: two spectrally-normalised PatchGANs at full and half
                           resolution that also return intermediate features for
                           the feature-matching loss (pix2pixHD, Wang et al. 2018).

Losses
  hinge adversarial loss, feature matching, L1, LPIPS (Zhang et al. 2018),
  identity loss = 1 - cos(FaceNet(fake), FaceNet(real)) using a frozen
  InceptionResnetV1 pretrained on VGGFace2 (facenet-pytorch).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


# ----------------------------------------------------------------------------
# Baseline: Pix2Pix U-Net (Isola et al., CVPR 2017)
# ----------------------------------------------------------------------------
class Pix2PixUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=3, features=64):
        super().__init__()

        def down(i, o, norm=True):
            layers = [nn.Conv2d(i, o, 4, 2, 1, bias=False)]
            if norm:
                layers.append(nn.BatchNorm2d(o))
            layers.append(nn.LeakyReLU(0.2))
            return nn.Sequential(*layers)

        def up(i, o, dropout=0.0):
            layers = [nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]
            if dropout:
                layers.append(nn.Dropout(dropout))
            return nn.Sequential(*layers)

        f = features
        self.downs = nn.ModuleList([down(in_channels, f, False), down(f, 2 * f), down(2 * f, 4 * f),
                                    down(4 * f, 8 * f), down(8 * f, 8 * f), down(8 * f, 8 * f),
                                    down(8 * f, 8 * f), down(8 * f, 8 * f, False)])
        self.ups = nn.ModuleList([up(8 * f, 8 * f, 0.5), up(16 * f, 8 * f, 0.5), up(16 * f, 8 * f, 0.5),
                                  up(16 * f, 8 * f), up(16 * f, 4 * f), up(8 * f, 2 * f), up(4 * f, f)])
        self.final = nn.Sequential(nn.ConvTranspose2d(2 * f, out_channels, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
        skips = skips[:-1][::-1]
        for i, u in enumerate(self.ups):
            x = u(x) if i == 0 else u(torch.cat([x, skips[i - 1]], 1))
        return self.final(torch.cat([x, skips[-1]], 1))


# ----------------------------------------------------------------------------
# Proposed: Hybrid convolution / transformer U-Net
# ----------------------------------------------------------------------------
def _gn(c):
    return nn.GroupNorm(min(32, c // 4), c)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1),
                                  _gn(c), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1))

    def forward(self, x):
        return x + self.body(x)


class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dimension of a (B, C, H, W) tensor."""
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GDFN(nn.Module):
    """Gated depth-wise-conv feed-forward network (Restormer, Zamir et al. CVPR 2022)."""
    def __init__(self, c, expansion=2.66):
        super().__init__()
        h = int(c * expansion)
        self.proj_in = nn.Conv2d(c, 2 * h, 1)
        self.dw = nn.Conv2d(2 * h, 2 * h, 3, 1, 1, groups=2 * h)
        self.proj_out = nn.Conv2d(h, c, 1)

    def forward(self, x):
        a, b = self.dw(self.proj_in(x)).chunk(2, dim=1)
        return self.proj_out(F.gelu(a) * b)


class GlobalAttention(nn.Module):
    """Multi-head self-attention over ALL spatial positions (used only at <=32x32)."""
    def __init__(self, c, heads):
        super().__init__()
        assert c % heads == 0
        self.h = heads
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(x).reshape(B, 3, self.h, C // self.h, H * W).permute(1, 0, 2, 4, 3)
        y = F.scaled_dot_product_attention(q, k, v)            # (B, h, HW, d)
        y = y.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return self.proj(y)


class TransformerBlock(nn.Module):
    """Conditional positional encoding (depth-wise conv) + pre-norm MHSA + GDFN."""
    def __init__(self, c, heads=8):
        super().__init__()
        self.pos = nn.Conv2d(c, c, 3, 1, 1, groups=c)
        self.n1, self.attn = LayerNorm2d(c), GlobalAttention(c, heads)
        self.n2, self.ffn = LayerNorm2d(c), GDFN(c)

    def forward(self, x):
        x = x + self.pos(x)
        x = x + self.attn(self.n1(x))
        return x + self.ffn(self.n2(x))


class Down(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Conv2d(i, o, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    """Bilinear upsampling + 3x3 conv (avoids the checkerboard artefacts of transposed conv)."""
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Conv2d(i, o, 3, 1, 1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))


class HybridTransUNet(nn.Module):
    """
    256 --res--> 128 --res--> 64 --res--> 32 --res+2xTr--> 16 --4xTr--> (bottleneck)
    and symmetric decoder with U-Net skip connections.
    Default: base=48 -> 27.9 M parameters.
    """
    def __init__(self, in_channels=1, out_channels=3, base=48, heads=8, n_tr32=2, n_tr16=4):
        super().__init__()
        c1, c2, c3, c4 = base, 2 * base, 4 * base, 8 * base      # 48, 96, 192, 384
        self.stem = nn.Conv2d(in_channels, c1, 3, 1, 1)
        self.e1, self.d1 = ResBlock(c1), Down(c1, c2)             # 256 -> 128
        self.e2, self.d2 = ResBlock(c2), Down(c2, c3)             # 128 -> 64
        self.e3, self.d3 = ResBlock(c3), Down(c3, c4)             # 64  -> 32
        self.e4 = nn.Sequential(ResBlock(c4), *[TransformerBlock(c4, heads) for _ in range(n_tr32)])
        self.d4 = Down(c4, c4)                                    # 32  -> 16
        self.mid = nn.Sequential(*[TransformerBlock(c4, heads) for _ in range(n_tr16)])

        self.u4, self.f4 = Up(c4, c4), nn.Conv2d(2 * c4, c4, 1)
        self.r4 = nn.Sequential(ResBlock(c4), *[TransformerBlock(c4, heads) for _ in range(n_tr32)])
        self.u3, self.f3, self.r3 = Up(c4, c3), nn.Conv2d(2 * c3, c3, 1), ResBlock(c3)
        self.u2, self.f2, self.r2 = Up(c3, c2), nn.Conv2d(2 * c2, c2, 1), ResBlock(c2)
        self.u1, self.f1, self.r1 = Up(c2, c1), nn.Conv2d(2 * c1, c1, 1), ResBlock(c1)
        self.out = nn.Sequential(_gn(c1), nn.SiLU(), nn.Conv2d(c1, out_channels, 3, 1, 1), nn.Tanh())

    def forward(self, x):
        s1 = self.e1(self.stem(x))
        s2 = self.e2(self.d1(s1))
        s3 = self.e3(self.d2(s2))
        s4 = self.e4(self.d3(s3))
        y = self.mid(self.d4(s4))
        y = self.r4(self.f4(torch.cat([self.u4(y), s4], 1)))
        y = self.r3(self.f3(torch.cat([self.u3(y), s3], 1)))
        y = self.r2(self.f2(torch.cat([self.u2(y), s2], 1)))
        y = self.r1(self.f1(torch.cat([self.u1(y), s1], 1)))
        return self.out(y)


# ----------------------------------------------------------------------------
# Discriminators
# ----------------------------------------------------------------------------
class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN, outputs logits (no sigmoid -- use BCEWithLogitsLoss)."""
    def __init__(self, in_channels=4, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf, 2 * ndf, 4, 2, 1, bias=False), nn.BatchNorm2d(2 * ndf), nn.LeakyReLU(0.2, True),
            nn.Conv2d(2 * ndf, 4 * ndf, 4, 2, 1, bias=False), nn.BatchNorm2d(4 * ndf), nn.LeakyReLU(0.2, True),
            nn.Conv2d(4 * ndf, 8 * ndf, 4, 1, 1, bias=False), nn.BatchNorm2d(8 * ndf), nn.LeakyReLU(0.2, True),
            nn.Conv2d(8 * ndf, 1, 4, 1, 1))

    def forward(self, cond, img):
        return self.net(torch.cat([cond, img], 1))


class _SNPatch(nn.Module):
    def __init__(self, in_channels, ndf=64, n_layers=3):
        super().__init__()
        layers, c = [], in_channels
        for i in range(n_layers + 1):
            o = ndf * min(2 ** i, 8)
            stride = 2 if i < n_layers else 1
            layers.append(nn.Sequential(spectral_norm(nn.Conv2d(c, o, 4, stride, 1)), nn.LeakyReLU(0.2, True)))
            c = o
        self.layers = nn.ModuleList(layers)
        self.head = spectral_norm(nn.Conv2d(c, 1, 4, 1, 1))

    def forward(self, x):
        feats = []
        for l in self.layers:
            x = l(x)
            feats.append(x)
        return self.head(x), feats


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, in_channels=4, ndf=64, n_scales=2):
        super().__init__()
        self.ds = nn.ModuleList([_SNPatch(in_channels, ndf) for _ in range(n_scales)])

    def forward(self, cond, img):
        x = torch.cat([cond, img], 1)
        outs = []
        for i, d in enumerate(self.ds):
            if i:
                x = F.avg_pool2d(x, 3, 2, 1, count_include_pad=False)
            outs.append(d(x))
        return outs                                               # list of (logits, feats)


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------
def d_hinge(real_outs, fake_outs):
    return sum(F.relu(1 - r[0]).mean() + F.relu(1 + f[0]).mean() for r, f in zip(real_outs, fake_outs)) / len(real_outs)


def g_hinge(fake_outs):
    return sum(-f[0].mean() for f in fake_outs) / len(fake_outs)


def feature_matching(real_outs, fake_outs):
    loss = 0.0
    for (_, rf), (_, ff) in zip(real_outs, fake_outs):
        loss = loss + sum(F.l1_loss(f, r.detach()) for r, f in zip(rf, ff)) / len(rf)
    return loss / len(real_outs)


class LPIPSLoss(nn.Module):
    def __init__(self, net="vgg"):
        super().__init__()
        import lpips
        self.m = lpips.LPIPS(net=net, verbose=False).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)

    def forward(self, x, y):                                      # inputs in [-1, 1]
        return self.m(x.float(), y.float()).mean()


class IdentityLoss(nn.Module):
    """1 - cosine similarity between FaceNet embeddings of generated and real
    visible faces. Network is frozen; gradients flow only into the generator.
    NOTE: evaluation must NOT use this same network (see evaluate.py)."""
    def __init__(self, pretrained="vggface2"):
        super().__init__()
        from facenet_pytorch import InceptionResnetV1
        self.net = InceptionResnetV1(pretrained=pretrained).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def embed(self, x):                                           # x in [-1, 1], RGB
        x = F.interpolate(x.float(), size=(160, 160), mode="bilinear", align_corners=False)
        return F.normalize(self.net(x), dim=1)

    def forward(self, fake, real):
        with torch.no_grad():
            e_real = self.embed(real)
        return (1 - (self.embed(fake) * e_real).sum(1)).mean()


def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


if __name__ == "__main__":
    for G in (Pix2PixUNet(), HybridTransUNet()):
        y = G(torch.randn(2, 1, 256, 256))
        print(type(G).__name__, tuple(y.shape), f"{count_params(G):.1f} M params")
    D = MultiScaleDiscriminator()
    outs = D(torch.randn(2, 1, 256, 256), torch.randn(2, 3, 256, 256))
    print("MultiScaleD", [tuple(o[0].shape) for o in outs], f"{count_params(D):.1f} M params")
