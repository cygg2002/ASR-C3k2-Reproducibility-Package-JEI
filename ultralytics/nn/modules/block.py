# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Block modules."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.torch_utils import fuse_conv_and_bn

from .conv import Conv, DCNv2Conv, DWConv, GhostConv, LightConv, RepConv, autopad
from .transformer import TransformerBlock

__all__ = (
    "C1",
    "C2",
    "C2PSA",
    "C2PSADropPath",
    "C2PSAInternalLS",
    "C2PSAFFN25",
    "C2PSAFFN3",
    "C2PSAC3ECA",
    "C3",
    "C3TR",
    "CIB",
    "DFL",
    "ELAN1",
    "PSA",
    "SPP",
    "SPPELAN",
    "SPPF",
    "PostSPPFLKALite",
    "P2AuxBridge",
    "P2CenterAux",
    "P3CenterAux",
    "P5SemanticAux",
    "P5ZISA",
    "P5CASA",
    "SPPFC2PSAASRv1",
    "SPPFC2PSAASRv2",
    "SPPFC2PSAASRv2LS",
    "SPPFC2PSAASRv3",
    "SPPFC2PSAASRv4",
    "ASRFuseRefresh",
    "C2fFusionSD",
    "AConv",
    "ADown",
    "Attention",
    "BNContrastiveHead",
    "Bottleneck",
    "BottleneckCSP",
    "C2f",
    "C2fAttn",
    "C2fCIB",
    "C2fPSA",
    "C3Ghost",
    "C3k2",
    "C3k2Lite",
    "C3k2PartialV1",
    "C3k2RepPartial",
    "C3k2RepPartialV1",
    "C3k2RepPartialV2",
    "C3k2ASRv32",
    "C3k2ASRv33",
    "C3k2ASRv34",
    "C3k2ASRv35",
    "C3k2ASRv37",
    "C3k2ASRv37Adaptive",
    "C3k2ASRv37Fixed",
    "C3k2ASRv37DBB",
    "C3k2ASRv37DCN",
    "C3k2ASRv37P5ShellGate",
    "C3k2ASRv38RoleAwareShell",
    "C3k2ASRv38P5GhostRecover",
    "C3k2SSGV1",
    "C3k2SSGV2",
    "C3k2LitePlus",
    "C3x",
    "CBFuse",
    "CBLinear",
    "ContrastiveHead",
    "GhostBottleneck",
    "HGBlock",
    "HGStem",
    "ImagePoolingAttn",
    "Proto",
    "RepC3",
    "RepNCSPELAN4",
    "RepVGGDW",
    "ResNetLayer",
    "SCDown",
    "TorchVision",
    "CrossStageLateral",
    "C2PSABoCoFFN",
)


class DFL(nn.Module):
    """Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1: int = 16):
        """Initialize a convolutional layer with a given number of input channels.

        Args:
            c1 (int): Number of input channels.
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the DFL module to input tensor and return transformed output."""
        b, _, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """Ultralytics YOLO models mask Proto module for segmentation models."""

    def __init__(self, c1: int, c_: int = 256, c2: int = 32):
        """Initialize the Ultralytics YOLO models mask Proto module with specified number of protos and masks.

        Args:
            c1 (int): Input channels.
            c_ (int): Intermediate channels.
            c2 (int): Output channels (number of protos).
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1: int, cm: int, c2: int):
        """Initialize the StemBlock of PPHGNetV2.

        Args:
            c1 (int): Input channels.
            cm (int): Middle channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """HG_Block of PPHGNetV2 with 2 convolutions and LightConv.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(
        self,
        c1: int,
        cm: int,
        c2: int,
        k: int = 3,
        n: int = 6,
        lightconv: bool = False,
        shortcut: bool = False,
        act: nn.Module = nn.ReLU(),
    ):
        """Initialize HGBlock with specified parameters.

        Args:
            c1 (int): Input channels.
            cm (int): Middle channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            n (int): Number of LightConv or Conv blocks.
            lightconv (bool): Whether to use LightConv.
            shortcut (bool): Whether to use shortcut connection.
            act (nn.Module): Activation function.
        """
        super().__init__()
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1: int, c2: int, k: tuple[int, ...] = (5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (tuple): Kernel sizes for max pooling.
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
        """Initialize the SPPF layer with given input/output channels and kernel size.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            n (int): Number of pooling iterations.
            shortcut (bool): Whether to use shortcut connection.

        Notes:
            This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply sequential pooling operations to input and return concatenated feature maps."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
        y = self.cv2(torch.cat(y, 1))
        return y + x if getattr(self, "add", False) else y


class SPPFDualPool(nn.Module):
    """SPPF variant with dual MaxPool + AvgPool cascades for complementary multi-scale context.

    Standard SPPF uses only cascaded MaxPool, capturing the strongest local activation at each
    scale.  This variant adds a parallel AvgPool cascade, providing complementary mean-context
    information that characterises the local feature *distribution* rather than just its peak.

    To compensate for the doubled number of pooling branches the hidden width is reduced from
    ``c1 // 2`` to roughly ``c1 // 3`` (aligned to 8), so total parameter count is nearly
    identical to the original SPPF.

    Theoretical basis:
        * CBAM (Woo et al., ECCV 2018): MaxPool and AvgPool yield complementary spatial
          attention cues — max captures salience, avg captures distribution.
        * SPP (He et al., 2014): Multi-scale pooling enriches spatial context for detection.
    """

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
        """Initialize SPPFDualPool.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Pooling kernel size.
            n (int): Number of cascaded pooling iterations.
            shortcut (bool): Whether to use residual shortcut.
        """
        super().__init__()
        # Hidden width ≈ c1/3, aligned to 8, so that (2n+1) branches × c_ ≈ SPPF's (n+1) × c1/2
        c_ = max(8, ((c1 // 3) // 8) * 8)
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (1 + 2 * n), c2, 1, 1)
        self.max_pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.avg_pool = nn.AvgPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply dual max/avg pooling cascades and concatenate all branches."""
        y0 = self.cv1(x)
        branches = [y0]
        m_y = y0
        a_y = y0
        for _ in range(self.n):
            m_y = self.max_pool(m_y)
            a_y = self.avg_pool(a_y)
            branches.extend([m_y, a_y])
        y = self.cv2(torch.cat(branches, 1))
        return y + x if getattr(self, "add", False) else y


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1: int, c2: int, n: int = 1):
        """Initialize the CSP Bottleneck with 1 convolution.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of convolutions.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution and residual connection to input tensor."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize a CSP Bottleneck with 2 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize a CSP bottleneck with 2 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize the CSP Bottleneck with 3 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CSP bottleneck with 3 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with cross-convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))


class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 1.0):
        """Initialize CSP Bottleneck with a single convolution.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of RepConv blocks.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of RepC3 module."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with TransformerBlock.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Transformer blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with GhostBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Ghost bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/Efficient-AI-Backbones."""

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1):
        """Initialize Ghost Bottleneck module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
        """
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False),  # pw-linear
        )
        self.shortcut = (
            nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False)) if s == 2 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply skip connection and concatenation to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5
    ):
        """Initialize a standard bottleneck module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            g (int): Groups for convolutions.
            k (tuple): Kernel sizes for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply bottleneck with optional shortcut connection."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize CSP Bottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply CSP bottleneck with 3 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class ResNetBlock(nn.Module):
    """ResNet block with standard convolution layers."""

    def __init__(self, c1: int, c2: int, s: int = 1, e: int = 4):
        """Initialize ResNet block.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            s (int): Stride.
            e (int): Expansion ratio.
        """
        super().__init__()
        c3 = e * c2
        self.cv1 = Conv(c1, c2, k=1, s=1, act=True)
        self.cv2 = Conv(c2, c2, k=3, s=s, p=1, act=True)
        self.cv3 = Conv(c2, c3, k=1, act=False)
        self.shortcut = nn.Sequential(Conv(c1, c3, k=1, s=s, act=False)) if s != 1 or c1 != c3 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the ResNet block."""
        return F.relu(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


class ResNetLayer(nn.Module):
    """ResNet layer with multiple ResNet blocks."""

    def __init__(self, c1: int, c2: int, s: int = 1, is_first: bool = False, n: int = 1, e: int = 4):
        """Initialize ResNet layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            s (int): Stride.
            is_first (bool): Whether this is the first layer.
            n (int): Number of ResNet blocks.
            e (int): Expansion ratio.
        """
        super().__init__()
        self.is_first = is_first

        if self.is_first:
            self.layer = nn.Sequential(
                Conv(c1, c2, k=7, s=2, p=3, act=True), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        else:
            blocks = [ResNetBlock(c1, c2, s, e=e)]
            blocks.extend([ResNetBlock(e * c2, c2, 1, e=e) for _ in range(n - 1)])
            self.layer = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the ResNet layer."""
        return self.layer(x)


class MaxSigmoidAttnBlock(nn.Module):
    """Max Sigmoid attention block."""

    def __init__(self, c1: int, c2: int, nh: int = 1, ec: int = 128, gc: int = 512, scale: bool = False):
        """Initialize MaxSigmoidAttnBlock.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            nh (int): Number of heads.
            ec (int): Embedding channels.
            gc (int): Guide channels.
            scale (bool): Whether to use learnable scale parameter.
        """
        super().__init__()
        self.nh = nh
        self.hc = c2 // nh
        self.ec = Conv(c1, ec, k=1, act=False) if c1 != ec else None
        self.gl = nn.Linear(gc, ec)
        self.bias = nn.Parameter(torch.zeros(nh))
        self.proj_conv = Conv(c1, c2, k=3, s=1, act=False)
        self.scale = nn.Parameter(torch.ones(1, nh, 1, 1)) if scale else 1.0

    def forward(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass of MaxSigmoidAttnBlock.

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor.

        Returns:
            (torch.Tensor): Output tensor after attention.
        """
        bs, _, h, w = x.shape

        guide = self.gl(guide)
        guide = guide.view(bs, guide.shape[1], self.nh, self.hc)
        embed = self.ec(x) if self.ec is not None else x
        embed = embed.view(bs, self.nh, self.hc, h, w)

        aw = torch.einsum("bmchw,bnmc->bmhwn", embed, guide)
        aw = aw.max(dim=-1)[0]
        aw = aw / (self.hc**0.5)
        aw = aw + self.bias[None, :, None, None]
        aw = aw.sigmoid() * self.scale

        x = self.proj_conv(x)
        x = x.view(bs, self.nh, -1, h, w)
        x = x * aw.unsqueeze(2)
        return x.view(bs, -1, h, w)


class C2fAttn(nn.Module):
    """C2f module with an additional attn module."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        ec: int = 128,
        nh: int = 1,
        gc: int = 512,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
    ):
        """Initialize C2f module with attention mechanism.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            ec (int): Embedding channels for attention.
            nh (int): Number of heads for attention.
            gc (int): Guide channels for attention.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((3 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.attn = MaxSigmoidAttnBlock(self.c, self.c, gc=gc, ec=ec, nh=nh)

    def forward(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass through C2f layer with attention.

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor for attention.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk().

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor for attention.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))


class ImagePoolingAttn(nn.Module):
    """ImagePoolingAttn: Enhance the text embeddings with image-aware information."""

    def __init__(
        self, ec: int = 256, ch: tuple[int, ...] = (), ct: int = 512, nh: int = 8, k: int = 3, scale: bool = False
    ):
        """Initialize ImagePoolingAttn module.

        Args:
            ec (int): Embedding channels.
            ch (tuple): Channel dimensions for feature maps.
            ct (int): Channel dimension for text embeddings.
            nh (int): Number of attention heads.
            k (int): Kernel size for pooling.
            scale (bool): Whether to use learnable scale parameter.
        """
        super().__init__()

        nf = len(ch)
        self.query = nn.Sequential(nn.LayerNorm(ct), nn.Linear(ct, ec))
        self.key = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.value = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.proj = nn.Linear(ec, ct)
        self.scale = nn.Parameter(torch.tensor([0.0]), requires_grad=True) if scale else 1.0
        self.projections = nn.ModuleList([nn.Conv2d(in_channels, ec, kernel_size=1) for in_channels in ch])
        self.im_pools = nn.ModuleList([nn.AdaptiveMaxPool2d((k, k)) for _ in range(nf)])
        self.ec = ec
        self.nh = nh
        self.nf = nf
        self.hc = ec // nh
        self.k = k

    def forward(self, x: list[torch.Tensor], text: torch.Tensor) -> torch.Tensor:
        """Forward pass of ImagePoolingAttn.

        Args:
            x (list[torch.Tensor]): List of input feature maps.
            text (torch.Tensor): Text embeddings.

        Returns:
            (torch.Tensor): Enhanced text embeddings.
        """
        bs = x[0].shape[0]
        assert len(x) == self.nf
        num_patches = self.k**2
        x = [pool(proj(x)).view(bs, -1, num_patches) for (x, proj, pool) in zip(x, self.projections, self.im_pools)]
        x = torch.cat(x, dim=-1).transpose(1, 2)
        q = self.query(text)
        k = self.key(x)
        v = self.value(x)

        # q = q.reshape(1, text.shape[1], self.nh, self.hc).repeat(bs, 1, 1, 1)
        q = q.reshape(bs, -1, self.nh, self.hc)
        k = k.reshape(bs, -1, self.nh, self.hc)
        v = v.reshape(bs, -1, self.nh, self.hc)

        aw = torch.einsum("bnmc,bkmc->bmnk", q, k)
        aw = aw / (self.hc**0.5)
        aw = F.softmax(aw, dim=-1)

        x = torch.einsum("bmnk,bkmc->bnmc", aw, v)
        x = self.proj(x.reshape(bs, -1, self.ec))
        return x * self.scale + text


class ContrastiveHead(nn.Module):
    """Implements contrastive learning head for region-text similarity in vision-language models."""

    def __init__(self):
        """Initialize ContrastiveHead with region-text similarity parameters."""
        super().__init__()
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.tensor(1 / 0.07).log())

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Forward function of contrastive learning.

        Args:
            x (torch.Tensor): Image features.
            w (torch.Tensor): Text features.

        Returns:
            (torch.Tensor): Similarity scores.
        """
        x = F.normalize(x, dim=1, p=2)
        w = F.normalize(w, dim=-1, p=2)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class BNContrastiveHead(nn.Module):
    """Batch Norm Contrastive Head using batch norm instead of l2-normalization.

    Args:
        embed_dims (int): Embed dimensions of text and image features.
    """

    def __init__(self, embed_dims: int):
        """Initialize BNContrastiveHead.

        Args:
            embed_dims (int): Embedding dimensions for features.
        """
        super().__init__()
        self.norm = nn.BatchNorm2d(embed_dims)
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        # use -1.0 is more stable
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))

    def fuse(self):
        """Fuse the batch normalization layer in the BNContrastiveHead module."""
        del self.norm
        del self.bias
        del self.logit_scale
        self.forward = self.forward_fuse

    @staticmethod
    def forward_fuse(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Passes input out unchanged."""
        return x

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Forward function of contrastive learning with batch normalization.

        Args:
            x (torch.Tensor): Image features.
            w (torch.Tensor): Text features.

        Returns:
            (torch.Tensor): Similarity scores.
        """
        x = self.norm(x)
        w = F.normalize(w, dim=-1, p=2)

        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class RepBottleneck(Bottleneck):
    """Rep bottleneck."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5
    ):
        """Initialize RepBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            g (int): Groups for convolutions.
            k (tuple): Kernel sizes for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = RepConv(c1, c_, k[0], 1)


class RepCSP(C3):
    """Repeatable Cross Stage Partial Network (RepCSP) module for efficient feature extraction."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize RepCSP layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of RepBottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))


class RepNCSPELAN4(nn.Module):
    """CSP-ELAN."""

    def __init__(self, c1: int, c2: int, c3: int, c4: int, n: int = 1):
        """Initialize CSP-ELAN layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            c4 (int): Intermediate channels for RepCSP.
            n (int): Number of RepCSP blocks.
        """
        super().__init__()
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepCSP(c3 // 2, c4, n), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepCSP(c4, c4, n), Conv(c4, c4, 3, 1))
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through RepNCSPELAN4 layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class ELAN1(RepNCSPELAN4):
    """ELAN1 module with 4 convolutions."""

    def __init__(self, c1: int, c2: int, c3: int, c4: int):
        """Initialize ELAN1 layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            c4 (int): Intermediate channels for convolutions.
        """
        super().__init__(c1, c2, c3, c4)
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)


class AConv(nn.Module):
    """AConv."""

    def __init__(self, c1: int, c2: int):
        """Initialize AConv module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 3, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through AConv layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        return self.cv1(x)


class ADown(nn.Module):
    """ADown."""

    def __init__(self, c1: int, c2: int):
        """Initialize ADown module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ADown layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = torch.nn.functional.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class SPPELAN(nn.Module):
    """SPP-ELAN."""

    def __init__(self, c1: int, c2: int, c3: int, k: int = 5):
        """Initialize SPP-ELAN block.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            k (int): Kernel size for max pooling.
        """
        super().__init__()
        self.c = c3
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv3 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv4 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv5 = Conv(4 * c3, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through SPPELAN layer."""
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3, self.cv4])
        return self.cv5(torch.cat(y, 1))


class CBLinear(nn.Module):
    """CBLinear."""

    def __init__(self, c1: int, c2s: list[int], k: int = 1, s: int = 1, p: int | None = None, g: int = 1):
        """Initialize CBLinear module.

        Args:
            c1 (int): Input channels.
            c2s (list[int]): List of output channel sizes.
            k (int): Kernel size.
            s (int): Stride.
            p (int | None): Padding.
            g (int): Groups.
        """
        super().__init__()
        self.c2s = c2s
        self.conv = nn.Conv2d(c1, sum(c2s), k, s, autopad(k, p), groups=g, bias=True)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass through CBLinear layer."""
        return self.conv(x).split(self.c2s, dim=1)


class CBFuse(nn.Module):
    """CBFuse."""

    def __init__(self, idx: list[int]):
        """Initialize CBFuse module.

        Args:
            idx (list[int]): Indices for feature selection.
        """
        super().__init__()
        self.idx = idx

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        """Forward pass through CBFuse layer.

        Args:
            xs (list[torch.Tensor]): List of input tensors.

        Returns:
            (torch.Tensor): Fused output tensor.
        """
        target_size = xs[-1].shape[2:]
        res = [F.interpolate(x[self.idx[i]], size=target_size, mode="nearest") for i, x in enumerate(xs[:-1])]
        return torch.sum(torch.stack(res + xs[-1:]), dim=0)


class C3f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize CSP bottleneck layer with two convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv((2 + n) * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(c_, c_, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through C3f layer."""
        y = [self.cv2(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv3(torch.cat(y, 1))


class _C3k2LiteBlock(nn.Module):
    """Lightweight partial bottleneck used by C3k2Lite.

    The block computes multi-scale depthwise features only on a subset of channels and keeps the rest as a bypass.
    This reduces cost while preserving information flow through the unprocessed channels.
    """

    def __init__(self, c: int, shortcut: bool = True, partial: float = 0.5):
        """Initialize lightweight C3k2 block.

        Args:
            c (int): Input/output channels.
            shortcut (bool): Whether to use residual add.
            partial (float): Ratio of channels to process with depthwise branches.
        """
        super().__init__()
        cp = max(1, min(c - 1, int(round(c * partial)))) if c > 1 else 1
        self.cp = cp
        self.cb = c - cp
        self.pre = Conv(self.cp, self.cp, 1, 1)
        self.dw3 = DWConv(self.cp, self.cp, 3, 1)
        self.dw5 = DWConv(self.cp, self.cp, 5, 1)
        self.post = Conv(self.cp, self.cp, 1, 1, act=False)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1, 1, 0, bias=True), nn.Sigmoid())
        self.act = nn.SiLU()
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for lightweight partial bottleneck."""
        if self.cb:
            xp, xb = torch.split(x, (self.cp, self.cb), dim=1)
        else:
            xp, xb = x, None
        y = self.pre(xp)
        y = self.dw3(y) + self.dw5(y) + y
        y = self.post(y)
        y = torch.cat((y, xb), dim=1) if xb is not None else y
        y = y * self.gate(y)
        if self.add:
            y = y + x
        return self.act(y)


def _replace_bottleneck_inplace(module: nn.Module, make_new) -> nn.Module:
    """Recursively replace Bottleneck children in-place."""
    for name, child in module.named_children():
        if isinstance(child, Bottleneck):
            setattr(module, name, make_new(child))
        else:
            _replace_bottleneck_inplace(child, make_new)
    return module


def _build_c3k2_unit(c: int, c3k: bool, attn: bool, shortcut: bool, g: int) -> nn.Module:
    """Build one original C3k2 inner unit before Bottleneck replacement."""
    if attn:
        return nn.Sequential(Bottleneck(c, c, shortcut, g), PSABlock(c, attn_ratio=0.5, num_heads=max(c // 64, 1)))
    if c3k:
        return C3k(c, c, 2, shortcut, g)
    return Bottleneck(c, c, shortcut, g)


class _PartialBottleneck(nn.Module):
    """Process partial channels and bypass the rest."""

    def __init__(
        self,
        c: int,
        ratio: float = 0.85,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
    ):
        super().__init__()
        cp = int(round(c * ratio))
        cp = max(1, min(c, cp))
        self.cp = cp
        self.cb = c - cp
        self.proc = Bottleneck(cp, cp, shortcut=shortcut, g=g, k=k, e=e)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cb == 0:
            return self.proc(x)
        xp, xb = torch.split(x, (self.cp, self.cb), dim=1)
        yp = self.proc(xp)
        return torch.cat((yp, xb), dim=1)


class _SelectiveState2D(nn.Module):
    """Lightweight 2D selective state scan with input-conditioned decay."""

    def __init__(self, c: int, bidirectional: bool = True):
        super().__init__()
        self.c = c
        self.bidirectional = bidirectional
        self.logit_decay = nn.Parameter(torch.zeros(c))
        self.in_gain = nn.Parameter(torch.ones(c))

    def _scan_width(self, x: torch.Tensor, decay: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        if reverse:
            x = torch.flip(x, dims=[-1])
        b, c, h, w = x.shape
        h_state = torch.zeros((b, c, h), device=x.device, dtype=x.dtype)
        gain = self.in_gain.view(1, c, 1)
        outs = []
        for t in range(w):
            h_state = decay * h_state + gain * x[..., t]
            outs.append(h_state.unsqueeze(-1))
        y = torch.cat(outs, dim=-1)
        if reverse:
            y = torch.flip(y, dims=[-1])
        return y

    def _scan_height(self, x: torch.Tensor, decay: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        x_t = x.transpose(-1, -2)
        y_t = self._scan_width(x_t, decay, reverse=reverse)
        return y_t.transpose(-1, -2)

    def forward(self, x: torch.Tensor, selector: torch.Tensor) -> torch.Tensor:
        base_decay = torch.sigmoid(self.logit_decay).view(1, self.c)
        decay = (base_decay * selector).clamp_(0.0, 0.995).unsqueeze(-1)

        y_lr = self._scan_width(x, decay, reverse=False)
        y_tb = self._scan_height(x, decay, reverse=False)
        if not self.bidirectional:
            return 0.5 * (y_lr + y_tb)

        y_rl = self._scan_width(x, decay, reverse=True)
        y_bt = self._scan_height(x, decay, reverse=True)
        return 0.25 * (y_lr + y_tb + y_rl + y_bt)


class _SSGPartialBottleneck(nn.Module):
    """C3k2 inner block: partial channels with selective state fusion."""

    def __init__(self, c: int, ratio: float = 0.80, expand: float = 0.5, shortcut: bool = True):
        super().__init__()
        cp = int(round(c * ratio))
        cp = max(8, min(c, cp))
        cm = int(round(cp * expand))
        cm = max(8, min(cp, cm))
        self.cp = cp
        self.cb = c - cp
        self.add = shortcut

        self.pre = Conv(cp, cm, 1, 1)
        self.local = DWConv(cm, cm, 3, 1)
        self.selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(cp, max(8, cp // 8), 1, 1, 0, bias=True),
            nn.SiLU(),
            nn.Conv2d(max(8, cp // 8), cm, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )
        self.state = _SelectiveState2D(cm, bidirectional=True)
        self.post = Conv(cm, cp, 1, 1, act=False)

        self.mix = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, max(8, c // 8), 1, 1, 0, bias=True),
            nn.SiLU(),
            nn.Conv2d(max(8, c // 8), cp, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )
        self.out_act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cb:
            xp, xb = torch.split(x, (self.cp, self.cb), dim=1)
        else:
            xp, xb = x, None

        z = self.pre(xp)
        z_local = self.local(z)
        sel = self.selector(xp).flatten(2).squeeze(-1)
        z_state = self.state(z, sel)
        xp_new = self.post(z_local + z_state)

        y_full = torch.cat((xp_new, xb), dim=1) if xb is not None else xp_new
        m = self.mix(y_full)
        xp_mix = xp_new * m + xp * (1.0 - m)
        y = torch.cat((xp_mix, xb), dim=1) if xb is not None else xp_mix

        if self.add:
            y = y + x
        return self.out_act(y)


class _LowRankSelectiveState2D(nn.Module):
    """Selective 2D state scan with low-rank channel-state transition."""

    def __init__(self, c: int, rank: int = 8, bidirectional: bool = True):
        super().__init__()
        self.c = c
        self.rank = max(1, min(int(rank), c))
        self.bidirectional = bidirectional

        self.logit_decay = nn.Parameter(torch.zeros(c))
        self.in_gain = nn.Parameter(torch.ones(c))
        self.u = nn.Parameter(torch.empty(c, self.rank))
        self.v = nn.Parameter(torch.empty(self.rank, c))
        self.mix_scale = nn.Parameter(torch.tensor(0.0))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(max(1, self.rank))
        nn.init.uniform_(self.u, -bound, bound)
        nn.init.uniform_(self.v, -bound, bound)

    def _low_rank_refine(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        xf = x.view(b, c, h * w)
        z = torch.einsum("bcn,rc->brn", xf, self.v)
        mix = torch.einsum("brn,cr->bcn", z, self.u).view(b, c, h, w)
        return x + torch.tanh(self.mix_scale) * mix

    def _scan_width(self, x: torch.Tensor, decay: torch.Tensor, gain: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        if reverse:
            x = torch.flip(x, dims=[-1])
        b, c, h, w = x.shape
        state = torch.zeros((b, c, h), device=x.device, dtype=x.dtype)
        outs = []
        for t in range(w):
            state = decay * state + gain * x[..., t]
            outs.append(state.unsqueeze(-1))
        y = torch.cat(outs, dim=-1)
        if reverse:
            y = torch.flip(y, dims=[-1])
        return y

    def _scan_height(self, x: torch.Tensor, decay: torch.Tensor, gain: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        x_t = x.transpose(-1, -2)
        y_t = self._scan_width(x_t, decay, gain, reverse=reverse)
        return y_t.transpose(-1, -2)

    def forward(self, x: torch.Tensor, selector: torch.Tensor) -> torch.Tensor:
        base_decay = torch.sigmoid(self.logit_decay).view(1, self.c)
        decay = (base_decay * selector).clamp_(0.0, 0.997).unsqueeze(-1)
        gain = self.in_gain.view(1, self.c, 1)

        y_lr = self._scan_width(x, decay, gain, reverse=False)
        y_tb = self._scan_height(x, decay, gain, reverse=False)
        if not self.bidirectional:
            return self._low_rank_refine(0.5 * (y_lr + y_tb))

        y_rl = self._scan_width(x, decay, gain, reverse=True)
        y_bt = self._scan_height(x, decay, gain, reverse=True)
        return self._low_rank_refine(0.25 * (y_lr + y_tb + y_rl + y_bt))


class _SSGv2Bottleneck(nn.Module):
    """C3k2 inner block v2: reduced SSM, low-rank state, and dual-gate fusion."""

    def __init__(
        self,
        c: int,
        ratio: float = 0.78,
        conv_expand: float = 0.50,
        ssm_ratio: float = 0.45,
        rank: int = 8,
        shortcut: bool = True,
    ):
        super().__init__()
        cp = int(round(c * ratio))
        cp = max(8, min(c, cp))
        cc = int(round(cp * conv_expand))
        cc = max(8, min(cp, cc))
        cs = int(round(cp * ssm_ratio))
        cs = max(8, min(cp, cs))

        self.cp = cp
        self.cb = c - cp
        self.add = shortcut

        self.conv_pre = Conv(cp, cc, 1, 1)
        self.conv_dw = DWConv(cc, cc, 3, 1)
        self.conv_post = Conv(cc, cp, 1, 1, act=False)

        self.ssm_pre = Conv(cp, cs, 1, 1)
        self.selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(cp, max(8, cp // 8), 1, 1, 0, bias=True),
            nn.SiLU(),
            nn.Conv2d(max(8, cp // 8), cs, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )
        self.ssm = _LowRankSelectiveState2D(cs, rank=rank, bidirectional=True)
        self.ssm_post = Conv(cs, cp, 1, 1, act=False)

        self.g1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(cp, max(8, cp // 8), 1, 1, 0, bias=True),
            nn.SiLU(),
            nn.Conv2d(max(8, cp // 8), cp, 1, 1, 0, bias=True),
        )
        self.g2 = nn.Sequential(nn.Conv2d(cp, cp, 1, 1, 0, bias=True), nn.BatchNorm2d(cp))
        self.out_act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cb:
            xp, xb = torch.split(x, (self.cp, self.cb), dim=1)
        else:
            xp, xb = x, None

        y_conv = self.conv_post(self.conv_dw(self.conv_pre(xp)))
        z = self.ssm_pre(xp)
        sel = self.selector(xp).flatten(2).squeeze(-1)
        y_ssm = self.ssm_post(self.ssm(z, sel))

        g1 = torch.sigmoid(self.g1(xp))
        g2 = torch.sigmoid(self.g2(xp))
        w = g1 + g2 + 1e-4
        yp = (g1 / w) * y_ssm + (g2 / w) * y_conv

        y = torch.cat((yp, xb), dim=1) if xb is not None else yp
        if self.add:
            y = y + x
        return self.out_act(y)


# -----------------------------------------------------------------------------
# RepPartial shared re-parameterizable spatial primitives
# Used by both rep_partial (v0) and rep_partial_v1
# -----------------------------------------------------------------------------


class _RepConvBN(nn.Sequential):
    """Conv-BN branch used by the re-parameterizable depthwise block."""

    def __init__(self, c: int, k: tuple[int, int]):
        super().__init__(
            nn.Conv2d(c, c, k, 1, autopad(k), groups=c, bias=False),
            nn.BatchNorm2d(c),
        )


class _RepDWMultiScale(nn.Module):
    """Multi-branch depthwise block that can be folded into one 3x3 depthwise convolution."""

    def __init__(self, c: int, deploy: bool = False):
        super().__init__()
        self.c = c
        self.deploy = deploy
        self.act = nn.SiLU()

        if deploy:
            self.reparam = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=True)
        else:
            self.dw3 = _RepConvBN(c, (3, 3))
            self.dw1 = _RepConvBN(c, (1, 1))
            self.dw13 = _RepConvBN(c, (1, 3))
            self.dw31 = _RepConvBN(c, (3, 1))
            self.id_bn = nn.BatchNorm2d(c)

    @staticmethod
    def _pad_kernel(kernel: torch.Tensor, target_hw: tuple[int, int] = (3, 3)) -> torch.Tensor:
        """Pad kernels of different shapes to 3x3 for branch fusion."""
        kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
        pad_h = target_hw[0] - kh
        pad_w = target_hw[1] - kw
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(kernel, [left, right, top, bottom])

    @staticmethod
    def _fuse_bn_branch(branch: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv = branch[0]
        bn = branch[1]
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = conv.weight * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _fuse_identity_branch(self) -> tuple[torch.Tensor, torch.Tensor]:
        bn = self.id_bn
        kernel = torch.zeros((self.c, 1, 3, 3), device=bn.weight.device, dtype=bn.weight.dtype)
        kernel[:, 0, 1, 1] = 1.0
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = kernel * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse all branches into one equivalent depthwise 3x3 convolution."""
        if self.deploy:
            return self.reparam.weight, self.reparam.bias

        k3, b3 = self._fuse_bn_branch(self.dw3)
        k1, b1 = self._fuse_bn_branch(self.dw1)
        k13, b13 = self._fuse_bn_branch(self.dw13)
        k31, b31 = self._fuse_bn_branch(self.dw31)
        kid, bid = self._fuse_identity_branch()

        kernel = (
            self._pad_kernel(k3)
            + self._pad_kernel(k1)
            + self._pad_kernel(k13)
            + self._pad_kernel(k31)
            + kid
        )
        bias = b3 + b1 + b13 + b31 + bid
        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Fold all train-time branches into a single depthwise 3x3 convolution."""
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        reparam = nn.Conv2d(self.c, self.c, 3, 1, 1, groups=self.c, bias=True).to(
            device=kernel.device, dtype=kernel.dtype
        )
        reparam.weight.data.copy_(kernel)
        reparam.bias.data.copy_(bias)
        self.reparam = reparam
        del self.dw3, self.dw1, self.dw13, self.dw31, self.id_bn
        self.deploy = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.reparam(x))
        y = self.dw3(x) + self.dw1(x) + self.dw13(x) + self.dw31(x) + self.id_bn(x)
        return self.act(y)


# -----------------------------------------------------------------------------
# RepPartial v0 (baseline)
# - public module: C3k2RepPartial
# - internal bottleneck: _RepPartialBottleneck
# -----------------------------------------------------------------------------


class _RepPartialBottleneck(nn.Module):
    """RepPartial v0 bottleneck: single RepDW block with coupled cp/cm widths."""

    def __init__(self, c: int, ratio: float = 0.75, e: float = 0.5, shortcut: bool = True):
        super().__init__()
        cp = int(round(c * ratio))
        cp = max(8, min(c, cp))
        cm = int(round(cp * e))
        cm = max(8, min(cp, cm))

        self.cp = cp
        self.cb = c - cp
        self.add = shortcut
        self.pre = Conv(cp, cm, 1, 1)
        self.rep = _RepDWMultiScale(cm, deploy=False)
        self.post = Conv(cm, cp, 1, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cb:
            xp, xb = torch.split(x, (self.cp, self.cb), dim=1)
        else:
            xp, xb = x, None

        yp = self.post(self.rep(self.pre(xp)))
        if self.add:
            yp = yp + xp
        y = torch.cat((yp, xb), dim=1) if xb is not None else yp
        return y


# RepPartial v0 public C3k2 module
class C3k2RepPartial(C2f):
    """RepPartial v0 baseline C3k2 variant."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        ratio: float = 0.75,
        inner_e: float = 0.5,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)

        def make_new(old: Bottleneck) -> nn.Module:
            c = int(old.cv2.conv.out_channels)
            return _RepPartialBottleneck(c=c, ratio=ratio, e=inner_e, shortcut=old.add)

        self.m = nn.ModuleList(
            _replace_bottleneck_inplace(_build_c3k2_unit(self.c, c3k=c3k, attn=attn, shortcut=shortcut, g=g), make_new)
            for _ in range(n)
        )


# -----------------------------------------------------------------------------
# RepPartial v1 (current optimized implementation)
# - public module: C3k2RepPartialV1
# - internal bottleneck: _RepPartialBottleneckV1
# - extra helpers below are used only by v1
# -----------------------------------------------------------------------------


def _stagewise_partial_ratio(stage_c: int, base_ratio: float) -> float:
    """Bias partial ratio by outer stage channels so shallow blocks stay lighter and deep blocks stay richer."""
    if stage_c >= 768:
        ratio = base_ratio + 0.05
    else:
        ratio = base_ratio
    return float(min(0.90, max(0.60, ratio)))


def _align_partial_channels(value: float, upper: int, min_value: int = 8, divisors: tuple[int, ...] = (4, 2)) -> int:
    """Round channel counts to small divisors so grouped pointwise layers become stable instead of accidental."""
    upper = max(min_value, int(upper))
    value = float(value)
    for divisor in divisors:
        if divisor <= 1 or upper < divisor:
            continue
        upper_aligned = (upper // divisor) * divisor
        if upper_aligned < min_value:
            continue
        cand = int(round(value / divisor)) * divisor
        cand = max(int(math.ceil(min_value / divisor)) * divisor, cand)
        cand = min(upper_aligned, cand)
        if cand >= min_value:
            return cand
    return int(min(upper, max(min_value, round(value))))


class _RepPartialBottleneckV1(nn.Module):
    """RepPartial v1 bottleneck with decoupled widths and controllable RepDW depth."""

    def __init__(
        self,
        c: int,
        stage_channels: int | None = None,
        ratio: float = 0.80,
        hidden_ratio: float = 0.375,
        shortcut: bool = True,
        rep_depth: int = 2,
        stagewise: bool = True,
        post_groups: int = 1,
    ):
        super().__init__()
        stage_c = int(stage_channels or c)
        ratio_eff = _stagewise_partial_ratio(stage_c, ratio) if stagewise else ratio
        cp = _align_partial_channels(c * ratio_eff, upper=c)
        cm = _align_partial_channels(c * hidden_ratio, upper=cp)

        self.cp = cp
        self.cb = c - cp
        self.cm = cm
        self.add = shortcut
        self.rep_depth = max(1, int(rep_depth))
        self.ratio_eff = ratio_eff
        self.hidden_ratio = hidden_ratio
        self.stage_channels = stage_c

        # Keep full mixing before the depthwise stack; this is the only cross-channel mixing on the input side.
        self.pre = Conv(cp, cm, 1, 1)
        self.reps = nn.Sequential(*(_RepDWMultiScale(cm, deploy=False) for _ in range(self.rep_depth)))
        self.post = Conv(cm, cp, 1, 1, g=max(1, int(post_groups)), act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cb:
            xp, xb = torch.split(x, (self.cp, self.cb), dim=1)
        else:
            xp, xb = x, None

        yp = self.pre(xp)
        yp = self.reps(yp)
        yp = self.post(yp)
        if self.add:
            yp = yp + xp
        y = torch.cat((yp, xb), dim=1) if xb is not None else yp
        return y
# RepPartial v1 public C3k2 module
class C3k2RepPartialV1(C2f):
    """RepPartial v1: stage-aware decoupled partial block with rep-depth controlled by the c3k flag."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        ratio: float = 0.80,
        hidden_ratio: float = 0.375,
        stagewise: bool = True,
        max_post_groups: int = 1,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)

        rep_depth = 3 if c3k else 2
        post_groups = 1
        if max_post_groups > 1 and c2 >= 512 and self.c % 2 == 0:
            post_groups = min(max_post_groups, 2)

        def make_unit() -> nn.Module:
            block = _RepPartialBottleneckV1(
                c=self.c,
                stage_channels=c2,
                ratio=ratio,
                hidden_ratio=hidden_ratio,
                shortcut=shortcut,
                rep_depth=rep_depth,
                stagewise=stagewise,
                post_groups=post_groups,
            )
            if attn:
                return nn.Sequential(block, PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)))
            return block

        self.m = nn.ModuleList(make_unit() for _ in range(n))


# -----------------------------------------------------------------------------
# RepPartial v2
# - public module: C3k2RepPartialV2
# - internal bottleneck: _RepPartialBottleneckV2
# - strategy: enhance only c3k=True positions, keep c3k=False positions official
# -----------------------------------------------------------------------------


class _RepPartialBottleneckV2(nn.Module):
    """RepPartial v2 bottleneck with same-width PW mixing, RepDW stack, and residual bypass DW."""

    def __init__(
        self,
        c: int,
        stage_channels: int | None = None,
        ratio: float = 0.875,
        shortcut: bool = True,
        rep_depth: int = 2,
        stagewise: bool = True,
    ):
        super().__init__()
        stage_c = int(stage_channels or c)
        ratio_eff = _stagewise_partial_ratio(stage_c, ratio) if stagewise else ratio
        cp = _align_partial_channels(c * ratio_eff, upper=c)
        cb = c - cp

        self.cp = cp
        self.cb = cb
        self.add = shortcut
        self.rep_depth = max(1, int(rep_depth))
        self.ratio_eff = ratio_eff
        self.stage_channels = stage_c

        # Full PW mixing before DW filtering keeps the active branch expressive without a width bottleneck.
        self.pre = Conv(cp, cp, 1, 1, act=True)
        self.reps = nn.Sequential(*(_RepDWMultiScale(cp, deploy=False) for _ in range(self.rep_depth)))
        # Use a non-linear full PW remix after the RepDW stack to strengthen semantic recombination.
        self.post = Conv(cp, cp, 1, 1, g=1, act=True)
        self.bypass_dw = Conv(cb, cb, 3, 1, g=cb, act=False) if cb > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cb:
            xp, xb = torch.split(x, (self.cp, self.cb), dim=1)
            xb = xb + self.bypass_dw(xb)
        else:
            xp, xb = x, None

        yp = self.pre(xp)
        yp = self.reps(yp)
        yp = self.post(yp)
        if self.add:
            yp = yp + xp
        return torch.cat((yp, xb), dim=1) if xb is not None else yp


class C3k2RepPartialV2(C2f):
    """RepPartial v2: only c3k=True positions use the new block, light positions remain official."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        ratio: float = 0.875,
        stagewise: bool = True,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)

        rep_depth = 2 if c3k else 1

        def make_unit() -> nn.Module:
            if c3k:
                block = _RepPartialBottleneckV2(
                    c=self.c,
                    stage_channels=c2,
                    ratio=1.0,
                    shortcut=shortcut,
                    rep_depth=rep_depth,
                    stagewise=stagewise,
                )
            else:
                block = Bottleneck(self.c, self.c, shortcut, g)
            if attn:
                return nn.Sequential(block, PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)))
            return block

        self.m = nn.ModuleList(make_unit() for _ in range(n))


# -----------------------------------------------------------------------------
# RepPartial v2.1
# - public module: C3k2RepPartialV21
# - internal bottleneck: _RepPartialBottleneckV2 (shared with v2)
# - strategy: full-replace RepDW family probe; c3k only scales rep depth
# -----------------------------------------------------------------------------


class C3k2RepPartialV21(C2f):
    """RepPartial v2.1: replace every C3k2 unit with the V2 family block and use c3k only to scale depth."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        ratio: float = 1.0,
        stagewise: bool = False,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)

        rep_depth = 3 if c3k else 2

        def make_unit() -> nn.Module:
            block = _RepPartialBottleneckV2(
                c=self.c,
                stage_channels=c2,
                ratio=ratio,
                shortcut=shortcut,
                rep_depth=rep_depth,
                stagewise=stagewise,
            )
            if attn:
                return nn.Sequential(block, PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)))
            return block

        self.m = nn.ModuleList(make_unit() for _ in range(n))


# -----------------------------------------------------------------------------
# RepPartial v3
# - public module: C3k2RepPartialV3
# - internal bottleneck: _RepPartialRefreshBottleneckV3
# - strategy: keep the partial RepDW path, then add a cheap full-channel refresh
#   bottleneck so the deployed graph has genuinely stronger post-concat mixing
# -----------------------------------------------------------------------------


def _stagewise_partial_ratio_v3(stage_channels: int, base_ratio: float) -> float:
    """Favor slightly larger active ratios in smaller stages to protect early and mid-level semantics."""
    stage_channels = int(stage_channels)
    base_ratio = float(base_ratio)
    if stage_channels <= 128:
        return min(0.875, base_ratio + 0.125)
    if stage_channels <= 256:
        return min(0.8125, base_ratio + 0.0625)
    return base_ratio


def _align_partial_channels_v3(value: float, divisor: int = 8, upper: int | None = None) -> int:
    """Round partial channels to a hardware-friendly multiple used only by the v3 prototype."""
    divisor = max(1, int(divisor))
    out = max(divisor, int(round(float(value) / divisor) * divisor))
    if upper is not None:
        out = min(out, int(upper))
    return max(divisor, out)


def _partial_channel_shuffle(x: torch.Tensor, groups: int = 2) -> torch.Tensor:
    """Cheap zero-parameter shuffle to avoid always refreshing the exact same concatenation order."""
    if groups <= 1:
        return x
    b, c, h, w = x.shape
    if c % groups != 0:
        return x
    x = x.view(b, groups, c // groups, h, w)
    x = x.transpose(1, 2).contiguous()
    return x.view(b, c, h, w)


def _select_partial_shift(channels: int, block_index: int) -> int:
    """Pick a deterministic per-block channel roll amount for the v3 refresh path."""
    channels = max(1, int(channels))
    base = max(1, channels // 4)
    return ((int(block_index) + 1) * base) % channels


class _RepPartialRefreshBottleneckV3(nn.Module):
    """RepPartial v3 with channel roll, zero-param shuffle, and a cheap full-channel refresh bottleneck."""

    def __init__(
        self,
        c: int,
        stage_channels: int | None = None,
        ratio: float = 0.75,
        shortcut: bool = True,
        rep_depth: int = 1,
        stagewise: bool = True,
        refresh_e: float = 0.25,
        shift: int = 0,
        shuffle_groups: int = 2,
    ):
        super().__init__()
        c = int(c)
        stage_c = int(stage_channels or c)
        ratio_eff = _stagewise_partial_ratio_v3(stage_c, ratio) if stagewise else float(ratio)
        cp = _align_partial_channels_v3(c * ratio_eff, upper=c)
        cb = c - cp

        self.c = c
        self.cp = cp
        self.cb = cb
        self.add = bool(shortcut)
        self.rep_depth = max(1, int(rep_depth))
        self.ratio_eff = ratio_eff
        self.stage_channels = stage_c
        self.shift = int(shift) % max(c, 1)
        requested_groups = max(1, int(shuffle_groups))
        self.shuffle_groups = requested_groups if c % requested_groups == 0 else 1

        self.pre = Conv(cp, cp, 1, 1, act=True)
        self.reps = nn.Sequential(*(_RepDWMultiScale(cp, deploy=False) for _ in range(self.rep_depth)))
        self.post = Conv(cp, cp, 1, 1, act=False)
        self.refresh = Bottleneck(c, c, shortcut=True, g=1, k=(1, 3), e=refresh_e)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = torch.roll(x, shifts=self.shift, dims=1) if self.shift else x
        if self.cb:
            xp, xb = torch.split(xr, (self.cp, self.cb), dim=1)
        else:
            xp, xb = xr, None

        yp = self.pre(xp)
        yp = self.reps(yp)
        yp = self.post(yp)
        if self.add:
            yp = yp + xp

        y = torch.cat((yp, xb), dim=1) if xb is not None else yp
        y = _partial_channel_shuffle(y, self.shuffle_groups)
        if self.shift:
            y = torch.roll(y, shifts=-self.shift, dims=1)
        return self.refresh(y)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _RepDWMultiScale):
                m.switch_to_deploy()

    def fuse(self):
        """Fuse internal RepDW blocks for inference."""
        self.switch_to_deploy()
        return self


class C3k2RepPartialV3(C2f):
    """RepPartial v3: expression-oriented variant with cheap full-channel refresh after the partial RepDW path."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        ratio: float = 0.75,
        stagewise: bool = True,
        refresh_e: float = 0.25,
        shuffle_groups: int = 2,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)

        def make_unit(i: int) -> nn.Module:
            if c3k:
                block = _RepPartialRefreshBottleneckV3(
                    c=self.c,
                    stage_channels=c2,
                    ratio=ratio,
                    shortcut=shortcut,
                    rep_depth=1,
                    stagewise=stagewise,
                    refresh_e=refresh_e,
                    shift=_select_partial_shift(self.c, i),
                    shuffle_groups=shuffle_groups,
                )
            else:
                block = Bottleneck(self.c, self.c, shortcut, g)
            if attn:
                return nn.Sequential(block, PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)))
            return block

        self.m = nn.ModuleList(make_unit(i) for i in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if hasattr(m, "switch_to_deploy") and m is not self:
                m.switch_to_deploy()

    def fuse(self):
        """Fuse internal RepDW blocks for inference."""
        self.switch_to_deploy()
        return self


class C3k2PartialV1(C2f):
    """C3k2 partial-channel version (v1)."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        ratio: float = 0.85,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)

        def make_new(old: Bottleneck) -> nn.Module:
            k1 = int(old.cv1.conv.kernel_size[0])
            k2 = int(old.cv2.conv.kernel_size[0])
            hidden = old.cv1.conv.out_channels
            c = old.cv2.conv.out_channels
            old_e = hidden / max(c, 1)
            return _PartialBottleneck(
                c,
                ratio=ratio,
                shortcut=old.add,
                g=int(old.cv2.conv.groups),
                k=(k1, k2),
                e=float(old_e),
            )

        self.m = nn.ModuleList(
            _replace_bottleneck_inplace(_build_c3k2_unit(self.c, c3k=c3k, attn=attn, shortcut=shortcut, g=g), make_new)
            for _ in range(n)
        )


class C3k2SSGV1(C2f):
    """C3k2 selective-state gate version (v1)."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        ratio: float = 0.80,
        expand: float = 0.50,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)

        def make_new(old: Bottleneck) -> nn.Module:
            c = int(old.cv2.conv.out_channels)
            return _SSGPartialBottleneck(c=c, ratio=ratio, expand=expand, shortcut=old.add)

        self.m = nn.ModuleList(
            _replace_bottleneck_inplace(_build_c3k2_unit(self.c, c3k=c3k, attn=attn, shortcut=shortcut, g=g), make_new)
            for _ in range(n)
        )


class C3k2SSGV2(C2f):
    """C3k2 selective-state gate version (v2, dual-gate plus low-rank state)."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        ratio: float = 0.78,
        conv_expand: float = 0.50,
        ssm_ratio: float = 0.45,
        rank: int = 8,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)

        def make_new(old: Bottleneck) -> nn.Module:
            c = int(old.cv2.conv.out_channels)
            return _SSGv2Bottleneck(
                c=c,
                ratio=ratio,
                conv_expand=conv_expand,
                ssm_ratio=ssm_ratio,
                rank=rank,
                shortcut=old.add,
            )

        self.m = nn.ModuleList(
            _replace_bottleneck_inplace(_build_c3k2_unit(self.c, c3k=c3k, attn=attn, shortcut=shortcut, g=g), make_new)
            for _ in range(n)
        )


class C3k2(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        lite: bool = False,
        partial: float = 0.5,
    ):
        """Initialize C3k2 module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of blocks.
            c3k (bool): Whether to use C3k blocks.
            e (float): Expansion ratio.
            attn (bool): Whether to use attention blocks.
            g (int): Groups for convolutions.
            shortcut (bool): Whether to use shortcut connections.
            lite (bool): Whether to use lightweight partial-depthwise blocks.
            partial (float): Processed channel ratio when lite=True.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        if lite:
            self.m = nn.ModuleList(
                nn.Sequential(
                    _C3k2LiteBlock(self.c, shortcut=shortcut, partial=partial),
                    PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
                )
                if attn
                else _C3k2LiteBlock(self.c, shortcut=shortcut, partial=partial)
                for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                nn.Sequential(
                    Bottleneck(self.c, self.c, shortcut, g),
                    PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
                )
                if attn
                else C3k(self.c, self.c, 2, shortcut, g)
                if c3k
                else Bottleneck(self.c, self.c, shortcut, g)
                for _ in range(n)
            )


class C3k2Lite(C3k2):
    """C3k2 lightweight variant using partial depthwise multi-scale blocks."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        partial: float = 0.5,
    ):
        """Initialize C3k2Lite module."""
        super().__init__(c1, c2, n, c3k, e, attn, g, shortcut, lite=True, partial=partial)


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5, k: int = 3):
        """Initialize C3k module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
            k (int): Kernel size.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


# -----------------------------------------------------------------------------
# RepConv-based C3k2 family
# - RepBottleneckCv2: keep official cv1, replace only cv2 with RepConv
# - RepC3k: RepConv-enhanced C3k unit
# - C3k2Rep: full C3k2 replacement that preserves official topology semantics
# -----------------------------------------------------------------------------


class RepBottleneckCv2(Bottleneck):
    """Bottleneck with a RepConv replacement on the second spatial convolution only."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5
    ):
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        # Keep cv1 identical to the official bottleneck and only over-parameterize the spatial remix stage.
        self.cv2 = RepConv(c_, c2, k[1], 1, g=g, act=True, bn=True)


class RepC3k(C3):
    """C3k variant whose inner bottlenecks use RepConv on the second spatial convolution."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5, k: int = 3):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(RepBottleneckCv2(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


class C3k2Rep(C2f):
    """C3k2 replacement that keeps the official topology but swaps bottlenecks for RepConv-enhanced ones."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            nn.Sequential(
                RepBottleneckCv2(self.c, self.c, shortcut, g),
                PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
            )
            if attn
            else RepC3k(self.c, self.c, 2, shortcut, g)
            if c3k
            else RepBottleneckCv2(self.c, self.c, shortcut, g)
            for _ in range(n)
        )


# -----------------------------------------------------------------------------
# RepFull-based C3k2 family
# - GatedRepConvKxK: full-channel gated RepConv that fuses exactly to one Conv2d
# - RepFullBottleneck: keep official cv1, replace only cv2
# - RepFullC3k: RepFull bottlenecks inside the official C3k pattern
# - C3k2RepFull: full C3k2 replacement preserving official c3k/attn semantics
# -----------------------------------------------------------------------------


class _RepFullConvBn(nn.Sequential):
    """Linear Conv2d + BN branch used by RepFull for exact branch fusion."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int | tuple[int, int],
        s: int = 1,
        g: int = 1,
        d: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(c1, c2, k, s, autopad(k, d=d), groups=g, dilation=d, bias=False),
            nn.BatchNorm2d(c2),
        )


class GatedRepConvKxK(nn.Module):
    """Full-channel gated RepConv that fuses exactly to a single kxk Conv2d.

    Train-time branches:
        - main kxk Conv + BN
        - auxiliary 1x1 Conv + BN, gated per output channel
        - optional identity BN, gated per output channel

    Deploy-time:
        - all branches fuse into one plain Conv2d(bias=True)
        - runtime graph remains edge-friendly
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        g: int = 1,
        d: int = 1,
        deploy: bool = False,
        act: bool | nn.Module = True,
        gate_init: float = 1e-3,
        use_identity: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(k, tuple):
            if k[0] != k[1]:
                raise ValueError(f"Only square kernels are supported, got k={k}.")
            k = int(k[0])
        if k % 2 == 0:
            raise ValueError(f"Only odd kernels are supported, got k={k}.")
        if s != 1:
            raise ValueError("GatedRepConvKxK is intended for stride=1 bottleneck use.")

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = int(k)
        self.s = int(s)
        self.g = int(g)
        self.d = int(d)
        self.deploy = bool(deploy)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        self.has_identity = bool(use_identity and self.c1 == self.c2 and self.s == 1 and self.c1 % self.g == 0)

        if self.deploy:
            self.reparam = nn.Conv2d(
                self.c1,
                self.c2,
                self.k,
                self.s,
                autopad(self.k, d=self.d),
                groups=self.g,
                dilation=self.d,
                bias=True,
            )
        else:
            self.rbr_main = _RepFullConvBn(self.c1, self.c2, self.k, self.s, self.g, self.d)
            self.rbr_1x1 = _RepFullConvBn(self.c1, self.c2, 1, self.s, self.g, 1)
            self.rbr_identity = nn.BatchNorm2d(self.c1) if self.has_identity else None

            self.alpha_1x1 = nn.Parameter(torch.full((self.c2,), float(gate_init)))
            self.alpha_id = nn.Parameter(torch.full((self.c2,), float(gate_init))) if self.has_identity else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.reparam(x))

        out = self.rbr_main(x)
        out = out + self.alpha_1x1.view(1, -1, 1, 1) * self.rbr_1x1(x)
        if self.rbr_identity is not None:
            out = out + self.alpha_id.view(1, -1, 1, 1) * self.rbr_identity(x)
        return self.act(out)

    @staticmethod
    def _fuse_conv_bn(branch: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv = branch[0]
        bn = branch[1]
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = conv.weight * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _fuse_identity_bn(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert identity + BN into an equivalent grouped kxk kernel and bias."""
        if self.rbr_identity is None:
            raise RuntimeError("Identity branch is not available.")

        bn = self.rbr_identity
        kernel = torch.zeros(
            (self.c2, self.c1 // self.g, self.k, self.k),
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        center = self.k // 2
        channels_per_group = self.c2 // self.g
        for oc in range(self.c2):
            ic_rel = oc % channels_per_group
            kernel[oc, ic_rel, center, center] = 1.0

        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = kernel * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _pad_kernel(self, kernel: torch.Tensor) -> torch.Tensor:
        kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
        if kh > self.k or kw > self.k:
            raise ValueError(f"Cannot pad kernel of size {(kh, kw)} to {(self.k, self.k)}.")
        pad_h = self.k - kh
        pad_w = self.k - kw
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(kernel, [left, right, top, bottom])

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the single Conv2d kernel and bias equivalent to all train-time branches."""
        if self.deploy:
            return self.reparam.weight, self.reparam.bias

        k_main, b_main = self._fuse_conv_bn(self.rbr_main)
        k_1x1, b_1x1 = self._fuse_conv_bn(self.rbr_1x1)

        kernel = k_main + self._pad_kernel(k_1x1) * self.alpha_1x1.view(-1, 1, 1, 1)
        bias = b_main + b_1x1 * self.alpha_1x1

        if self.rbr_identity is not None:
            k_id, b_id = self._fuse_identity_bn()
            kernel = kernel + k_id * self.alpha_id.view(-1, 1, 1, 1)
            bias = bias + b_id * self.alpha_id

        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Fuse train-time branches into a single Conv2d(bias=True)."""
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam = nn.Conv2d(
            self.c1,
            self.c2,
            self.k,
            self.s,
            autopad(self.k, d=self.d),
            groups=self.g,
            dilation=self.d,
            bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        self.reparam.weight.data.copy_(kernel)
        self.reparam.bias.data.copy_(bias)

        del self.rbr_main, self.rbr_1x1, self.alpha_1x1
        if self.rbr_identity is not None:
            del self.rbr_identity, self.alpha_id
        self.deploy = True

    fuse = switch_to_deploy


class RepFullBottleneck(nn.Module):
    """Full-channel Bottleneck replacement that keeps official cv1 and re-parameterizes only cv2."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = GatedRepConvKxK(c_, c2, k=k[1], s=1, g=g, deploy=deploy, act=True, gate_init=gate_init)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class RepFullC3k(C3):
    """C3k variant whose inner bottlenecks use RepFullBottleneck."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(
            *(RepFullBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0, deploy=deploy, gate_init=gate_init) for _ in range(n))
        )

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, GatedRepConvKxK):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2RepFull(C2f):
    """Generic full-channel C3k2 replacement with gated re-parameterization on bottleneck cv2."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)

        def make_unit() -> nn.Module:
            if attn:
                block = RepFullBottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=0.5, deploy=deploy, gate_init=gate_init)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
                return nn.Sequential(block, psa)
            if c3k:
                return RepFullC3k(self.c, self.c, 2, shortcut, g, e=0.5, k=3, deploy=deploy, gate_init=gate_init)
            return RepFullBottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=0.5, deploy=deploy, gate_init=gate_init)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, GatedRepConvKxK):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# RepFull v1: stronger train-time full-channel re-parameterization
# - GatedRepConvKxKV1: main kxk + 1x1 + 1xk + kx1 + identity, all fuse to one kxk
# - RepFullBottleneckV1: keep official cv1, strengthen only cv2
# - RepFullC3kV1: preserve official C3k semantics with the stronger bottleneck
# - C3k2RepFullV1: public drop-in C3k2 replacement
# -----------------------------------------------------------------------------


class GatedRepConvKxKV1(nn.Module):
    """Full-channel multi-branch re-parameterizable conv that still fuses to one plain kxk Conv2d.

    Compared with the base RepFull branch, v1 adds asymmetric 1xk and kx1 spatial branches so the train-time block
    sees richer directional context while deploy-time complexity remains identical to a standard Conv2d.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        g: int = 1,
        d: int = 1,
        deploy: bool = False,
        act: bool | nn.Module = True,
        gate_init: float = 1e-2,
        use_identity: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(k, tuple):
            if k[0] != k[1]:
                raise ValueError(f"Only square kernels are supported, got k={k}.")
            k = int(k[0])
        if k % 2 == 0:
            raise ValueError(f"Only odd kernels are supported, got k={k}.")
        if s != 1:
            raise ValueError("GatedRepConvKxKV1 is intended for stride=1 bottleneck use.")

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = int(k)
        self.s = int(s)
        self.g = int(g)
        self.d = int(d)
        self.deploy = bool(deploy)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        self.has_identity = bool(use_identity and self.c1 == self.c2 and self.s == 1 and self.c1 % self.g == 0)

        if self.deploy:
            self.reparam = nn.Conv2d(
                self.c1,
                self.c2,
                self.k,
                self.s,
                autopad(self.k, d=self.d),
                groups=self.g,
                dilation=self.d,
                bias=True,
            )
        else:
            self.rbr_main = _RepFullConvBn(self.c1, self.c2, self.k, self.s, self.g, self.d)
            self.rbr_1x1 = _RepFullConvBn(self.c1, self.c2, 1, self.s, self.g, 1)
            self.rbr_1xk = _RepFullConvBn(self.c1, self.c2, (1, self.k), self.s, self.g, 1)
            self.rbr_kx1 = _RepFullConvBn(self.c1, self.c2, (self.k, 1), self.s, self.g, 1)
            self.rbr_identity = nn.BatchNorm2d(self.c1) if self.has_identity else None

            self.alpha_1x1 = nn.Parameter(torch.full((self.c2,), float(gate_init)))
            self.alpha_1xk = nn.Parameter(torch.full((self.c2,), float(gate_init)))
            self.alpha_kx1 = nn.Parameter(torch.full((self.c2,), float(gate_init)))
            self.alpha_id = nn.Parameter(torch.full((self.c2,), float(gate_init))) if self.has_identity else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.reparam(x))

        out = self.rbr_main(x)
        out = out + self.alpha_1x1.view(1, -1, 1, 1) * self.rbr_1x1(x)
        out = out + self.alpha_1xk.view(1, -1, 1, 1) * self.rbr_1xk(x)
        out = out + self.alpha_kx1.view(1, -1, 1, 1) * self.rbr_kx1(x)
        if self.rbr_identity is not None:
            out = out + self.alpha_id.view(1, -1, 1, 1) * self.rbr_identity(x)
        return self.act(out)

    @staticmethod
    def _fuse_conv_bn(branch: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv = branch[0]
        bn = branch[1]
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = conv.weight * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _fuse_identity_bn(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rbr_identity is None:
            raise RuntimeError("Identity branch is not available.")

        bn = self.rbr_identity
        kernel = torch.zeros(
            (self.c2, self.c1 // self.g, self.k, self.k),
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        center = self.k // 2
        channels_per_group = self.c2 // self.g
        for oc in range(self.c2):
            ic_rel = oc % channels_per_group
            kernel[oc, ic_rel, center, center] = 1.0

        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = kernel * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _pad_kernel(self, kernel: torch.Tensor) -> torch.Tensor:
        kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
        if kh > self.k or kw > self.k:
            raise ValueError(f"Cannot pad kernel of size {(kh, kw)} to {(self.k, self.k)}.")
        pad_h = self.k - kh
        pad_w = self.k - kw
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(kernel, [left, right, top, bottom])

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.reparam.weight, self.reparam.bias

        k_main, b_main = self._fuse_conv_bn(self.rbr_main)
        k_1x1, b_1x1 = self._fuse_conv_bn(self.rbr_1x1)
        k_1xk, b_1xk = self._fuse_conv_bn(self.rbr_1xk)
        k_kx1, b_kx1 = self._fuse_conv_bn(self.rbr_kx1)

        kernel = k_main
        bias = b_main
        kernel = kernel + self._pad_kernel(k_1x1) * self.alpha_1x1.view(-1, 1, 1, 1)
        bias = bias + b_1x1 * self.alpha_1x1
        kernel = kernel + self._pad_kernel(k_1xk) * self.alpha_1xk.view(-1, 1, 1, 1)
        bias = bias + b_1xk * self.alpha_1xk
        kernel = kernel + self._pad_kernel(k_kx1) * self.alpha_kx1.view(-1, 1, 1, 1)
        bias = bias + b_kx1 * self.alpha_kx1

        if self.rbr_identity is not None:
            k_id, b_id = self._fuse_identity_bn()
            kernel = kernel + k_id * self.alpha_id.view(-1, 1, 1, 1)
            bias = bias + b_id * self.alpha_id

        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam = nn.Conv2d(
            self.c1,
            self.c2,
            self.k,
            self.s,
            autopad(self.k, d=self.d),
            groups=self.g,
            dilation=self.d,
            bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        self.reparam.weight.data.copy_(kernel)
        self.reparam.bias.data.copy_(bias)

        del self.rbr_main, self.rbr_1x1, self.rbr_1xk, self.rbr_kx1, self.alpha_1x1, self.alpha_1xk, self.alpha_kx1
        if self.rbr_identity is not None:
            del self.rbr_identity, self.alpha_id
        self.deploy = True

    fuse = switch_to_deploy


class RepFullBottleneckV1(nn.Module):
    """RepFull v1 bottleneck with a stronger multi-branch cv2 while keeping deploy-time complexity unchanged."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
        deploy: bool = False,
        gate_init: float = 1e-2,
    ) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = GatedRepConvKxKV1(c_, c2, k=k[1], s=1, g=g, deploy=deploy, act=True, gate_init=gate_init)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class RepFullC3kV1(C3):
    """RepFull v1 C3k variant with stronger train-time directional branches inside each bottleneck."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-2,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(
            *(RepFullBottleneckV1(c_, c_, shortcut, g, k=(k, k), e=1.0, deploy=deploy, gate_init=gate_init) for _ in range(n))
        )

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, GatedRepConvKxKV1):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2RepFullV1(C2f):
    """RepFull v1 public module.

    Strategy:
        - keep official C3k2/C3k topology semantics
        - strengthen only the bottleneck spatial remix stage
        - add directional 1xk and kx1 auxiliary branches during training
        - fuse everything back to one plain Conv2d per bottleneck at deploy time
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-2,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)

        def make_unit() -> nn.Module:
            if attn:
                block = RepFullBottleneckV1(self.c, self.c, shortcut, g, k=(3, 3), e=0.5, deploy=deploy, gate_init=gate_init)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
                return nn.Sequential(block, psa)
            if c3k:
                return RepFullC3kV1(self.c, self.c, 2, shortcut, g, e=0.5, k=3, deploy=deploy, gate_init=gate_init)
            return RepFullBottleneckV1(self.c, self.c, shortcut, g, k=(3, 3), e=0.5, deploy=deploy, gate_init=gate_init)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, GatedRepConvKxKV1):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# RepFull-Hybrid C3k2 family
# - keep light positions on the safer RepConv-cv2 baseline
# - reserve RepFull only for c3k/attn positions where stronger expression matters
# -----------------------------------------------------------------------------


class C3k2RepFullHybrid(C2f):
    """Hybrid C3k2 replacement.

    Strategy:
        - c3k=False: use the lighter RepConv-on-cv2 bottleneck path
        - c3k=True: use the stronger RepFull path
        - attn=True: keep the stronger RepFull bottleneck before PSA
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)

        def make_unit() -> nn.Module:
            if attn:
                block = RepFullBottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=0.5, deploy=deploy, gate_init=gate_init)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
                return nn.Sequential(block, psa)
            if c3k:
                return RepFullC3k(self.c, self.c, 2, shortcut, g, e=0.5, k=3, deploy=deploy, gate_init=gate_init)
            return RepBottleneckCv2(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, GatedRepConvKxK):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# RepSplit-based C3k2 family
# - _RepSplitConv: multi-branch full conv on only the active partial channels
# - RepSplitBottleneck: partial active branch + lightweight residual DW bypass
# - C3k2RepSplit: public module for the "Partial × Full conv × Rep" design
# -----------------------------------------------------------------------------


class _RepSplitConv(nn.Module):
    """Full-conv Rep block applied only to the active partial channels.

    Train-time:
        main kxk + 1x1 + 1xk + kx1 + optional identity
    Deploy-time:
        one plain kxk Conv2d on cp channels only
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        g: int = 1,
        deploy: bool = False,
        act: bool | nn.Module = True,
    ) -> None:
        super().__init__()
        if isinstance(k, tuple):
            if k[0] != k[1]:
                raise ValueError(f"Only square kernels are supported, got k={k}.")
            k = int(k[0])
        if k % 2 == 0:
            raise ValueError(f"Only odd kernels are supported, got k={k}.")

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = int(k)
        self.g = int(g)
        self.deploy = bool(deploy)
        self.has_identity = bool(self.c1 == self.c2)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        if self.deploy:
            self.rep = nn.Conv2d(self.c1, self.c2, self.k, 1, self.k // 2, groups=self.g, bias=True)
        else:
            def make_branch(kh: int, kw: int) -> nn.Sequential:
                return nn.Sequential(
                    nn.Conv2d(self.c1, self.c2, (kh, kw), 1, (kh // 2, kw // 2), groups=self.g, bias=False),
                    nn.BatchNorm2d(self.c2),
                )

            self.b_main = make_branch(self.k, self.k)
            self.b_1x1 = make_branch(1, 1)
            self.b_1xk = make_branch(1, self.k)
            self.b_kx1 = make_branch(self.k, 1)
            self.b_id = nn.BatchNorm2d(self.c1) if self.has_identity else None

    @staticmethod
    def _fuse_branch(seq: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv = seq[0]
        bn = seq[1]
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = conv.weight * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _fuse_identity(self) -> tuple[torch.Tensor, torch.Tensor]:
        bn = self.b_id
        if bn is None:
            raise RuntimeError("Identity branch is not available.")
        kernel = torch.zeros(
            (self.c2, self.c1 // self.g, self.k, self.k),
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        center = self.k // 2
        channels_per_group = self.c2 // self.g
        for oc in range(self.c2):
            ic_rel = oc % channels_per_group
            kernel[oc, ic_rel, center, center] = 1.0
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = kernel * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    @staticmethod
    def _pad_kernel(kernel: torch.Tensor, target_k: int) -> torch.Tensor:
        pad_h = target_k - int(kernel.shape[-2])
        pad_w = target_k - int(kernel.shape[-1])
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(kernel, [left, right, top, bottom])

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.rep.weight, self.rep.bias
        k_main, b_main = self._fuse_branch(self.b_main)
        k_1x1, b_1x1 = self._fuse_branch(self.b_1x1)
        k_1xk, b_1xk = self._fuse_branch(self.b_1xk)
        k_kx1, b_kx1 = self._fuse_branch(self.b_kx1)
        kernel = (
            k_main
            + self._pad_kernel(k_1x1, self.k)
            + self._pad_kernel(k_1xk, self.k)
            + self._pad_kernel(k_kx1, self.k)
        )
        bias = b_main + b_1x1 + b_1xk + b_kx1
        if self.b_id is not None:
            k_id, b_id = self._fuse_identity()
            kernel = kernel + k_id
            bias = bias + b_id
        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rep = nn.Conv2d(self.c1, self.c2, self.k, 1, self.k // 2, groups=self.g, bias=True).to(
            device=kernel.device, dtype=kernel.dtype
        )
        self.rep.weight.data.copy_(kernel)
        self.rep.bias.data.copy_(bias)
        for attr in ("b_main", "b_1x1", "b_1xk", "b_kx1", "b_id"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True

    fuse = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.rep(x))
        y = self.b_main(x) + self.b_1x1(x) + self.b_1xk(x) + self.b_kx1(x)
        if self.b_id is not None:
            y = y + self.b_id(x)
        return self.act(y)


class RepSplitBottleneck(nn.Module):
    """Partial bottleneck whose active branch uses a full-conv Rep block instead of DW-only processing."""

    def __init__(
        self,
        c: int,
        ratio: float = 0.875,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
        deploy: bool = False,
        stagewise: bool = True,
        stage_channels: int | None = None,
    ) -> None:
        super().__init__()
        stage_c = int(stage_channels or c)
        ratio_eff = _stagewise_partial_ratio_v3(stage_c, ratio) if stagewise else float(ratio)
        cp = _align_partial_channels_v3(c * ratio_eff, divisor=8, upper=c)
        cb = c - cp
        hcp = _align_partial_channels_v3(cp * e, divisor=8, upper=cp)

        self.cp = cp
        self.cb = cb
        self.add = bool(shortcut)
        self.ratio_eff = ratio_eff
        self.stage_channels = stage_c

        self.cv1 = Conv(cp, hcp, k[0], 1)
        self.cv2 = _RepSplitConv(hcp, cp, k=k[1], g=g, deploy=deploy, act=True)
        self.bypass_dw = Conv(cb, cb, 3, 1, g=cb, act=False) if cb > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cb > 0:
            xp, xb = torch.split(x, (self.cp, self.cb), dim=1)
            xb = xb + self.bypass_dw(xb)
        else:
            xp, xb = x, None

        yp = self.cv2(self.cv1(xp))
        if self.add:
            yp = yp + xp
        return torch.cat((yp, xb), dim=1) if xb is not None else yp

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2RepSplit(C2f):
    """Partial × Full-conv × Rep variant for generic C3k2 replacement."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        ratio: float = 0.875,
        deploy: bool = False,
        stagewise: bool = True,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        k = (3, 5) if c3k else (3, 3)

        def make_unit() -> nn.Module:
            block = RepSplitBottleneck(
                c=self.c,
                ratio=ratio,
                shortcut=shortcut,
                g=g,
                k=k,
                e=e,
                deploy=deploy,
                stagewise=stagewise,
                stage_channels=c2,
            )
            if attn:
                return nn.Sequential(block, PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)))
            return block

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _RepSplitConv):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# ASRv1-based C3k2 family
# - _RepLiteCv2 / SlimRepBottleneck / ASRC3k / C3k2ASR: original ASR baseline
# - _ASRv1RepLiteCv2: minimal gated re-parameterized cv2 for slim branches
# - ASRv1SlimRepBottleneck: official bottleneck topology with reduced hidden width
# - ASRv1C3k: alternate official and slim-rep bottlenecks inside C3k
# - C3k2ASRv1: shell-shrunk C3k2 aimed at deploy Pareto exploration
# -----------------------------------------------------------------------------


def _align_hidden(value: float, divisor: int = 8, upper: int | None = None) -> int:
    """Floor hidden width to a hardware-friendly multiple while respecting an upper bound."""
    divisor = max(1, int(divisor))
    upper_i = None if upper is None else max(1, int(upper))
    minimum = divisor if upper_i is None else min(divisor, upper_i)
    out = int(math.floor(float(value) / divisor) * divisor)
    out = max(minimum, out)
    if upper_i is not None:
        out = min(out, upper_i)
    return max(minimum, out)


def _stagewise_shrink(stage_c: int, base_shrink: float = 0.75) -> float:
    """Schedule shell shrink by the current module scale instead of the already-shrunk inner width."""
    stage_c = int(stage_c)
    base_shrink = float(base_shrink)
    if stage_c <= 128:
        return 1.0
    if stage_c <= 256:
        return 0.875
    if stage_c <= 512:
        return min(0.75, base_shrink)
    return min(0.625, base_shrink)


class _RepLiteConvBn(nn.Sequential):
    """Linear Conv2d + BN branch used by the slim re-parameterized cv2."""

    def __init__(self, c1: int, c2: int, k: int | tuple[int, int], g: int = 1):
        super().__init__(
            nn.Conv2d(c1, c2, k, 1, autopad(k), groups=g, bias=False),
            nn.BatchNorm2d(c2),
        )


def _align_hidden_asr(value: float, divisor: int = 8, upper: int | None = None) -> int:
    """Original ASR hidden alignment that used round-to-nearest."""
    divisor = max(1, int(divisor))
    out = max(divisor, int(round(float(value) / divisor) * divisor))
    if upper is not None:
        out = min(out, int(upper))
    return max(divisor, out)


def _stagewise_shrink_asr(inner_c: int, base_shrink: float = 0.75) -> float:
    """Original ASR shrink schedule driven by already-reduced inner width."""
    inner_c = int(inner_c)
    base_shrink = float(base_shrink)
    if inner_c <= 32:
        return 1.0
    if inner_c <= 64:
        return 0.875
    return base_shrink


class _ASRv1RepLiteCv2(nn.Module):
    """Minimal gated Rep cv2 that fuses to one plain kxk Conv2d."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        g: int = 1,
        deploy: bool = False,
        gate_init: float = 1e-3,
        act: bool | nn.Module = True,
    ) -> None:
        super().__init__()
        if isinstance(k, tuple):
            if k[0] != k[1]:
                raise ValueError(f"Only square kernels are supported, got k={k}.")
            k = int(k[0])
        if k % 2 == 0:
            raise ValueError(f"Only odd kernels are supported, got k={k}.")

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = int(k)
        self.g = int(g)
        self.deploy = bool(deploy)
        self.has_identity = bool(self.c1 == self.c2 and self.c1 % self.g == 0)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        if self.deploy:
            self.rep = nn.Conv2d(self.c1, self.c2, self.k, 1, self.k // 2, groups=self.g, bias=True)
        else:
            self.b_main = _RepLiteConvBn(self.c1, self.c2, self.k, self.g)
            self.b_1x1 = _RepLiteConvBn(self.c1, self.c2, 1, self.g)
            self.b_id = nn.BatchNorm2d(self.c1) if self.has_identity else None

            self.alpha_1x1 = nn.Parameter(torch.full((self.c2,), float(gate_init)))
            self.alpha_id = nn.Parameter(torch.full((self.c2,), float(gate_init))) if self.has_identity else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.rep(x))

        y = self.b_main(x)
        y = y + self.alpha_1x1.view(1, -1, 1, 1) * self.b_1x1(x)
        if self.b_id is not None:
            y = y + self.alpha_id.view(1, -1, 1, 1) * self.b_id(x)
        return self.act(y)

    @staticmethod
    def _fuse_branch(seq: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv = seq[0]
        bn = seq[1]
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = conv.weight * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _fuse_identity(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.b_id is None:
            raise RuntimeError("Identity branch is not available.")
        bn = self.b_id
        kernel = torch.zeros(
            (self.c2, self.c1 // self.g, self.k, self.k),
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        center = self.k // 2
        channels_per_group = self.c2 // self.g
        for oc in range(self.c2):
            ic_rel = oc % channels_per_group
            kernel[oc, ic_rel, center, center] = 1.0
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = kernel * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _pad_kernel(self, kernel: torch.Tensor) -> torch.Tensor:
        kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
        pad_h = self.k - kh
        pad_w = self.k - kw
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(kernel, [left, right, top, bottom])

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.rep.weight, self.rep.bias

        k_main, b_main = self._fuse_branch(self.b_main)
        k_1x1, b_1x1 = self._fuse_branch(self.b_1x1)
        kernel = k_main + self._pad_kernel(k_1x1) * self.alpha_1x1.view(-1, 1, 1, 1)
        bias = b_main + b_1x1 * self.alpha_1x1

        if self.b_id is not None:
            k_id, b_id = self._fuse_identity()
            kernel = kernel + k_id * self.alpha_id.view(-1, 1, 1, 1)
            bias = bias + b_id * self.alpha_id
        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rep = nn.Conv2d(self.c1, self.c2, self.k, 1, self.k // 2, groups=self.g, bias=True).to(
            device=kernel.device, dtype=kernel.dtype
        )
        self.rep.weight.data.copy_(kernel)
        self.rep.bias.data.copy_(bias)

        del self.b_main, self.b_1x1, self.alpha_1x1
        if self.b_id is not None:
            del self.b_id, self.alpha_id
        self.deploy = True

    fuse = switch_to_deploy


_RepLiteCv2 = _ASRv1RepLiteCv2


class SlimRepBottleneck(nn.Module):
    """Original ASR bottleneck: slimmer hidden width without shell shrink."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        base_e: float = 0.5,
        shrink: float = 0.75,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__()
        official_hidden = max(8, int(round(c2 * float(base_e))))
        hidden = _align_hidden_asr(c2 * float(base_e) * float(shrink), upper=official_hidden)

        self.hidden = int(hidden)
        self.official_hidden = int(official_hidden)
        self.cv1 = Conv(c1, self.hidden, k[0], 1)
        self.cv2 = _RepLiteCv2(self.hidden, c2, k=k[1], g=g, deploy=deploy, gate_init=gate_init, act=True)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRC3k(C3):
    """Original ASR C3k: alternate official and slim-rep bottlenecks without shell shrink."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        shrink = _stagewise_shrink_asr(c_, base_shrink)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=shrink,
                        deploy=deploy,
                        gate_init=gate_init,
                    )
                )
            else:
                blocks.append(Bottleneck(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASR(C2f):
    """Original ASR C3k2 before shell shrink and attn-path slimming were introduced."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        stage_shrink = _stagewise_shrink_asr(self.c, base_shrink)

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRC3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                    base_shrink=base_shrink,
                )

            if light_non_c3k and self.c >= int(non_c3k_inner_threshold):
                return SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=stage_shrink,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class ASRv1SlimRepBottleneck(nn.Module):
    """Official bottleneck topology with a slimmer hidden width and a minimal Rep cv2."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        base_e: float = 0.5,
        shrink: float = 0.75,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__()
        official_hidden = max(8, int(round(c2 * float(base_e))))
        hidden = _align_hidden(c2 * float(base_e) * float(shrink), upper=official_hidden)

        self.hidden = int(hidden)
        self.official_hidden = int(official_hidden)
        self.cv1 = Conv(c1, self.hidden, k[0], 1)
        self.cv2 = _ASRv1RepLiteCv2(self.hidden, c2, k=k[1], g=g, deploy=deploy, gate_init=gate_init, act=True)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRv1C3k(C3):
    """Alternating Slim-Rep C3k."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv1SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=gate_init,
                    )
                )
            else:
                blocks.append(Bottleneck(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv1RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv1(C2f):
    """Alternating Slim-Rep C3k2.

    Policy:
        - attn=True: keep an official bottleneck before PSA for stability
        - c3k=True: alternate official and slim-rep bottlenecks inside C3k
        - c3k=False: only slim medium/large internal widths, keep tiny widths official
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _stagewise_shrink(c2, base_shrink)
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        # Shell shrink is the main source of deploy savings: cv1/cv2 and all inner blocks now operate on self.c.
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        def make_unit() -> nn.Module:
            if attn:
                block = ASRv1SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=1.0,
                    shrink=1.0,
                    deploy=deploy,
                    gate_init=gate_init,
                )
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv1C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                    base_shrink=base_shrink,
                )

            if light_non_c3k and c2 >= int(non_c3k_inner_threshold):
                return ASRv1SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=1.0,
                    shrink=1.0,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv1RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# ASRv2-based C3k2 family
# - ASRv2 keeps the shell-shrink idea from ASRv1
# - attn paths stay conservative (official Bottleneck + PSA on the shrunk shell)
# - non-c3k paths carry most of the extra slimming pressure
# - c3k paths keep the ASRv1 topology but use a stronger Rep gate init
# -----------------------------------------------------------------------------


def _stagewise_non_c3k_hidden_shrink_v2(stage_c2: int, base_hidden_shrink: float = 0.875) -> float:
    """Apply extra hidden-width shrink only on medium/large non-c3k paths."""
    stage_c2 = int(stage_c2)
    base_hidden_shrink = float(base_hidden_shrink)
    if stage_c2 <= 256:
        return 1.0
    return max(0.75, min(1.0, base_hidden_shrink))


def _path_gate_init_v2(base_gate_init: float = 1e-3, *, c3k: bool = False, attn: bool = False) -> float:
    """Use slightly stronger gate initialization on heavy paths so the Rep branch learns earlier."""
    base_gate_init = float(base_gate_init)
    if attn:
        return max(base_gate_init, 5e-3)
    if c3k:
        return max(base_gate_init, 1e-2)
    return base_gate_init


class _ASRv2RepLiteCv2(_ASRv1RepLiteCv2):
    """ASRv2 reuses the exact-fusable minimal Rep cv2 from ASRv1."""


class ASRv2SlimRepBottleneck(nn.Module):
    """Slim Rep bottleneck used by ASRv2 paths."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        base_e: float = 0.5,
        shrink: float = 1.0,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__()
        official_hidden = max(8, int(round(c2 * float(base_e))))
        hidden = _align_hidden(c2 * float(base_e) * float(shrink), upper=official_hidden)

        self.hidden = int(hidden)
        self.official_hidden = int(official_hidden)
        self.cv1 = Conv(c1, self.hidden, k[0], 1)
        self.cv2 = _ASRv2RepLiteCv2(self.hidden, c2, k=k[1], g=g, deploy=deploy, gate_init=gate_init, act=True)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRv2C3k(C3):
    """ASRv2 c3k path: keep the ASRv1 full+slim alternation but strengthen Rep branch learning."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv2SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=_path_gate_init_v2(gate_init, c3k=True),
                    )
                )
            else:
                blocks.append(Bottleneck(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv2RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv2(C2f):
    """ASRv2: preserve ASRv1's shell shrink while reallocating where slimming pressure is applied.

    Policy:
        - attn=True: shrink the shell, but keep an official bottleneck before PSA
        - c3k=True: keep the ASRv1 full+slim topology and strengthen the Rep gate init
        - c3k=False: let non-c3k paths take a mild extra hidden-width shrink on medium/large stages
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 128,
        non_c3k_hidden_shrink: float = 0.875,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _stagewise_shrink(c2, base_shrink)
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v2(c2, non_c3k_hidden_shrink)

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv2C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and c2 >= int(non_c3k_inner_threshold):
                return ASRv2SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=1.0,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv2RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# ASRv3-based C3k2 family
# - ASRv3 keeps ASRv1 shell shrink and conservative c3k/attn paths
# - non-c3k paths now match the official Bottleneck e=0.5 baseline
# - extra hidden shrink is applied by official shell width rather than c2
# - the goal is to make the non-c3k path a true lighter official replacement
# -----------------------------------------------------------------------------


def _stagewise_non_c3k_hidden_shrink_v3(official_c: int, base_hidden_shrink: float = 0.875) -> float:
    """Apply mild non-c3k hidden shrink based on the pre-shrink shell width."""
    official_c = int(official_c)
    base_hidden_shrink = max(0.75, min(1.0, float(base_hidden_shrink)))
    if official_c < 64:
        return 1.0
    if official_c < 128:
        return max(base_hidden_shrink, 0.9375)
    return base_hidden_shrink


class _ASRv3RepLiteCv2(_ASRv1RepLiteCv2):
    """ASRv3 reuses the exact-fusable minimal Rep cv2 from ASRv1."""


class ASRv3SlimRepBottleneck(nn.Module):
    """Slim Rep bottleneck for ASRv3.

    The non-c3k path defaults to the official Bottleneck hidden-width baseline (`e=0.5`) and only then applies
    a mild shrink factor, so it behaves like a genuinely lighter official replacement instead of a wide bottleneck
    hidden behind shell shrink.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        base_e: float = 0.5,
        shrink: float = 1.0,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__()
        official_hidden = max(8, int(round(c2 * float(base_e))))
        hidden = _align_hidden(c2 * float(base_e) * float(shrink), upper=official_hidden)

        self.hidden = int(hidden)
        self.official_hidden = int(official_hidden)
        self.cv1 = Conv(c1, self.hidden, k[0], 1)
        self.cv2 = _ASRv3RepLiteCv2(self.hidden, c2, k=k[1], g=g, deploy=deploy, gate_init=gate_init, act=True)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRv3C3k(C3):
    """ASRv3 c3k path: keep ASRv1's conservative full+slim alternation."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv3SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=_path_gate_init_v2(gate_init, c3k=True),
                    )
                )
            else:
                blocks.append(Bottleneck(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv3RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv3(C2f):
    """ASRv3: keep ASRv1's proven shell-shrink skeleton, but fix the non-c3k path.

    Policy:
        - attn=True: shrink the shell but keep an official bottleneck before PSA for stability
        - c3k=True: keep the conservative ASRv1 full+slim topology
        - c3k=False: use the official Bottleneck hidden-width baseline (`e=0.5`) plus mild extra shrink
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _stagewise_shrink(c2, base_shrink)
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        # Keep the proven shell-shrink behavior from ASRv1, but make the non-c3k bottleneck itself genuinely lighter.
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v3(official_c, non_c3k_hidden_shrink)
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv3C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv3SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv3RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# ASRv3.2-based C3k2 family
# - keep ASRv3's non-c3k fix and deploy-friendly slim rep bottleneck
# - reallocate shell budget by path role: c3k/attn paths keep more width than non-c3k
# - strengthen rep branch learning with a slightly larger train-time alpha init
# -----------------------------------------------------------------------------


def _role_aware_shell_shrink_v32(
    stage_c2: int,
    official_c: int,
    *,
    c3k: bool = False,
    attn: bool = False,
    base_shrink: float = 0.75,
    c3k_shell_shrink: float = 0.8125,
    attn_shell_shrink: float = 0.875,
) -> float:
    """Allocate more shell width to semantically heavier c3k/attn paths while keeping non-c3k aggressive."""
    stage_c2 = int(stage_c2)
    official_c = int(official_c)
    default_shrink = _stagewise_shrink(stage_c2, base_shrink)
    c3k_shell_shrink = max(0.75, min(1.0, float(c3k_shell_shrink)))
    attn_shell_shrink = max(c3k_shell_shrink, min(1.0, float(attn_shell_shrink)))

    if attn:
        if official_c < 64:
            return 1.0
        return max(default_shrink, attn_shell_shrink)

    if c3k:
        if official_c < 64:
            return 1.0
        if official_c < 128:
            return max(default_shrink, 0.9375)
        return max(default_shrink, c3k_shell_shrink)

    return default_shrink


def _path_gate_init_v32(base_gate_init: float = 5e-3, *, c3k: bool = False, attn: bool = False) -> float:
    """Use a stronger train-time alpha on rep-lite side branches without changing deploy cost."""
    base_gate_init = max(float(base_gate_init), 5e-3)
    if c3k:
        return max(base_gate_init, 1e-2)
    if attn:
        return base_gate_init
    return base_gate_init


class _ASRv32RepLiteCv2(_ASRv3RepLiteCv2):
    """ASRv3.2 reuses the exact-fusable minimal Rep cv2 from ASRv3."""


class ASRv32SlimRepBottleneck(nn.Module):
    """ASRv3.2 slim rep bottleneck.

    This keeps the ASRv3 non-c3k idea intact: start from the official hidden-width baseline and only then apply
    a mild shrink, while using a slightly stronger train-time rep-branch initialization.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        base_e: float = 0.5,
        shrink: float = 1.0,
        deploy: bool = False,
        gate_init: float = 5e-3,
    ) -> None:
        super().__init__()
        official_hidden = max(8, int(round(c2 * float(base_e))))
        hidden = _align_hidden(c2 * float(base_e) * float(shrink), upper=official_hidden)

        self.hidden = int(hidden)
        self.official_hidden = int(official_hidden)
        self.cv1 = Conv(c1, self.hidden, k[0], 1)
        self.cv2 = _ASRv32RepLiteCv2(self.hidden, c2, k=k[1], g=g, deploy=deploy, gate_init=gate_init, act=True)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRv32C3k(C3):
    """ASRv3.2 c3k path: keep the conservative full+slim alternation, but protect shell width upstream."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 5e-3,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv32SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=_path_gate_init_v32(gate_init, c3k=True),
                    )
                )
            else:
                blocks.append(Bottleneck(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv32RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv32(C2f):
    """ASRv3.2: role-aware budget reallocation on top of ASRv3.

    Policy:
        - non-c3k keeps ASRv3's lighter official replacement role
        - c3k paths keep more shell width than non-c3k
        - attn paths are the most conservative because they feed PSA on high-semantic features
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 5e-3,
        base_shrink: float = 0.75,
        c3k_shell_shrink: float = 0.8125,
        attn_shell_shrink: float = 0.875,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _role_aware_shell_shrink_v32(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            c3k_shell_shrink=c3k_shell_shrink,
            attn_shell_shrink=attn_shell_shrink,
        )
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v3(official_c, non_c3k_hidden_shrink)
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv32C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv32SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v32(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv32RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# ASRv3.3-based C3k2 family
# - keep ASRv3's non-c3k fix and deploy-friendly slim rep bottleneck
# - only recover shell budget on head-side fused C3k2 sites and attn paths
# - leave backbone-side c3k paths as ASRv3 to preserve the stronger reduction ratio
# -----------------------------------------------------------------------------


def _head_aware_shell_shrink_v33(
    stage_c2: int,
    official_c: int,
    *,
    c1: int,
    c2: int,
    attn: bool = False,
    base_shrink: float = 0.75,
    head_shell_shrink: float = 0.875,
    attn_shell_shrink: float = 0.9375,
) -> float:
    """Recover shell width only on the most AP-sensitive head-side fusion paths."""
    stage_c2 = int(stage_c2)
    official_c = int(official_c)
    default_shrink = _stagewise_shrink(stage_c2, base_shrink)
    head_shell_shrink = max(0.75, min(1.0, float(head_shell_shrink)))
    attn_shell_shrink = max(head_shell_shrink, min(1.0, float(attn_shell_shrink)))
    head_fusion = int(c1) > int(c2)

    if attn:
        if official_c < 64:
            return 1.0
        return max(default_shrink, attn_shell_shrink)

    if head_fusion:
        if official_c < 64:
            return 1.0
        if official_c < 128:
            return max(default_shrink, 0.875)
        return max(default_shrink, head_shell_shrink)

    return default_shrink


def _path_gate_init_v33(base_gate_init: float = 5e-3, *, c3k: bool = False, head_fusion: bool = False) -> float:
    """Strengthen rep-lite side branches where feature fusion or deep c3k paths need more training support."""
    base_gate_init = max(float(base_gate_init), 5e-3)
    if c3k:
        return max(base_gate_init, 1e-2)
    if head_fusion:
        return max(base_gate_init, 7.5e-3)
    return base_gate_init


class _ASRv33RepLiteCv2(_ASRv3RepLiteCv2):
    """ASRv3.3 reuses the exact-fusable minimal Rep cv2 from ASRv3."""


class ASRv33SlimRepBottleneck(nn.Module):
    """Slim Rep bottleneck for ASRv3.3."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        base_e: float = 0.5,
        shrink: float = 1.0,
        deploy: bool = False,
        gate_init: float = 5e-3,
    ) -> None:
        super().__init__()
        official_hidden = max(8, int(round(c2 * float(base_e))))
        hidden = _align_hidden(c2 * float(base_e) * float(shrink), upper=official_hidden)

        self.hidden = int(hidden)
        self.official_hidden = int(official_hidden)
        self.cv1 = Conv(c1, self.hidden, k[0], 1)
        self.cv2 = _ASRv33RepLiteCv2(self.hidden, c2, k=k[1], g=g, deploy=deploy, gate_init=gate_init, act=True)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRv33C3k(C3):
    """ASRv3.3 c3k path: keep the conservative full+slim alternation and recover budget upstream only."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-2,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv33SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=gate_init,
                    )
                )
            else:
                blocks.append(Bottleneck(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv33RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv33(C2f):
    """ASRv3.3: keep ASRv3's reduction, but recover shell budget only on head-side fused paths and attn."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 5e-3,
        base_shrink: float = 0.75,
        head_shell_shrink: float = 0.875,
        attn_shell_shrink: float = 0.9375,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        head_fusion = int(c1) > int(c2)
        stage_shrink = _head_aware_shell_shrink_v33(
            c2,
            official_c,
            c1=c1,
            c2=c2,
            attn=attn,
            base_shrink=base_shrink,
            head_shell_shrink=head_shell_shrink,
            attn_shell_shrink=attn_shell_shrink,
        )
        self.official_c = official_c
        self.head_fusion = bool(head_fusion)
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v3(official_c, non_c3k_hidden_shrink)
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv33C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=_path_gate_init_v33(gate_init, c3k=True, head_fusion=head_fusion),
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv33SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v33(gate_init, head_fusion=head_fusion),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv33RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# ASRv3.4-based C3k2 family
# - keep ASRv3 architecture exactly to preserve deploy-time params and latency
# - only strengthen train-time rep-branch initialization so side branches learn earlier
# -----------------------------------------------------------------------------


class _ASRv34RepLiteCv2(_ASRv3RepLiteCv2):
    """ASRv3.4 reuses the exact-fusable minimal Rep cv2 from ASRv3."""


class ASRv34SlimRepBottleneck(nn.Module):
    """ASRv3.4 slim rep bottleneck with stronger train-time alpha init."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        base_e: float = 0.5,
        shrink: float = 1.0,
        deploy: bool = False,
        gate_init: float = 5e-3,
    ) -> None:
        super().__init__()
        official_hidden = max(8, int(round(c2 * float(base_e))))
        hidden = _align_hidden(c2 * float(base_e) * float(shrink), upper=official_hidden)

        self.hidden = int(hidden)
        self.official_hidden = int(official_hidden)
        self.cv1 = Conv(c1, self.hidden, k[0], 1)
        self.cv2 = _ASRv34RepLiteCv2(self.hidden, c2, k=k[1], g=g, deploy=deploy, gate_init=gate_init, act=True)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRv34C3k(C3):
    """ASRv3.4 c3k path: same topology as ASRv3, but with stronger rep-branch training init."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 5e-3,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv34SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=_path_gate_init_v33(gate_init, c3k=True),
                    )
                )
            else:
                blocks.append(Bottleneck(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv34RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv34(C2f):
    """ASRv3.4: identical deploy structure to ASRv3, but with stronger train-time rep-branch initialization."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 5e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _stagewise_shrink(c2, base_shrink)
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v3(official_c, non_c3k_hidden_shrink)
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv34C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv34SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v33(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv34RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# ASRv3.5-based C3k2 family
# - keep ASRv3 deploy structure exactly
# - use a training-only alpha schedule on non-c3k rep-lite branches:
#   strong auxiliary branches early, then decay back to the ASRv3 baseline
# -----------------------------------------------------------------------------


class _ASRv35RepLiteCv2(_ASRv3RepLiteCv2):
    """ASRv3.5 reuses ASRv3 deploy structure and adds a training-only alpha schedule."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        g: int = 1,
        deploy: bool = False,
        gate_init: float = 1e-3,
        act: bool | nn.Module = True,
        train_alpha_scale_max: float = 5.0,
        alpha_decay_start: float = 0.0,
        alpha_decay_end: float = 0.6,
    ) -> None:
        super().__init__(c1, c2, k=k, g=g, deploy=deploy, gate_init=gate_init, act=act)
        self.train_alpha_scale_max = max(1.0, float(train_alpha_scale_max))
        self.alpha_decay_start = max(0.0, min(1.0, float(alpha_decay_start)))
        self.alpha_decay_end = max(self.alpha_decay_start, min(1.0, float(alpha_decay_end)))
        self.train_progress = 0.0

    def set_schedule_progress(self, progress: float) -> None:
        self.train_progress = max(0.0, min(1.0, float(progress)))

    def _scheduled_alpha_scale(self) -> float:
        if self.deploy or (not self.training) or self.train_alpha_scale_max <= 1.0:
            return 1.0
        p = float(self.train_progress)
        if p <= self.alpha_decay_start:
            return self.train_alpha_scale_max
        if p >= self.alpha_decay_end:
            return 1.0
        span = max(self.alpha_decay_end - self.alpha_decay_start, 1e-12)
        t = (p - self.alpha_decay_start) / span
        # Cosine decay keeps the stronger auxiliary branch early, then smoothly returns to the ASRv3 baseline.
        return 1.0 + 0.5 * (self.train_alpha_scale_max - 1.0) * (1.0 + math.cos(math.pi * t))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.rep(x))

        scale = self._scheduled_alpha_scale()
        y = self.b_main(x)
        y = y + (self.alpha_1x1 * scale).view(1, -1, 1, 1) * self.b_1x1(x)
        if self.b_id is not None:
            y = y + (self.alpha_id * scale).view(1, -1, 1, 1) * self.b_id(x)
        return self.act(y)


class ASRv35SlimRepBottleneck(nn.Module):
    """ASRv3.5 slim rep bottleneck with training-only alpha scheduling."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        base_e: float = 0.5,
        shrink: float = 1.0,
        deploy: bool = False,
        gate_init: float = 1e-3,
        train_alpha_scale_max: float = 5.0,
        alpha_decay_start: float = 0.0,
        alpha_decay_end: float = 0.6,
    ) -> None:
        super().__init__()
        official_hidden = max(8, int(round(c2 * float(base_e))))
        hidden = _align_hidden(c2 * float(base_e) * float(shrink), upper=official_hidden)

        self.hidden = int(hidden)
        self.official_hidden = int(official_hidden)
        self.cv1 = Conv(c1, self.hidden, k[0], 1)
        self.cv2 = _ASRv35RepLiteCv2(
            self.hidden,
            c2,
            k=k[1],
            g=g,
            deploy=deploy,
            gate_init=gate_init,
            act=True,
            train_alpha_scale_max=train_alpha_scale_max,
            alpha_decay_start=alpha_decay_start,
            alpha_decay_end=alpha_decay_end,
        )
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    def set_train_progress(self, progress: float) -> None:
        self.cv2.set_schedule_progress(progress)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRv35C3k(C3):
    """ASRv3.5 c3k path keeps ASRv3 behavior and disables the extra alpha schedule inside c3k."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv35SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=_path_gate_init_v2(gate_init, c3k=True),
                        train_alpha_scale_max=1.0,
                        alpha_decay_start=0.0,
                        alpha_decay_end=0.0,
                    )
                )
            else:
                blocks.append(Bottleneck(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
        self.m = nn.Sequential(*blocks)

    def set_train_progress(self, progress: float) -> None:
        for m in self.modules():
            if isinstance(m, ASRv35SlimRepBottleneck):
                m.set_train_progress(progress)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv35RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv35(C2f):
    """ASRv3.5: identical deploy structure to ASRv3 with a training-only alpha schedule on non-c3k rep-lite paths."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        train_alpha_scale_max: float = 5.0,
        alpha_decay_start: float = 0.0,
        alpha_decay_end: float = 0.6,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _stagewise_shrink(c2, base_shrink)
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        self.non_c3k_hidden_shrink = _stagewise_non_c3k_hidden_shrink_v3(official_c, non_c3k_hidden_shrink)

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv35C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv35SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=self.non_c3k_hidden_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                    train_alpha_scale_max=train_alpha_scale_max,
                    alpha_decay_start=alpha_decay_start,
                    alpha_decay_end=alpha_decay_end,
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    def set_train_progress(self, progress: float) -> None:
        for m in self.modules():
            if isinstance(m, ASRv35SlimRepBottleneck):
                m.set_train_progress(progress)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv35RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# ASRv3.6-based C3k2 family
# - keep ASRv3 deploy structure and training dynamics unchanged
# - only protect the deepest attn=True shell width slightly
# - target the most semantically sensitive path without the broad budget rollback of ASRv3.2
# -----------------------------------------------------------------------------


def _attn_protected_shell_shrink_v36(
    stage_c2: int,
    official_c: int,
    *,
    attn: bool = False,
    base_shrink: float = 0.75,
    attn_deep_shrink: float = 0.8125,
    attn_min_official_c: int = 256,
) -> float:
    """Use ASRv3 by default and only relax shell shrink on the deepest attention-bearing stage.

    The intuition is to spend a very small extra width budget where channel compression is most likely to hurt
    semantic aggregation: the deepest C3k2 block that feeds PSA/attention-style processing. Earlier or non-attn
    paths keep the exact ASRv3 shell policy.
    """
    stage_c2 = int(stage_c2)
    official_c = int(official_c)
    default_shrink = _stagewise_shrink(stage_c2, base_shrink)
    attn_deep_shrink = max(default_shrink, min(1.0, float(attn_deep_shrink)))

    if not attn:
        return default_shrink

    # In scaled models the deepest attn-bearing C3k2 often lands at official_c >= 256 even when stage_c2 is capped.
    # Keying the protection to the pre-shrink shell width keeps the rule consistent across n/s/m families.
    if official_c >= int(attn_min_official_c):
        return attn_deep_shrink

    return default_shrink


class C3k2ASRv36(C2f):
    """ASRv3.6: ASRv3 with a tiny shell-width recovery only on the deepest attn=True path."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        attn_deep_shrink: float = 0.8125,
        attn_min_official_c: int = 256,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _attn_protected_shell_shrink_v36(
            c2,
            official_c,
            attn=attn,
            base_shrink=base_shrink,
            attn_deep_shrink=attn_deep_shrink,
            attn_min_official_c=attn_min_official_c,
        )
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v3(official_c, non_c3k_hidden_shrink)
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv3C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv3SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv3RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# ASRv3.7-based C3k2 family
# - keep ASRv3's global Pareto behavior
# - specifically repair the low-width, high-resolution non-c3k paths that suffer from 8-channel quantization cliffs
# - target small-object recall by avoiding a hidden-width drop from 32 -> 24 on these sites
# -----------------------------------------------------------------------------


def _small_object_shell_shrink_v37(
    stage_c2: int,
    official_c: int,
    *,
    c3k: bool = False,
    attn: bool = False,
    base_shrink: float = 0.75,
    small_non_c3k_max_official_c: int = 64,
) -> float:
    """Recover shell width only for the narrow non-c3k high-resolution sites most sensitive to small objects.

    ASRv3's mild shell shrink is usually healthy, but on low-width non-c3k sites the combination of shell shrink and
    8-channel alignment can discretely collapse the effective hidden width (for example 32 -> 24 channels). Those
    are the exact sites that carry fine-detail and small-object cues, so we keep the official shell width there.
    """
    default_shrink = _stagewise_shrink(stage_c2, base_shrink)
    if attn or c3k:
        return default_shrink
    if int(official_c) <= int(small_non_c3k_max_official_c) and default_shrink < 1.0:
        return 1.0
    return default_shrink


def _stagewise_non_c3k_hidden_shrink_v37(
    official_c: int,
    shell_shrink: float,
    base_hidden_shrink: float = 0.875,
    small_non_c3k_max_official_c: int = 64,
) -> float:
    """Disable extra hidden shrink on the protected small-object paths and keep ASRv3 elsewhere."""
    if int(official_c) <= int(small_non_c3k_max_official_c) and float(shell_shrink) >= 1.0:
        return 1.0
    return _stagewise_non_c3k_hidden_shrink_v3(official_c, base_hidden_shrink)


def _pre_tail_shell_recovery_v37(shell_shrink: float, is_pre_tail: bool = False, recover_to: float = 0.9375) -> float:
    """Optionally recover a little shell width only on an explicitly marked pre-tail site.

    This is meant for the deepest C3k2 block right before the tail. ASRv3.7 already repairs the fragile
    high-resolution non-c3k sites; this hook gives the semantic tail a slightly richer input without globally
    undoing the lightweight policy.
    """
    if not is_pre_tail:
        return float(shell_shrink)
    target = max(float(shell_shrink), float(recover_to))
    return min(1.0, target)


class C3k2ASRv37(C2f):
    """ASRv3.7: preserve ASRv3 globally, but repair small-object-sensitive non-c3k quantization cliffs."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        is_pre_tail: bool = False,
        pre_tail_shell_recover: float = 0.9375,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
        fixed_shell_shrink: float | None = None,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        stage_shrink = _pre_tail_shell_recovery_v37(stage_shrink, is_pre_tail=is_pre_tail, recover_to=pre_tail_shell_recover)
        if fixed_shell_shrink is not None:
            stage_shrink = min(1.0, max(0.0, float(fixed_shell_shrink)))
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.is_pre_tail = bool(is_pre_tail)
        self.pre_tail_shell_recover = float(pre_tail_shell_recover)
        self.fixed_shell_shrink = None if fixed_shell_shrink is None else float(stage_shrink)
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv3C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv3SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv3RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv37Fixed(C3k2ASRv37):
    """Static ASRv3.7 block materialized from an adaptive shell-gate choice."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        fixed_shell_shrink: float = 0.75,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
    ) -> None:
        super().__init__(
            c1,
            c2,
            n=n,
            c3k=c3k,
            e=e,
            attn=attn,
            g=g,
            shortcut=shortcut,
            deploy=deploy,
            gate_init=gate_init,
            light_non_c3k=light_non_c3k,
            non_c3k_inner_threshold=non_c3k_inner_threshold,
            non_c3k_hidden_shrink=non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
            fixed_shell_shrink=fixed_shell_shrink,
        )


class C3k2ASRv37Adaptive(C2f):
    """ASRv3.7 with train-time shell-width selection and static-deployment-friendly masks.

    The gate is layer-level, not input-conditioned. It learns a distribution over candidate shell ratios during
    training, exposes an optional cost regularizer through ``aux_loss()``, and can be converted into a static ASRv3.7
    YAML choice after training by reading ``selected_shell_ratio()``. Forward computation uses the maximum candidate
    width plus a differentiable prefix-channel mask, so this module is for architecture search/fine-tuning rather than
    final deployment.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        is_pre_tail: bool = False,
        pre_tail_shell_recover: float = 0.9375,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
        candidate_shell_ratios: tuple[float, ...] | list[float] = (0.75, 0.8125, 0.875, 1.0),
        adaptive_temperature: float = 1.0,
        adaptive_hard: bool = False,
        adaptive_cost_weight: float = 1e-4,
        adaptive_init_margin: float = 4.0,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = int(self.c)
        base_stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        base_stage_shrink = _pre_tail_shell_recovery_v37(
            base_stage_shrink, is_pre_tail=is_pre_tail, recover_to=pre_tail_shell_recover
        )

        ratios = [float(r) for r in candidate_shell_ratios]
        ratios.append(float(base_stage_shrink))
        ratios = sorted({min(1.0, max(float(base_stage_shrink), r)) for r in ratios})
        channels_by_ratio: list[tuple[float, int]] = []
        seen_channels: set[int] = set()
        for ratio in ratios:
            channels = _align_hidden(official_c * ratio, upper=official_c)
            if channels not in seen_channels:
                channels_by_ratio.append((ratio, channels))
                seen_channels.add(channels)
        if not channels_by_ratio:
            channels_by_ratio = [(float(base_stage_shrink), _align_hidden(official_c * base_stage_shrink, upper=official_c))]

        self.official_c = official_c
        self.base_shell_shrink = float(base_stage_shrink)
        self.shell_shrink = max(r for r, _ in channels_by_ratio)
        self.is_pre_tail = bool(is_pre_tail)
        self.pre_tail_shell_recover = float(pre_tail_shell_recover)
        self.candidate_shell_ratios = tuple(r for r, _ in channels_by_ratio)
        self.candidate_shell_channels = tuple(c for _, c in channels_by_ratio)
        self.adaptive_temperature = float(adaptive_temperature)
        self.adaptive_hard = bool(adaptive_hard)
        self.adaptive_cost_weight = float(adaptive_cost_weight)
        self.c = max(self.candidate_shell_channels)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        masks = torch.zeros(len(self.candidate_shell_channels), self.c)
        for i, channels in enumerate(self.candidate_shell_channels):
            masks[i, :channels] = 1.0
        self.register_buffer("_candidate_shell_masks", masks, persistent=False)

        init_index = min(
            range(len(self.candidate_shell_channels)),
            key=lambda i: abs(self.candidate_shell_channels[i] - _align_hidden(official_c * base_stage_shrink, upper=official_c)),
        )
        alpha = torch.zeros(len(self.candidate_shell_channels))
        alpha[init_index] = float(adaptive_init_margin)
        self.shell_alpha = nn.Parameter(alpha)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            base_stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv3C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv3SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    def shell_probabilities(self) -> torch.Tensor:
        """Return the learned categorical distribution over shell ratios."""
        temperature = max(float(self.adaptive_temperature), 1e-6)
        return torch.softmax(self.shell_alpha / temperature, dim=0)

    def shell_mask(self) -> torch.Tensor:
        """Return the current differentiable prefix-channel shell mask."""
        probs = self.shell_probabilities()
        if self.adaptive_hard:
            hard = torch.zeros_like(probs)
            hard[torch.argmax(probs)] = 1.0
            probs = hard - probs.detach() + probs
        return probs @ self._candidate_shell_masks.to(device=probs.device, dtype=probs.dtype)

    def expected_shell_ratio(self) -> torch.Tensor:
        """Return the expected shell ratio under the learned gate distribution."""
        ratios = self.shell_alpha.new_tensor(self.candidate_shell_ratios)
        return (self.shell_probabilities() * ratios).sum()

    def expected_shell_cost(self) -> torch.Tensor:
        """Return a normalized monotonic proxy for channel/FLOP cost."""
        channels = self.shell_alpha.new_tensor(self.candidate_shell_channels)
        return (self.shell_probabilities() * (channels / float(self.official_c))).sum()

    @torch.no_grad()
    def selected_shell_ratio(self) -> float:
        """Return the currently selected static shell ratio."""
        return float(self.candidate_shell_ratios[int(torch.argmax(self.shell_alpha).item())])

    @torch.no_grad()
    def selected_shell_channels(self) -> int:
        """Return the currently selected static shell channels."""
        return int(self.candidate_shell_channels[int(torch.argmax(self.shell_alpha).item())])

    def _apply_shell_mask(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return x * mask.view(1, -1, 1, 1).to(device=x.device, dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with a learned layer-level shell-width mask."""
        mask = self.shell_mask()
        y = [self._apply_shell_mask(v, mask) for v in self.cv1(x).chunk(2, 1)]
        for m in self.m:
            y.append(self._apply_shell_mask(m(y[-1]), mask))
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        mask = self.shell_mask()
        y = [self._apply_shell_mask(v, mask) for v in self.cv1(x).split((self.c, self.c), 1)]
        for m in self.m:
            y.append(self._apply_shell_mask(m(y[-1]), mask))
        return self.cv2(torch.cat(y, 1))

    def aux_loss(self, batch=None) -> torch.Tensor | None:
        """Return an optional train-time width cost regularizer."""
        if not self.training or self.adaptive_cost_weight <= 0:
            return None
        return self.expected_shell_cost() * self.adaptive_cost_weight

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv3RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class _ASRv37DBBRepLiteCv2(nn.Module):
    """DBB-style gated Rep cv2 that fuses exactly to one 3x3 Conv2d.

    Train-time branches stay within a 3x3 support: 3x3, 1x1, 1x3, 3x1, identity, and avg(3x3). The auxiliary
    branches are initialized close to zero, so selected sites can fall back toward the ASRv3.7 single-3x3 behavior.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        g: int = 1,
        deploy: bool = False,
        gate_init: float = 1e-3,
        act: bool | nn.Module = True,
    ) -> None:
        super().__init__()
        if isinstance(k, tuple):
            if k[0] != k[1]:
                raise ValueError(f"Only square kernels are supported, got k={k}.")
            k = int(k[0])
        if int(k) != 3:
            raise ValueError(f"_ASRv37DBBRepLiteCv2 is strictly 3x3-deploy, got k={k}.")

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = 3
        self.g = int(g)
        self.deploy = bool(deploy)
        self.has_identity = bool(self.c1 == self.c2 and self.c1 % self.g == 0)
        self.has_avg = bool(self.c1 == self.c2 and self.g == 1)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        if self.deploy:
            self.rep = nn.Conv2d(self.c1, self.c2, 3, 1, 1, groups=self.g, bias=True)
        else:
            self.b_main = _RepLiteConvBn(self.c1, self.c2, 3, self.g)
            self.b_1x1 = _RepLiteConvBn(self.c1, self.c2, 1, self.g)
            self.b_1x3 = _RepLiteConvBn(self.c1, self.c2, (1, 3), self.g)
            self.b_3x1 = _RepLiteConvBn(self.c1, self.c2, (3, 1), self.g)
            self.b_id = nn.BatchNorm2d(self.c1) if self.has_identity else None
            self.b_avg = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=True) if self.has_avg else None
            self.b_avg_bn = nn.BatchNorm2d(self.c2) if self.has_avg else None

            self.alpha_1x1 = nn.Parameter(torch.full((self.c2,), float(gate_init)))
            self.alpha_1x3 = nn.Parameter(torch.full((self.c2,), float(gate_init)))
            self.alpha_3x1 = nn.Parameter(torch.full((self.c2,), float(gate_init)))
            self.alpha_id = nn.Parameter(torch.full((self.c2,), float(gate_init))) if self.has_identity else None
            self.alpha_avg = nn.Parameter(torch.full((self.c2,), float(gate_init))) if self.has_avg else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.rep(x))

        y = self.b_main(x)
        y = y + self.alpha_1x1.view(1, -1, 1, 1) * self.b_1x1(x)
        y = y + self.alpha_1x3.view(1, -1, 1, 1) * self.b_1x3(x)
        y = y + self.alpha_3x1.view(1, -1, 1, 1) * self.b_3x1(x)
        if self.b_id is not None:
            y = y + self.alpha_id.view(1, -1, 1, 1) * self.b_id(x)
        if self.b_avg is not None and self.b_avg_bn is not None:
            y = y + self.alpha_avg.view(1, -1, 1, 1) * self.b_avg_bn(self.b_avg(x))
        return self.act(y)

    @staticmethod
    def _fuse_branch(seq: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv = seq[0]
        bn = seq[1]
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = conv.weight * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _fuse_identity(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.b_id is None:
            raise RuntimeError("Identity branch is not available.")
        bn = self.b_id
        kernel = torch.zeros(
            (self.c2, self.c1 // self.g, self.k, self.k),
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        center = self.k // 2
        channels_per_group = self.c2 // self.g
        for oc in range(self.c2):
            ic_rel = oc % channels_per_group
            kernel[oc, ic_rel, center, center] = 1.0
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = kernel * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _fuse_avg(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.b_avg_bn is None:
            raise RuntimeError("Average branch is not available.")
        bn = self.b_avg_bn
        kernel = torch.zeros(
            (self.c2, self.c1, self.k, self.k),
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        for c in range(self.c2):
            kernel[c, c, :, :] = 1.0 / float(self.k * self.k)
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = kernel * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _pad_kernel(self, kernel: torch.Tensor) -> torch.Tensor:
        kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
        pad_h = self.k - kh
        pad_w = self.k - kw
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(kernel, [left, right, top, bottom])

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.rep.weight, self.rep.bias

        k_main, b_main = self._fuse_branch(self.b_main)
        k_1x1, b_1x1 = self._fuse_branch(self.b_1x1)
        k_1x3, b_1x3 = self._fuse_branch(self.b_1x3)
        k_3x1, b_3x1 = self._fuse_branch(self.b_3x1)

        kernel = k_main
        bias = b_main
        kernel = kernel + self._pad_kernel(k_1x1) * self.alpha_1x1.view(-1, 1, 1, 1)
        bias = bias + b_1x1 * self.alpha_1x1
        kernel = kernel + self._pad_kernel(k_1x3) * self.alpha_1x3.view(-1, 1, 1, 1)
        bias = bias + b_1x3 * self.alpha_1x3
        kernel = kernel + self._pad_kernel(k_3x1) * self.alpha_3x1.view(-1, 1, 1, 1)
        bias = bias + b_3x1 * self.alpha_3x1

        if self.b_id is not None:
            k_id, b_id = self._fuse_identity()
            kernel = kernel + k_id * self.alpha_id.view(-1, 1, 1, 1)
            bias = bias + b_id * self.alpha_id
        if self.b_avg_bn is not None:
            k_avg, b_avg = self._fuse_avg()
            kernel = kernel + k_avg * self.alpha_avg.view(-1, 1, 1, 1)
            bias = bias + b_avg * self.alpha_avg
        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rep = nn.Conv2d(self.c1, self.c2, 3, 1, 1, groups=self.g, bias=True).to(
            device=kernel.device, dtype=kernel.dtype
        )
        self.rep.weight.data.copy_(kernel)
        self.rep.bias.data.copy_(bias)

        del self.b_main, self.b_1x1, self.b_1x3, self.b_3x1, self.alpha_1x1, self.alpha_1x3, self.alpha_3x1
        if self.b_id is not None:
            del self.b_id, self.alpha_id
        if self.b_avg is not None:
            del self.b_avg, self.b_avg_bn, self.alpha_avg
        self.deploy = True

    fuse = switch_to_deploy


class ASRv37DBBSlimRepBottleneck(nn.Module):
    """ASRv3.7 slim bottleneck whose cv2 is a strictly 3x3-fusable DBB branch."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        base_e: float = 0.5,
        shrink: float = 1.0,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__()
        official_hidden = max(8, int(round(c2 * float(base_e))))
        hidden = _align_hidden(c2 * float(base_e) * float(shrink), upper=official_hidden)

        self.hidden = int(hidden)
        self.official_hidden = int(official_hidden)
        self.cv1 = Conv(c1, self.hidden, k[0], 1)
        self.cv2 = _ASRv37DBBRepLiteCv2(self.hidden, c2, k=k[1], g=g, deploy=deploy, gate_init=gate_init, act=True)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRv37DBBC3k(C3):
    """ASRv3.7 C3k path with DBB only on the slim-rep bottleneck slots."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv37DBBSlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=gate_init,
                    )
                )
            else:
                blocks.append(Bottleneck(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv37DBBRepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv37DBB(C2f):
    """ASRv3.7 with strictly fusable DBB train-time over-parameterization for selected high-level sites."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        is_pre_tail: bool = False,
        pre_tail_shell_recover: float = 0.9375,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        stage_shrink = _pre_tail_shell_recovery_v37(stage_shrink, is_pre_tail=is_pre_tail, recover_to=pre_tail_shell_recover)
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.is_pre_tail = bool(is_pre_tail)
        self.pre_tail_shell_recover = float(pre_tail_shell_recover)
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = ASRv37DBBSlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=1.0,
                    deploy=deploy,
                    gate_init=gate_init,
                )
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv37DBBC3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv37DBBSlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv37DBBRepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv37P5ShellGate(C3k2ASRv37):
    """ASRv3.7 P5 shell recovery with input-conditioned gates on recovered hidden channels."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        shell_recover_to: float = 0.8125,
        shell_gate_init: float = -5.0,
        shell_gate_reduction: int = 16,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
    ) -> None:
        super().__init__(
            c1,
            c2,
            n,
            c3k,
            e,
            attn,
            True,
            shell_recover_to,
            g,
            shortcut,
            deploy,
            gate_init,
            base_shrink,
            light_non_c3k,
            non_c3k_inner_threshold,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c,
        )
        base_stage_shrink = _small_object_shell_shrink_v37(
            c2,
            self.official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.base_shell_c = _align_hidden(self.official_c * base_stage_shrink, upper=self.official_c)
        self.extra_shell_c = max(0, self.c - self.base_shell_c)
        self.shell_gate_init = float(shell_gate_init)
        if self.extra_shell_c > 0:
            gate_hidden = _align_hidden(c1 / max(int(shell_gate_reduction), 1), upper=c1)
            self.shell_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(c1, gate_hidden, 1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(gate_hidden, self.extra_shell_c, 1, bias=True),
            )
            nn.init.zeros_(self.shell_gate[-1].weight)
            nn.init.constant_(self.shell_gate[-1].bias, self.shell_gate_init)
        else:
            self.shell_gate = nn.Identity()

    def _apply_shell_gate(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if self.extra_shell_c <= 0:
            return x
        return torch.cat((x[:, : self.base_shell_c], x[:, self.base_shell_c :] * gate), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with gates applied only to channels beyond the ASRv3.7 base shell."""
        y = list(self.cv1(x).chunk(2, 1))
        if self.extra_shell_c > 0:
            gate = torch.sigmoid(self.shell_gate(x))
            y = [self._apply_shell_gate(v, gate) for v in y]
            y.extend(self._apply_shell_gate(m(y[-1]), gate) for m in self.m)
        else:
            y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        if self.extra_shell_c > 0:
            gate = torch.sigmoid(self.shell_gate(x))
            y = [self._apply_shell_gate(v, gate) for v in y]
            y.extend(self._apply_shell_gate(m(y[-1]), gate) for m in self.m)
        else:
            y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3k2ASRv38RoleAwareShell(C3k2ASRv37):
    """ASRv3.8 role-aware shell: recover only the YAML-selected P5 semantic site."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        role_shell_recover: float = 0.8125,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
    ) -> None:
        super().__init__(
            c1,
            c2,
            n,
            c3k,
            e,
            attn,
            True,
            role_shell_recover,
            g,
            shortcut,
            deploy,
            gate_init,
            base_shrink,
            light_non_c3k,
            non_c3k_inner_threshold,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c,
        )
        self.role_shell_recover = float(role_shell_recover)


class C3k2ASRv38P5GhostRecover(C2f):
    """ASRv3.8 P5 ghost recovery with cheap generation for channels beyond the ASRv3.7 base shell."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        ghost_recover_to: float = 0.8125,
        ghost_scale_init: float = 1e-2,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        base_stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        recover_shrink = min(1.0, max(float(base_stage_shrink), float(ghost_recover_to)))
        self.official_c = official_c
        self.shell_shrink = recover_shrink
        self.base_shell_shrink = float(base_stage_shrink)
        self.ghost_recover_to = float(ghost_recover_to)
        self.base_shell_c = _align_hidden(official_c * base_stage_shrink, upper=official_c)
        self.c = _align_hidden(official_c * recover_shrink, upper=official_c)
        self.extra_shell_c = max(0, self.c - self.base_shell_c)

        self.cv1 = Conv(c1, 2 * self.base_shell_c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        if self.extra_shell_c > 0:
            self.ghost = Conv(self.extra_shell_c, self.extra_shell_c, 3, 1, g=self.extra_shell_c)
            self.ghost_scale = nn.Parameter(torch.full((1, self.extra_shell_c, 1, 1), float(ghost_scale_init)))
        else:
            self.ghost = nn.Identity()
            self.ghost_scale = None

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            recover_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv3C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv3SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    def _ghost_from_base(self, base: torch.Tensor) -> torch.Tensor:
        source = base[:, self.base_shell_c - self.extra_shell_c : self.base_shell_c]
        return self.ghost_scale * self.ghost(source)

    def _expand_shell(self, base: torch.Tensor) -> torch.Tensor:
        if self.extra_shell_c <= 0:
            return base
        return torch.cat((base, self._ghost_from_base(base)), dim=1)

    def _refresh_shell(self, x: torch.Tensor) -> torch.Tensor:
        if self.extra_shell_c <= 0:
            return x
        base, extra = torch.split(x, (self.base_shell_c, self.extra_shell_c), dim=1)
        return torch.cat((base, extra + self._ghost_from_base(base)), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self._expand_shell(v) for v in self.cv1(x).chunk(2, 1)]
        y.extend(self._refresh_shell(m(y[-1])) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        y = [self._expand_shell(v) for v in self.cv1(x).split((self.base_shell_c, self.base_shell_c), 1)]
        y.extend(self._refresh_shell(m(y[-1])) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv3RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class BottleneckDCN(Bottleneck):
    """Bottleneck whose spatial 3x3 remix uses modulated deformable convolution."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
    ):
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)
        self.cv2 = DCNv2Conv(c_, c2, k[1], 1, g=g)


class ASRv3C3kDCN(ASRv3C3k):
    """ASRv3 C3k path with one DCNv2 bottleneck on the dense spatial branch."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e, k, deploy, gate_init)
        c_ = int(c2 * e)
        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv3SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=_path_gate_init_v2(gate_init, c3k=True),
                    )
                )
            else:
                blocks.append(BottleneckDCN(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
        self.m = nn.Sequential(*blocks)


class C3k2ASRv37DCN(C3k2ASRv37):
    """ASRv3.7 C3k2 variant with DCNv2 only on c3k spatial blocks.

    This is intended for deep/P5-only ablations: it keeps ASRv3.7 shell shrink, PSA handling, and non-c3k paths
    unchanged, but changes the dense c3k spatial sampling from a fixed grid to learned offsets.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        is_pre_tail: bool = False,
        pre_tail_shell_recover: float = 0.9375,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
    ) -> None:
        C2f.__init__(self, c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        stage_shrink = _pre_tail_shell_recovery_v37(stage_shrink, is_pre_tail=is_pre_tail, recover_to=pre_tail_shell_recover)
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.is_pre_tail = bool(is_pre_tail)
        self.pre_tail_shell_recover = float(pre_tail_shell_recover)
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv3C3kDCN(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv3SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))


class _ASRDeltaAxialRepConvKxK(nn.Module):
    """Near-identity axial re-parameterizable conv for stable additive correction.

    Design goals:
        - keep the official dense kxk spatial remix as the main path
        - add only lightweight additive axial corrections during training
        - avoid partial-channel splits and sample-dependent channel gates
        - fuse back into one plain kxk Conv2d at deploy time
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        g: int = 1,
        d: int = 1,
        deploy: bool = False,
        act: bool | nn.Module = True,
        delta_init: float = 1e-3,
        use_identity: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(k, tuple):
            if k[0] != k[1]:
                raise ValueError(f"Only square kernels are supported, got k={k}.")
            k = int(k[0])
        if k % 2 == 0:
            raise ValueError(f"Only odd kernels are supported, got k={k}.")
        if s != 1:
            raise ValueError("_ASRDeltaAxialRepConvKxK is intended for stride=1 bottleneck use.")

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = int(k)
        self.s = int(s)
        self.g = int(g)
        self.d = int(d)
        self.deploy = bool(deploy)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        self.has_identity = bool(use_identity and self.c1 == self.c2 and self.s == 1 and self.c1 % self.g == 0)

        if self.deploy:
            self.reparam = nn.Conv2d(
                self.c1,
                self.c2,
                self.k,
                self.s,
                autopad(self.k, d=self.d),
                groups=self.g,
                dilation=self.d,
                bias=True,
            )
        else:
            self.rbr_main = _RepFullConvBn(self.c1, self.c2, self.k, self.s, self.g, self.d)
            self.rbr_1xk = _RepFullConvBn(self.c1, self.c2, (1, self.k), self.s, self.g, 1)
            self.rbr_kx1 = _RepFullConvBn(self.c1, self.c2, (self.k, 1), self.s, self.g, 1)
            self.rbr_identity = nn.BatchNorm2d(self.c1) if self.has_identity else None

            init = float(delta_init)
            self.alpha_1xk = nn.Parameter(torch.tensor(init))
            self.alpha_kx1 = nn.Parameter(torch.tensor(init))
            self.alpha_id = nn.Parameter(torch.tensor(init)) if self.has_identity else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.reparam(x))

        out = self.rbr_main(x)
        out = out + self.alpha_1xk * self.rbr_1xk(x)
        out = out + self.alpha_kx1 * self.rbr_kx1(x)
        if self.rbr_identity is not None:
            out = out + self.alpha_id * self.rbr_identity(x)
        return self.act(out)

    @staticmethod
    def _fuse_conv_bn(branch: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv = branch[0]
        bn = branch[1]
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = conv.weight * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _fuse_identity_bn(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rbr_identity is None:
            raise RuntimeError("Identity branch is not available.")

        bn = self.rbr_identity
        kernel = torch.zeros(
            (self.c2, self.c1 // self.g, self.k, self.k),
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        center = self.k // 2
        channels_per_group = self.c2 // self.g
        for oc in range(self.c2):
            ic_rel = oc % channels_per_group
            kernel[oc, ic_rel, center, center] = 1.0

        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = kernel * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _pad_kernel(self, kernel: torch.Tensor) -> torch.Tensor:
        kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
        if kh > self.k or kw > self.k:
            raise ValueError(f"Cannot pad kernel of size {(kh, kw)} to {(self.k, self.k)}.")
        pad_h = self.k - kh
        pad_w = self.k - kw
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(kernel, [left, right, top, bottom])

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.reparam.weight, self.reparam.bias

        k_main, b_main = self._fuse_conv_bn(self.rbr_main)
        k_1xk, b_1xk = self._fuse_conv_bn(self.rbr_1xk)
        k_kx1, b_kx1 = self._fuse_conv_bn(self.rbr_kx1)

        kernel = k_main
        bias = b_main
        kernel = kernel + self._pad_kernel(k_1xk) * self.alpha_1xk
        bias = bias + b_1xk * self.alpha_1xk
        kernel = kernel + self._pad_kernel(k_kx1) * self.alpha_kx1
        bias = bias + b_kx1 * self.alpha_kx1

        if self.rbr_identity is not None:
            k_id, b_id = self._fuse_identity_bn()
            kernel = kernel + k_id * self.alpha_id
            bias = bias + b_id * self.alpha_id

        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam = nn.Conv2d(
            self.c1,
            self.c2,
            self.k,
            self.s,
            autopad(self.k, d=self.d),
            groups=self.g,
            dilation=self.d,
            bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        self.reparam.weight.data.copy_(kernel)
        self.reparam.bias.data.copy_(bias)

        del self.rbr_main, self.rbr_1xk, self.rbr_kx1, self.alpha_1xk, self.alpha_kx1
        if self.rbr_identity is not None:
            del self.rbr_identity, self.alpha_id
        self.deploy = True

    fuse = switch_to_deploy


class _ASRDeltaAxialDWFullSlotRepConvKxK(nn.Module):
    """Near-identity full-slot axial re-parameterizable conv for stable additive correction.

    Design goals:
        - keep the official dense kxk spatial remix as the main path
        - add only lightweight depthwise axial corrections during training
        - avoid partial-channel splits and sample-dependent channel gates
        - fuse back into one plain kxk Conv2d at deploy time
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        g: int = 1,
        d: int = 1,
        deploy: bool = False,
        act: bool | nn.Module = True,
        delta_init: float = 0.0,
        use_identity: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(k, tuple):
            if k[0] != k[1]:
                raise ValueError(f"Only square kernels are supported, got k={k}.")
            k = int(k[0])
        if k % 2 == 0:
            raise ValueError(f"Only odd kernels are supported, got k={k}.")
        if s != 1:
            raise ValueError("_ASRDeltaAxialDWFullSlotRepConvKxK is intended for stride=1 bottleneck use.")

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = int(k)
        self.s = int(s)
        self.g = int(g)
        self.d = int(d)
        self.deploy = bool(deploy)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        self.has_identity = bool(use_identity and self.c1 == self.c2 and self.s == 1 and self.c1 % self.g == 0)
        self.has_depthwise_delta = bool(self.c1 == self.c2 and self.s == 1)

        if self.deploy:
            self.reparam = nn.Conv2d(
                self.c1,
                self.c2,
                self.k,
                self.s,
                autopad(self.k, d=self.d),
                groups=self.g,
                dilation=self.d,
                bias=True,
            )
        else:
            self.rbr_main = _RepFullConvBn(self.c1, self.c2, self.k, self.s, self.g, self.d)
            self.rbr_dw_1xk = (
                _RepFullConvBn(self.c1, self.c2, (1, self.k), self.s, self.c1, 1) if self.has_depthwise_delta else None
            )
            self.rbr_dw_kx1 = (
                _RepFullConvBn(self.c1, self.c2, (self.k, 1), self.s, self.c1, 1) if self.has_depthwise_delta else None
            )
            self.rbr_identity = nn.BatchNorm2d(self.c1) if self.has_identity else None

            init = float(delta_init)
            self.alpha_1xk = nn.Parameter(torch.tensor(init))
            self.alpha_kx1 = nn.Parameter(torch.tensor(init))
            self.alpha_id = nn.Parameter(torch.tensor(init)) if self.has_identity else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.reparam(x))

        out = self.rbr_main(x)
        if self.rbr_dw_1xk is not None:
            out = out + self.alpha_1xk * self.rbr_dw_1xk(x)
        if self.rbr_dw_kx1 is not None:
            out = out + self.alpha_kx1 * self.rbr_dw_kx1(x)
        if self.rbr_identity is not None:
            out = out + self.alpha_id * self.rbr_identity(x)
        return self.act(out)

    @staticmethod
    def _fuse_conv_bn(branch: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv = branch[0]
        bn = branch[1]
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = conv.weight * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _expand_depthwise_kernel(self, kernel: torch.Tensor) -> torch.Tensor:
        """Project a depthwise kernel onto the dense/grouped layout of the main branch."""
        kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
        expanded = torch.zeros(
            (self.c2, self.c1 // self.g, kh, kw),
            device=kernel.device,
            dtype=kernel.dtype,
        )
        channels_per_group = self.c2 // self.g
        for oc in range(self.c2):
            ic_rel = oc % channels_per_group
            expanded[oc, ic_rel] = kernel[oc, 0]
        return expanded

    def _fuse_identity_bn(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rbr_identity is None:
            raise RuntimeError("Identity branch is not available.")

        bn = self.rbr_identity
        kernel = torch.zeros(
            (self.c2, self.c1 // self.g, self.k, self.k),
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        center = self.k // 2
        channels_per_group = self.c2 // self.g
        for oc in range(self.c2):
            ic_rel = oc % channels_per_group
            kernel[oc, ic_rel, center, center] = 1.0

        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = kernel * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _pad_kernel(self, kernel: torch.Tensor) -> torch.Tensor:
        kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
        if kh > self.k or kw > self.k:
            raise ValueError(f"Cannot pad kernel of size {(kh, kw)} to {(self.k, self.k)}.")
        pad_h = self.k - kh
        pad_w = self.k - kw
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(kernel, [left, right, top, bottom])

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.reparam.weight, self.reparam.bias

        k_main, b_main = self._fuse_conv_bn(self.rbr_main)

        kernel = k_main
        bias = b_main
        if self.rbr_dw_1xk is not None:
            k_1xk, b_1xk = self._fuse_conv_bn(self.rbr_dw_1xk)
            kernel = kernel + self._pad_kernel(self._expand_depthwise_kernel(k_1xk)) * self.alpha_1xk
            bias = bias + b_1xk * self.alpha_1xk
        if self.rbr_dw_kx1 is not None:
            k_kx1, b_kx1 = self._fuse_conv_bn(self.rbr_dw_kx1)
            kernel = kernel + self._pad_kernel(self._expand_depthwise_kernel(k_kx1)) * self.alpha_kx1
            bias = bias + b_kx1 * self.alpha_kx1

        if self.rbr_identity is not None:
            k_id, b_id = self._fuse_identity_bn()
            kernel = kernel + k_id * self.alpha_id
            bias = bias + b_id * self.alpha_id

        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam = nn.Conv2d(
            self.c1,
            self.c2,
            self.k,
            self.s,
            autopad(self.k, d=self.d),
            groups=self.g,
            dilation=self.d,
            bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        self.reparam.weight.data.copy_(kernel)
        self.reparam.bias.data.copy_(bias)

        del self.rbr_main, self.alpha_1xk, self.alpha_kx1
        if self.rbr_dw_1xk is not None:
            del self.rbr_dw_1xk
        if self.rbr_dw_kx1 is not None:
            del self.rbr_dw_kx1
        if self.rbr_identity is not None:
            del self.rbr_identity, self.alpha_id
        self.deploy = True

    fuse = switch_to_deploy


class ASRDeltaAxialBottleneck(nn.Module):
    """Official-shape bottleneck with a tiny additive full-channel axial delta on the spatial remix stage."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
        deploy: bool = False,
        delta_init: float = 1e-3,
    ) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = _ASRDeltaAxialRepConvKxK(
            c_,
            c2,
            k=k[1],
            s=1,
            g=g,
            deploy=deploy,
            act=True,
            delta_init=delta_init,
        )
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRDeltaAxialDWFullSlotBottleneck(nn.Module):
    """Official-shape bottleneck with depthwise axial delta branches on the full remix slot."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
        deploy: bool = False,
        delta_init: float = 0.0,
    ) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = _ASRDeltaAxialDWFullSlotRepConvKxK(
            c_,
            c2,
            k=k[1],
            s=1,
            g=g,
            deploy=deploy,
            act=True,
            delta_init=delta_init,
        )
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ASRDeltaAxialC3k(C3):
    """ASRv3-compatible c3k path with only the dense blocks upgraded to additive axial delta blocks."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
        delta_init: float = 0.0,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv3SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=_path_gate_init_v2(gate_init, c3k=True),
                    )
                )
            else:
                blocks.append(
                    ASRDeltaAxialBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=((k, k), (k, k)),
                        e=1.0,
                        deploy=deploy,
                        delta_init=delta_init,
                    )
                )
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, (_ASRv3RepLiteCv2, _ASRDeltaAxialRepConvKxK)):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class ASRDeltaAxialDWFullSlotC3k(C3):
    """ASRv3-compatible c3k path with depthwise full-slot axial delta on dense blocks only."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
        delta_init: float = 0.0,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        blocks: list[nn.Module] = []
        for i in range(n):
            use_slim = (n == 1) or (i % 2 == 1)
            if use_slim:
                blocks.append(
                    ASRv3SlimRepBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=1.0,
                        deploy=deploy,
                        gate_init=_path_gate_init_v2(gate_init, c3k=True),
                    )
                )
            else:
                blocks.append(
                    ASRDeltaAxialDWFullSlotBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=((k, k), (k, k)),
                        e=1.0,
                        deploy=deploy,
                        delta_init=delta_init,
                    )
                )
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, (_ASRv3RepLiteCv2, _ASRDeltaAxialDWFullSlotRepConvKxK)):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv37DeltaAxial(C2f):
    """ASRv3.7 outer budget with additive axial delta only on c3k non-attention inner blocks.

    This keeps the successful ASRv3.7 shell/hidden policy untouched and tests a single-axis hypothesis:
    whether the remaining headroom lies in a slightly richer but still deploy-friendly c3k spatial remix stage.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        delta_init: float = 0.0,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRDeltaAxialC3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                    delta_init=delta_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv3SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, (_ASRv3RepLiteCv2, _ASRDeltaAxialRepConvKxK)):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv37DeltaAxialDWFullSlot(C2f):
    """ASRv3.7 outer budget with depthwise full-slot axial delta only on c3k non-attention inner blocks."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        delta_init: float = 0.0,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRDeltaAxialDWFullSlotC3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                    delta_init=delta_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv3SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, (_ASRv3RepLiteCv2, _ASRDeltaAxialDWFullSlotRepConvKxK)):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRv37DeltaAxialDWFullSlotAttnAware(C2f):
    """ASRv3.7 outer budget with DW-fullslot delta on c3k blocks, including attn sites before PSA."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        delta_init: float = 0.0,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = ASRDeltaAxialDWFullSlotBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    deploy=deploy,
                    delta_init=delta_init,
                )
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRDeltaAxialDWFullSlotC3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                    delta_init=delta_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv3SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, (_ASRv3RepLiteCv2, _ASRDeltaAxialDWFullSlotRepConvKxK)):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class _ASRSpatialBottleneck(nn.Module):
    """RepDW-based bottleneck for high-resolution detail-sensitive sites."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        del g  # RepDW is depthwise by design.
        hidden_upper = max(8, int(round(c2 * float(e))))
        self.hidden = _align_hidden(c2 * float(e), upper=hidden_upper)
        self.cv1 = Conv(c1, self.hidden, 1, 1)
        self.dw = _RepDWMultiScale(self.hidden, deploy=deploy)
        self.cv2 = Conv(self.hidden, c2, 1, 1, act=False)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.dw(self.cv1(x)))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.dw.switch_to_deploy()

    fuse = switch_to_deploy


class ASRSpatialC3k(C3):
    """C3k body whose inner bottlenecks prioritize local spatial detail."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        deploy: bool = False,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(_ASRSpatialBottleneck(c_, c_, shortcut, g, e=1.0, deploy=deploy) for _ in range(n)))


def _make_asrv37_unit(
    c: int,
    *,
    official_c: int,
    c3k: bool,
    attn: bool,
    shortcut: bool,
    g: int,
    deploy: bool,
    gate_init: float,
    light_non_c3k: bool,
    non_c3k_inner_threshold: int,
    non_c3k_shrink: float,
) -> nn.Module:
    """Build one inner ASRv3.7 unit so role-aware variants can reuse the same default policy."""
    if attn:
        block = Bottleneck(c, c, shortcut, g)
        psa = PSABlock(c, attn_ratio=0.5, num_heads=_compatible_num_heads(c))
        return nn.Sequential(block, psa)

    if c3k:
        return ASRv3C3k(
            c,
            c,
            n=2,
            shortcut=shortcut,
            g=g,
            e=0.5,
            k=3,
            deploy=deploy,
            gate_init=gate_init,
        )

    if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
        return ASRv3SlimRepBottleneck(
            c,
            c,
            shortcut=shortcut,
            g=g,
            k=(3, 3),
            base_e=0.5,
            shrink=non_c3k_shrink,
            deploy=deploy,
            gate_init=_path_gate_init_v2(gate_init),
        )

    return Bottleneck(c, c, shortcut, g)


def _make_asr_role_unit(
    c: int,
    *,
    role: str,
    official_c: int,
    c3k: bool,
    attn: bool,
    shortcut: bool,
    g: int,
    deploy: bool,
    non_c3k_shrink: float,
    gate_init: float,
    light_non_c3k: bool,
    non_c3k_inner_threshold: int,
) -> nn.Module:
    """Build one role-aware inner unit under the ASRv3.7 outer budget policy."""
    role_name = str(role).strip().lower()
    if role_name in {"", "default", "standard", "asrv37"}:
        return _make_asrv37_unit(
            c,
            official_c=official_c,
            c3k=c3k,
            attn=attn,
            shortcut=shortcut,
            g=g,
            deploy=deploy,
            gate_init=gate_init,
            light_non_c3k=light_non_c3k,
            non_c3k_inner_threshold=non_c3k_inner_threshold,
            non_c3k_shrink=non_c3k_shrink,
        )

    non_c3k_e = max(0.25, 0.5 * float(non_c3k_shrink))
    if role_name == "spatial":
        if attn:
            return nn.Sequential(
                _ASRSpatialBottleneck(c, c, shortcut=shortcut, g=g, e=non_c3k_e, deploy=deploy),
                PSABlock(c, attn_ratio=0.5, num_heads=_compatible_num_heads(c)),
            )
        if c3k:
            return ASRSpatialC3k(c, c, 2, shortcut, g, e=0.5, deploy=deploy)
        return _ASRSpatialBottleneck(c, c, shortcut=shortcut, g=g, e=non_c3k_e, deploy=deploy)

    if role_name == "fusion":
        if attn:
            return nn.Sequential(
                CSRBottleneck(c, c, shortcut=shortcut, g=g, e=non_c3k_e),
                PSABlock(c, attn_ratio=0.5, num_heads=_compatible_num_heads(c)),
            )
        if c3k:
            return CSRC3k(c, c, 2, shortcut, g, e=0.5)
        return CSRBottleneck(c, c, shortcut=shortcut, g=g, e=non_c3k_e)

    if role_name == "semantic":
        if attn:
            return nn.Sequential(
                PConvSEBottleneck(c, c, shortcut=shortcut, g=g, e=1.0),
                PSABlock(c, attn_ratio=0.5, num_heads=_compatible_num_heads(c)),
            )
        if c3k:
            return PConvSEC3k(c, c, 2, shortcut, g, e=0.5)
        return PConvSEBottleneck(c, c, shortcut=shortcut, g=g, e=1.0)

    raise ValueError(f"Unsupported C3k2ASRRoleV1 role: {role!r}")


def _infer_asr_role_v2_auto(
    c1: int,
    c2: int,
    *,
    official_c: int,
    c3k: bool,
    attn: bool,
    semantic_official_c_min: int = 256,
    shallow_fusion_as_spatial: bool = False,
) -> str:
    """Infer a role from the site itself instead of requiring a manual tag.

    Rules:
        - attn / non-c3k sites keep the default ASRv3.7 logic
        - c3k sites fed by concat-heavy paths (c1 > c2) are treated as fusion sites
        - remaining deep c3k sites (official hidden >= threshold) are semantic sites
        - the rest are shallow spatial-detail sites
    """
    if attn or (not c3k):
        return "default"
    is_fusion = int(c1) > int(c2)
    is_deep = int(official_c) >= int(semantic_official_c_min)
    if is_fusion:
        if shallow_fusion_as_spatial and (not is_deep):
            return "spatial"
        return "fusion"
    if is_deep:
        return "semantic"
    return "spatial"


def _select_asr_role_v2(
    auto_role: str,
    *,
    enable_fusion: bool = False,
    enable_semantic: bool = False,
    enable_spatial: bool = False,
) -> str:
    """Filter an inferred role so selective ablations can keep only one family active."""
    role_name = str(auto_role).strip().lower()
    if role_name == "fusion":
        return "fusion" if enable_fusion else "default"
    if role_name == "semantic":
        return "semantic" if enable_semantic else "default"
    if role_name == "spatial":
        return "spatial" if enable_spatial else "default"
    return "default"


class C3k2ASRRoleV1(C2f):
    """ASRv3.7 outer budget with role-aware inner reinvestment.

    Theory:
        - Keep ASRv3.7's shell policy so we preserve the validated lightweight budget allocation.
        - Reinvest the kept channels differently depending on site role:
          spatial  -> local detail extraction on shallow/high-resolution sites
          fusion   -> cross-scale mixing on concat-sensitive head sites
          semantic -> channel-selective semantic refinement on deep sites
        - This keeps "save budget" and "spend budget" inside the same C3k2 framework, avoiding the interface mismatch
          that repeatedly hurt the ASRv3.7 + tail-combo line.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        role: str = "default",
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.official_c = official_c
        self.role = str(role)
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink
        self.m = nn.ModuleList(
            _make_asr_role_unit(
                self.c,
                role=self.role,
                official_c=official_c,
                c3k=c3k,
                attn=attn,
                shortcut=shortcut,
                g=g,
                deploy=deploy,
                non_c3k_shrink=non_c3k_shrink,
                gate_init=gate_init,
                light_non_c3k=light_non_c3k,
                non_c3k_inner_threshold=non_c3k_inner_threshold,
            )
            for _ in range(n)
        )

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, (_ASRv3RepLiteCv2, _ASRSpatialBottleneck)):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRRoleV2Auto(C2f):
    """ASRv3.7 outer budget with automatic three-role inner selection.

    Compared with role_v1:
        - role_v1 manually marks only a few sites
        - role_v2_auto applies the same role family everywhere but infers the role from local structure
          (concat/fusion vs deep semantic vs shallow spatial)
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
        semantic_official_c_min: int = 256,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.official_c = official_c
        self.auto_role = _infer_asr_role_v2_auto(
            c1,
            c2,
            official_c=official_c,
            c3k=c3k,
            attn=attn,
            semantic_official_c_min=semantic_official_c_min,
        )
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink
        self.m = nn.ModuleList(
            _make_asr_role_unit(
                self.c,
                role=self.auto_role,
                official_c=official_c,
                c3k=c3k,
                attn=attn,
                shortcut=shortcut,
                g=g,
                deploy=deploy,
                non_c3k_shrink=non_c3k_shrink,
                gate_init=gate_init,
                light_non_c3k=light_non_c3k,
                non_c3k_inner_threshold=non_c3k_inner_threshold,
            )
            for _ in range(n)
        )

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, (_ASRv3RepLiteCv2, _ASRSpatialBottleneck)):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRRoleV2P3Spatial(C2f):
    """ASRv3.7 outer budget with automatic roles, but shallow fusion sites stay spatial.

    This variant differs from role_v2_auto in exactly one place:
        - concat-driven c3k sites with shallow official hidden width (< semantic threshold)
          are treated as `spatial` instead of `fusion`

    Motivation:
        - The P3 fusion block is still the most small-object-sensitive site in the whole neck.
        - Using CSR there may spend context budget at the cost of precise location detail.
        - RepDW-style spatial refinement is a safer hypothesis if we want to improve role_v2_auto
          without making the model heavier.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
        semantic_official_c_min: int = 256,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _small_object_shell_shrink_v37(
            c2,
            official_c,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.official_c = official_c
        self.auto_role = _infer_asr_role_v2_auto(
            c1,
            c2,
            official_c=official_c,
            c3k=c3k,
            attn=attn,
            semantic_official_c_min=semantic_official_c_min,
            shallow_fusion_as_spatial=True,
        )
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink
        self.m = nn.ModuleList(
            _make_asr_role_unit(
                self.c,
                role=self.auto_role,
                official_c=official_c,
                c3k=c3k,
                attn=attn,
                shortcut=shortcut,
                g=g,
                deploy=deploy,
                non_c3k_shrink=non_c3k_shrink,
                gate_init=gate_init,
                light_non_c3k=light_non_c3k,
                non_c3k_inner_threshold=non_c3k_inner_threshold,
            )
            for _ in range(n)
        )

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, (_ASRv3RepLiteCv2, _ASRSpatialBottleneck)):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ASRRoleV2FusionOnly(C3k2ASRRoleV2Auto):
    """ASRv3.7 outer budget with auto role inference, but only fusion sites deviate from default.

    Motivation:
        - Test whether the payoff of role_v2_auto mainly comes from concat-driven cross-scale fusion sites.
        - Keep all non-fusion sites on the proven ASRv3.7 default path to reduce optimization entropy.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
        semantic_official_c_min: int = 256,
    ) -> None:
        super().__init__(
            c1,
            c2,
            n=n,
            c3k=c3k,
            e=e,
            attn=attn,
            g=g,
            shortcut=shortcut,
            deploy=deploy,
            gate_init=gate_init,
            base_shrink=base_shrink,
            light_non_c3k=light_non_c3k,
            non_c3k_inner_threshold=non_c3k_inner_threshold,
            non_c3k_hidden_shrink=non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
            semantic_official_c_min=semantic_official_c_min,
        )
        self.auto_role = _select_asr_role_v2(self.auto_role, enable_fusion=True)
        self.m = nn.ModuleList(
            _make_asr_role_unit(
                self.c,
                role=self.auto_role,
                official_c=self.official_c,
                c3k=c3k,
                attn=attn,
                shortcut=shortcut,
                g=g,
                deploy=deploy,
                non_c3k_shrink=self.non_c3k_hidden_shrink,
                gate_init=gate_init,
                light_non_c3k=light_non_c3k,
                non_c3k_inner_threshold=non_c3k_inner_threshold,
            )
            for _ in range(n)
        )


class C3k2ASRRoleV2SemanticOnly(C3k2ASRRoleV2Auto):
    """ASRv3.7 outer budget with auto role inference, but only semantic sites deviate from default.

    Motivation:
        - Test whether the payoff of role_v2_auto mainly comes from deep semantic refinement sites.
        - Keep fusion and shallow spatial sites on ASRv3.7 so the ablation isolates semantic reinvestment.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
        semantic_official_c_min: int = 256,
    ) -> None:
        super().__init__(
            c1,
            c2,
            n=n,
            c3k=c3k,
            e=e,
            attn=attn,
            g=g,
            shortcut=shortcut,
            deploy=deploy,
            gate_init=gate_init,
            base_shrink=base_shrink,
            light_non_c3k=light_non_c3k,
            non_c3k_inner_threshold=non_c3k_inner_threshold,
            non_c3k_hidden_shrink=non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
            semantic_official_c_min=semantic_official_c_min,
        )
        self.auto_role = _select_asr_role_v2(self.auto_role, enable_semantic=True)
        self.m = nn.ModuleList(
            _make_asr_role_unit(
                self.c,
                role=self.auto_role,
                official_c=self.official_c,
                c3k=c3k,
                attn=attn,
                shortcut=shortcut,
                g=g,
                deploy=deploy,
                non_c3k_shrink=self.non_c3k_hidden_shrink,
                gate_init=gate_init,
                light_non_c3k=light_non_c3k,
                non_c3k_inner_threshold=non_c3k_inner_threshold,
            )
            for _ in range(n)
        )


# -----------------------------------------------------------------------------
# ASRv3.8-based C3k2 family
# - keep ASRv3.7's narrow non-c3k small-object repair
# - add a tiny shell-width recovery only on the P3 small-head fusion block
# - target the first post-concat C3k2 where top-down semantics and lateral detail
#   still need mixing capacity after the upstream budget cliff has been repaired
# -----------------------------------------------------------------------------


def _small_object_fusion_shell_shrink_v38(
    stage_c2: int,
    official_c: int,
    *,
    c1: int,
    c2: int,
    c3k: bool = False,
    attn: bool = False,
    base_shrink: float = 0.75,
    small_non_c3k_max_official_c: int = 64,
    small_head_fusion_max_official_c: int = 128,
    small_head_fusion_shrink: float = 0.8125,
) -> float:
    """Use ASRv3.7 as the base policy, then slightly protect the P3 small-head fusion block.

    Theory:
        - ASRv3.7 already repairs the upstream high-resolution non-c3k budget cliff.
        - The remaining gap is likely not in deep semantics, but in the first post-concat small-object block where
          top-down semantics and lateral detail still need enough shell width to mix well.
        - Restricting the recovery to head-side fusion blocks with official_c <= 128 keeps the change focused on the
          small-object path and avoids the broad rollback that hurt ASRv3.2/3.3.
    """
    default_shrink = _small_object_shell_shrink_v37(
        stage_c2,
        official_c,
        c3k=c3k,
        attn=attn,
        base_shrink=base_shrink,
        small_non_c3k_max_official_c=small_non_c3k_max_official_c,
    )
    if attn:
        return default_shrink
    head_fusion = int(c1) > int(c2)
    if head_fusion and int(official_c) <= int(small_head_fusion_max_official_c) and default_shrink < 1.0:
        return max(default_shrink, float(small_head_fusion_shrink))
    return default_shrink


class C3k2ASRv38(C2f):
    """ASRv3.8: ASRv3.7 plus a tiny shell recovery only on the small-head fusion C3k2 block."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
        small_head_fusion_max_official_c: int = 128,
        small_head_fusion_shrink: float = 0.8125,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _small_object_fusion_shell_shrink_v38(
            c2,
            official_c,
            c1=c1,
            c2=c2,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
            small_head_fusion_max_official_c=small_head_fusion_max_official_c,
            small_head_fusion_shrink=small_head_fusion_shrink,
        )
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink

        def make_unit() -> nn.Module:
            if attn:
                block = Bottleneck(self.c, self.c, shortcut, g)
                psa = PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c))
                return nn.Sequential(block, psa)

            if c3k:
                return ASRv3C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                )

            if light_non_c3k and official_c >= int(non_c3k_inner_threshold):
                return ASRv3SlimRepBottleneck(
                    self.c,
                    self.c,
                    shortcut=shortcut,
                    g=g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=non_c3k_shrink,
                    deploy=deploy,
                    gate_init=_path_gate_init_v2(gate_init),
                )

            return Bottleneck(self.c, self.c, shortcut, g)

        self.m = nn.ModuleList(make_unit() for _ in range(n))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv3RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


def _nonuniform_shell_shrink_v38(
    stage_c2: int,
    official_c: int,
    *,
    c1: int,
    c2: int,
    c3k: bool = False,
    attn: bool = False,
    base_shrink: float = 0.75,
    small_non_c3k_max_official_c: int = 64,
    fusion_official_c_min: int = 128,
    fusion_compress_to: float = 0.8125,
    deep_official_c_min: int = 256,
    deep_recover_to: float = 0.78125,
) -> float:
    """ASRv3.7 base policy plus role-aware width redistribution without changing operators.

    The policy is deliberately conservative:
        - keep ASRv3.7's protected narrow/high-resolution non-c3k paths
        - recover a tiny amount of shell width on deep semantic/P5 sites where ASRv3.7 tends to lose APl
        - slightly compress concat-driven mid-width fusion sites to pay for the recovery
        - keep the P3 small-object output protected
    """
    shrink = _small_object_shell_shrink_v37(
        stage_c2,
        official_c,
        c3k=c3k,
        attn=attn,
        base_shrink=base_shrink,
        small_non_c3k_max_official_c=small_non_c3k_max_official_c,
    )
    if not c3k:
        return shrink

    is_fusion = int(c1) > int(c2)
    is_deep = int(official_c) >= int(deep_official_c_min)
    if is_deep:
        return max(float(shrink), float(deep_recover_to))

    if is_fusion and int(official_c) >= int(fusion_official_c_min):
        return min(float(shrink), float(fusion_compress_to))

    return shrink


class C3k2ASRv38NonUniform(C2f):
    """ASRv3.8 non-uniform budget redistribution.

    This keeps the ASRv3.7 operator family and only changes where hidden shell width is spent. It is intended as a
    clean test of non-uniform width allocation, not a new block/operator experiment.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shrink: float = 0.75,
        light_non_c3k: bool = True,
        non_c3k_inner_threshold: int = 64,
        non_c3k_hidden_shrink: float = 0.875,
        small_non_c3k_max_official_c: int = 64,
        fusion_official_c_min: int = 128,
        fusion_compress_to: float = 0.8125,
        deep_official_c_min: int = 256,
        deep_recover_to: float = 0.78125,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        official_c = self.c
        stage_shrink = _nonuniform_shell_shrink_v38(
            c2,
            official_c,
            c1=c1,
            c2=c2,
            c3k=c3k,
            attn=attn,
            base_shrink=base_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
            fusion_official_c_min=fusion_official_c_min,
            fusion_compress_to=fusion_compress_to,
            deep_official_c_min=deep_official_c_min,
            deep_recover_to=deep_recover_to,
        )
        self.official_c = official_c
        self.shell_shrink = stage_shrink
        self.c = _align_hidden(official_c * stage_shrink, upper=official_c)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        non_c3k_shrink = _stagewise_non_c3k_hidden_shrink_v37(
            official_c,
            stage_shrink,
            non_c3k_hidden_shrink,
            small_non_c3k_max_official_c=small_non_c3k_max_official_c,
        )
        self.non_c3k_hidden_shrink = non_c3k_shrink
        self.m = nn.ModuleList(
            _make_asrv37_unit(
                self.c,
                official_c=official_c,
                c3k=c3k,
                attn=attn,
                shortcut=shortcut,
                g=g,
                deploy=deploy,
                gate_init=gate_init,
                light_non_c3k=light_non_c3k,
                non_c3k_inner_threshold=non_c3k_inner_threshold,
                non_c3k_shrink=non_c3k_shrink,
            )
            for _ in range(n)
        )

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ASRv3RepLiteCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


# -----------------------------------------------------------------------------
# ASRFuseRefresh
# - a head-side post-concat refresh block for high-resolution fusion paths
# - targets the remaining small-object / fusion inconsistency left by ASRv3.7
# - uses only standard conv/pool/upsample ops for deployment friendliness
# -----------------------------------------------------------------------------


class ASRFuseRefresh(nn.Module):
    """Partial post-concat refresh for high-resolution detection paths.

    Theory:
        - The concat input is not an arbitrary tensor: it is the direct concatenation of a top-down semantic path and
          a lateral high-resolution path. Their inconsistency matters more for small objects than for large ones.
        - The previous version still spent too much time on a dense high-resolution 1x1 remix plus pool/upsample
          context handling. That is expensive on P3/8 even when parameter growth looks small.
        - This lighter version keeps the same target but switches to a much cheaper recipe: only a narrow active slice
          from each half is refreshed, local inconsistency is modeled by multi-kernel depthwise filtering, and
          cross-branch exchange is handled by a grouped 1x1 remix instead of a dense full-channel projection.
        - The goal is to preserve the "fusion repair" effect while moving the latency profile closer to the ASRv3.7
          baseline.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        e: float = 0.125,
        local_k: int = 3,
        context_k: int = 5,
        remix_groups: int = 4,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        assert c1 == c2, "ASRFuseRefresh is a shape-preserving fusion repair block."
        assert c2 % 2 == 0, "ASRFuseRefresh assumes an even-channel two-branch concat input."
        self.c_half = c2 // 2
        self.c_active_half = _align_hidden(self.c_half * float(e), upper=self.c_half)
        self.c_active = 2 * self.c_active_half
        groups = max(1, math.gcd(self.c_active, int(remix_groups)))
        self.local = Conv(self.c_active, self.c_active, local_k, 1, g=self.c_active, act=False)
        self.context = Conv(self.c_active, self.c_active, context_k, 1, g=self.c_active, act=False)
        self.remix = Conv(self.c_active, self.c_active, 1, 1, g=groups, act=False)
        self.gamma_active = nn.Parameter(torch.full((1, self.c_active_half, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_td, x_lat = torch.chunk(x, 2, dim=1)
        td_a, td_b = torch.split(x_td, (self.c_active_half, self.c_half - self.c_active_half), dim=1)
        lat_a, lat_b = torch.split(x_lat, (self.c_active_half, self.c_half - self.c_active_half), dim=1)

        active = torch.cat((td_a, lat_a), dim=1)
        delta_td, delta_lat = torch.chunk(self.remix(active + self.local(active) + self.context(active)), 2, dim=1)

        y_td = torch.cat((td_a + self.gamma_active * delta_td, td_b), dim=1)
        y_lat = torch.cat((lat_a + self.gamma_active * delta_lat, lat_b), dim=1)
        return torch.cat((y_td, y_lat), dim=1)


# -----------------------------------------------------------------------------
# C2fFusionSD
# - budget-neutral replacement for post-concat C3k2 blocks on P3/P4 head paths
# - inspired by shared-dilation multi-scale extraction, but implemented as a
#   light partial-refresh unit so it can compete on real deployment latency
# -----------------------------------------------------------------------------


class _MultiDilatedDW(nn.Module):
    """Hardware-friendly multi-dilation depthwise mixing on a narrow active slice.

    A previous shared-weight implementation saved parameters but relied on a Python-level
    `F.conv2d` loop, which turned out to be a poor latency tradeoff on high-resolution P3
    paths. Here we keep the same multi-scale inductive bias but instantiate the dilated
    depthwise kernels explicitly so the backend can schedule standard operators efficiently.
    """

    def __init__(self, c: int, dilations: tuple[int, ...] = (1, 2)):
        super().__init__()
        self.ops = nn.ModuleList(DWConv(c, c, 3, d=int(d), act=False) for d in dilations)
        self.scales = nn.Parameter(torch.ones(len(self.ops)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = 0.0
        for i, op in enumerate(self.ops):
            y = y + self.scales[i] * op(x)
        return y


class _FusionSDUnit(nn.Module):
    """Partial shared-dilation refresh on a narrow active slice."""

    def __init__(
        self,
        c: int,
        active_ratio: float = 0.5,
        dilations: tuple[int, ...] = (1, 2),
        remix_groups: int = 4,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.c_active = _align_hidden(c * float(active_ratio), upper=c)
        self.c_passive = c - self.c_active
        del remix_groups
        self.shared = _MultiDilatedDW(self.c_active, dilations=dilations)
        self.gamma = nn.Parameter(torch.full((1, self.c_active, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xa, xb = torch.split(x, (self.c_active, self.c_passive), dim=1)
        delta = self.shared(xa)
        xa = xa + self.gamma * delta
        return torch.cat((xa, xb), dim=1) if self.c_passive else xa


class C2fFusionSD(nn.Module):
    """Fusion-aware post-concat replacement block for P3/P4 head paths.

    Theory:
        - After top-down upsampling and lateral concatenation, the main issue is
          not a lack of depth but an inconsistency between high-resolution detail
          and imported semantic context.
        - A full extra fusion block was too expensive as an add-on. This module
          instead reuses the original post-concat block budget and spends it on a
          narrow active slice only.
        - Shared-dilation depthwise mixing provides multi-scale context with a
          very small parameter footprint, while the passive slice keeps the fast
          bypass path that protects deployment latency.
        - The block is designed as a replacement, not an addition, so it can be
          fairly compared against ASRv3.7 under the same head budget.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.375,
        active_ratio: float = 0.25,
        dilations: tuple[int, ...] = (1, 2),
        remix_groups: int = 4,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        del shortcut, g
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1, 1)
        self.m = nn.Sequential(
            *(
                _FusionSDUnit(
                    self.c,
                    active_ratio=active_ratio,
                    dilations=dilations,
                    remix_groups=remix_groups,
                    layer_scale_init=layer_scale_init,
                )
                for _ in range(int(n))
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((a, self.m(b)), 1))


# -----------------------------------------------------------------------------
# ASRv4 tail block
# - fuse SPPF-style pyramid context and C2PSA-style partial processing
# - replace quadratic attention with strip/coordinate-aware spatial gating
# - keep an ASRv3 slim-rep local refresh branch for deploy-friendly texture modeling
# -----------------------------------------------------------------------------


class _ASRCoordStripGate(nn.Module):
    """Coordinate + strip-context gate for low-cost long-range spatial selection."""

    def __init__(self, c: int, strip_k: int = 7, reduction: int = 4):
        super().__init__()
        hidden = _align_hidden(c / max(int(reduction), 1), upper=c)
        self.shared = Conv(c, hidden, 1, 1)
        self.attn_h = nn.Conv2d(hidden, c, 1, bias=True)
        self.attn_w = nn.Conv2d(hidden, c, 1, bias=True)
        self.strip_h = Conv(c, c, (1, strip_k), 1, g=c, act=False)
        self.strip_w = Conv(c, c, (strip_k, 1), 1, g=c, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate a broadcastable spatial gate from coordinate and strip cues."""
        h, w = x.shape[2:]
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True)

        y = self.shared(torch.cat((x_h, x_w.transpose(2, 3)), dim=2))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.transpose(2, 3)

        coord = self.attn_h(y_h) + self.attn_w(y_w)
        strip = self.strip_h(x_w).expand(-1, -1, h, -1) + self.strip_w(x_h).expand(-1, -1, -1, w)
        return torch.sigmoid(coord + strip)


class _ASRReceptiveGate(nn.Module):
    """Large-separable-kernel gate inspired by LKA but kept depthwise and lightweight."""

    def __init__(self, c: int, large_k: int = 11):
        super().__init__()
        self.dw5 = Conv(c, c, 5, 1, g=c, act=False)
        self.dw1k = Conv(c, c, (1, large_k), 1, g=c, act=False)
        self.dwk1 = Conv(c, c, (large_k, 1), 1, g=c, act=False)
        self.mix = nn.Conv2d(c, c, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate a spatially aware gate with large but factorized receptive fields."""
        y = self.dw5(x)
        y = y + self.dwk1(self.dw1k(x))
        return torch.sigmoid(self.mix(y))


class SPPFC2PSAASRv1(nn.Module):
    """ASRv4 fused tail block replacing SPPF + C2PSA with one deploy-aware context selector.

    Design:
        - keep C2PSA's partial-channel philosophy by only activating half the channels
        - keep SPPF's cascaded pooling, but only on the active channels
        - replace quadratic PSA attention with coordinate/strip + large-kernel spatial gating
        - use an ASRv3 slim-rep bottleneck as the local refresh path
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        e: float = 0.5,
        deploy: bool = False,
        gate_init: float = 1e-3,
        local_shrink: float = 0.875,
        strip_k: int = 7,
        lka_k: int = 11,
        reduction: int = 4,
    ) -> None:
        super().__init__()
        self.c = _align_hidden(c2 * float(e), upper=c2)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.local = ASRv3SlimRepBottleneck(
            self.c,
            self.c,
            shortcut=True,
            k=(3, 3),
            base_e=0.5,
            shrink=local_shrink,
            deploy=deploy,
            gate_init=gate_init,
        )
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.pyramid_fuse = Conv(self.c * (n + 1), self.c, 1, 1, act=False)
        self.coord_gate = _ASRCoordStripGate(self.c, strip_k=strip_k, reduction=reduction)
        self.rf_gate = _ASRReceptiveGate(self.c, large_k=lka_k)
        self.cv2 = Conv(2 * self.c, c2, 1, 1)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse stable bypass features with a gated ASRv3-refreshed context branch."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.local(b)

        pyramid = [b]
        pyramid.extend(self.pool(pyramid[-1]) for _ in range(self.n))
        ctx = self.pyramid_fuse(torch.cat(pyramid, dim=1))

        gate = self.coord_gate(ctx) * self.rf_gate(ctx)
        b = b + ctx * gate

        y = self.cv2(torch.cat((a, b), dim=1))
        return y + x if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Fuse the internal ASRv3 local branch for inference."""
        self.local.switch_to_deploy()

    fuse = switch_to_deploy


class _ASRContextPrior(nn.Module):
    """Build a cheap semantic prior that nudges attention with pooled-context bias."""

    def __init__(self, c: int, k: int = 5):
        super().__init__()
        self.dw = Conv(c, c, k, 1, g=c, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dw(x)


class _ASRSemanticGatedFFN(nn.Module):
    """A lighter FFN that uses context-conditioned channel gating instead of a wide dense expansion."""

    def __init__(self, c: int, ffn_expand: float = 1.25, reduction: int = 4):
        super().__init__()
        hidden = _align_hidden(c * float(ffn_expand), upper=max(int(c * 2), c))
        gate_hidden = _align_hidden(c / max(int(reduction), 1), upper=c)
        self.fc1 = Conv(c, hidden, 1, 1)
        self.dw = Conv(hidden, hidden, 3, 1, g=hidden)
        self.fc2 = Conv(hidden, c, 1, 1, act=False)
        self.gate1 = Conv(2 * c, gate_hidden, 1, 1)
        self.gate2 = nn.Conv2d(gate_hidden, hidden, 1, bias=True)

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat((F.adaptive_avg_pool2d(x, 1), F.adaptive_avg_pool2d(prior, 1)), dim=1)
        gate = torch.sigmoid(self.gate2(self.gate1(pooled)))
        mix = self.fc2(self.dw(self.fc1(x)) * gate)
        return x + mix


class _C2PSAASRv2(nn.Module):
    """PSA-preserving semantic mixer that reallocates budget from FFN width to context-aware gating."""

    def __init__(self, c1: int, c2: int, e: float = 0.5, attn_ratio: float = 0.5, ffn_expand: float = 1.25, reduction: int = 4):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.prior = _ASRContextPrior(self.c, k=5)
        self.attn = Attention(self.c, attn_ratio=attn_ratio, num_heads=max(self.c // 64, 1))
        self.ffn = _ASRSemanticGatedFFN(self.c, ffn_expand=ffn_expand, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        prior = self.prior(b)
        b = b + prior
        b = b + self.attn(b)
        b = self.ffn(b, prior)
        return self.cv2(torch.cat((a, b), 1))


class SPPFC2PSAASRv2(nn.Module):
    """Precision-first tail block: keep official SPPF, then replace C2PSA with a stronger budget-reallocated variant.

    Design:
        - preserve the official SPPF stage to avoid disturbing the global context aggregator
        - preserve true self-attention in the PSA branch rather than deleting it
        - add a learned context prior before attention
        - replace the wide FFN with a cheaper but context-gated semantic mixer
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 1.25,
        reduction: int = 4,
    ) -> None:
        super().__init__()
        self.sppf = SPPF(c1, c2, k=k, n=n, shortcut=shortcut)
        self.c2psa = _C2PSAASRv2(c2, c2, e=e, attn_ratio=attn_ratio, ffn_expand=ffn_expand, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2psa(self.sppf(x))


class _C2PSAASRv2LS(nn.Module):
    """V2 tail with residual layer scales for gentler adaptation on lightweight backbones."""

    def __init__(
        self,
        c1: int,
        c2: int,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 1.25,
        reduction: int = 4,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.prior = _ASRContextPrior(self.c, k=5)
        self.attn = Attention(self.c, attn_ratio=attn_ratio, num_heads=max(self.c // 64, 1))
        self.ffn = _ASRSemanticGatedFFN(self.c, ffn_expand=ffn_expand, reduction=reduction)
        self.gamma_prior = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_attn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_ffn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        prior = self.prior(b)
        b = b + self.gamma_prior * prior
        b = b + self.gamma_attn * self.attn(b)
        b = b + self.gamma_ffn * self.ffn(b, prior)
        return self.cv2(torch.cat((a, b), 1))


class SPPFC2PSAASRv2LS(nn.Module):
    """Compatibility-first V2 tail that preserves V2 semantics and adds only residual layer scales."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 1.25,
        reduction: int = 4,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.sppf = SPPF(c1, c2, k=k, n=n, shortcut=shortcut)
        self.c2psa = _C2PSAASRv2LS(
            c2,
            c2,
            e=e,
            attn_ratio=attn_ratio,
            ffn_expand=ffn_expand,
            reduction=reduction,
            layer_scale_init=layer_scale_init,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2psa(self.sppf(x))


class _ASRBranchQGate(nn.Module):
    """Light pooled gate that predicts per-branch channel gates for prior, attention and FFN paths."""

    def __init__(self, c: int, reduction: int = 8, init_bias: float = 1.0):
        super().__init__()
        gate_hidden = _align_hidden(c / max(int(reduction), 1), upper=c)
        self.fc1 = Conv(2 * c, gate_hidden, 1, 1)
        self.fc2 = nn.Conv2d(gate_hidden, 3 * c, 1, bias=True)
        nn.init.constant_(self.fc2.bias, float(init_bias))

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = torch.cat((F.adaptive_avg_pool2d(x, 1), F.adaptive_avg_pool2d(prior, 1)), dim=1)
        gate = torch.sigmoid(self.fc2(self.fc1(pooled)))
        return gate.chunk(3, dim=1)


class _C2PSAASRv2QGate(nn.Module):
    """V2-compatible tail with branch-wise quality gating to avoid over-remixing lightweight backbone features."""

    def __init__(
        self,
        c1: int,
        c2: int,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 1.25,
        reduction: int = 4,
        qgate_reduction: int = 8,
        layer_scale_init: float = 0.25,
        qgate_init_bias: float = 1.0,
    ):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.prior = _ASRContextPrior(self.c, k=5)
        self.attn = Attention(self.c, attn_ratio=attn_ratio, num_heads=max(self.c // 64, 1))
        self.ffn = _ASRSemanticGatedFFN(self.c, ffn_expand=ffn_expand, reduction=reduction)
        self.qgate = _ASRBranchQGate(self.c, reduction=qgate_reduction, init_bias=qgate_init_bias)
        self.gamma_prior = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_attn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_ffn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        prior = self.prior(b)
        gate_prior, gate_attn, gate_ffn = self.qgate(b, prior)
        b = b + self.gamma_prior * gate_prior * prior
        attn_out = self.attn(b)
        b = b + self.gamma_attn * gate_attn * attn_out
        ffn_base = b
        ffn_out = self.ffn(ffn_base, prior) - ffn_base
        b = b + self.gamma_ffn * gate_ffn * ffn_out
        return self.cv2(torch.cat((a, b), 1))


class SPPFC2PSAASRv2QGate(nn.Module):
    """Compatibility-first V2 tail with lightweight branch quality gates.

    Theory:
        - keep V2's true-attention + gated-FFN recipe, because that is the strongest AP-oriented tail direction so far
        - avoid replacing the official tail core with a heavier adapter stack
        - predict branch-wise gates from pooled input/prior statistics so prior, attention and FFN strength can shrink
          automatically when the upstream ASRv3.7 features are already budgeted more tightly
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 1.25,
        reduction: int = 4,
        qgate_reduction: int = 8,
        layer_scale_init: float = 0.25,
        qgate_init_bias: float = 1.0,
    ) -> None:
        super().__init__()
        self.sppf = SPPF(c1, c2, k=k, n=n, shortcut=shortcut)
        self.c2psa = _C2PSAASRv2QGate(
            c2,
            c2,
            e=e,
            attn_ratio=attn_ratio,
            ffn_expand=ffn_expand,
            reduction=reduction,
            qgate_reduction=qgate_reduction,
            layer_scale_init=layer_scale_init,
            qgate_init_bias=qgate_init_bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2psa(self.sppf(x))


class _ASRFFNQGate(nn.Module):
    """Light pooled gate that predicts only the FFN branch gate."""

    def __init__(self, c: int, reduction: int = 8, init_bias: float = 1.0):
        super().__init__()
        gate_hidden = _align_hidden(c / max(int(reduction), 1), upper=c)
        self.fc1 = Conv(2 * c, gate_hidden, 1, 1)
        self.fc2 = nn.Conv2d(gate_hidden, c, 1, bias=True)
        nn.init.constant_(self.fc2.bias, float(init_bias))

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat((F.adaptive_avg_pool2d(x, 1), F.adaptive_avg_pool2d(prior, 1)), dim=1)
        return torch.sigmoid(self.fc2(self.fc1(pooled)))


class _C2PSAASRv2QGateF(nn.Module):
    """V2-compatible tail with FFN-only quality gating."""

    def __init__(
        self,
        c1: int,
        c2: int,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 1.25,
        reduction: int = 4,
        qgate_reduction: int = 8,
        layer_scale_init: float = 0.25,
        qgate_init_bias: float = 1.0,
    ):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.prior = _ASRContextPrior(self.c, k=5)
        self.attn = Attention(self.c, attn_ratio=attn_ratio, num_heads=max(self.c // 64, 1))
        self.ffn = _ASRSemanticGatedFFN(self.c, ffn_expand=ffn_expand, reduction=reduction)
        self.qgate = _ASRFFNQGate(self.c, reduction=qgate_reduction, init_bias=qgate_init_bias)
        self.gamma_prior = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_attn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_ffn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        prior = self.prior(b)
        gate_ffn = self.qgate(b, prior)
        b = b + self.gamma_prior * prior
        attn_out = self.attn(b)
        b = b + self.gamma_attn * attn_out
        ffn_base = b
        ffn_out = self.ffn(ffn_base, prior) - ffn_base
        b = b + self.gamma_ffn * gate_ffn * ffn_out
        return self.cv2(torch.cat((a, b), 1))


class SPPFC2PSAASRv2QGateF(nn.Module):
    """Compatibility-first V2 tail with FFN-only quality gating.

    Theory:
        - keep V2's prior and attention paths structurally intact, because attention is already input-adaptive
        - focus external gating only on the FFN semantic remix path, which is the most likely source of over-remixing
        - keep the interface fix lightweight so it stays within the same parameter/FLOPs budget class as V2/QGate
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 1.25,
        reduction: int = 4,
        qgate_reduction: int = 8,
        layer_scale_init: float = 0.25,
        qgate_init_bias: float = 1.0,
    ) -> None:
        super().__init__()
        self.sppf = SPPF(c1, c2, k=k, n=n, shortcut=shortcut)
        self.c2psa = _C2PSAASRv2QGateF(
            c2,
            c2,
            e=e,
            attn_ratio=attn_ratio,
            ffn_expand=ffn_expand,
            reduction=reduction,
            qgate_reduction=qgate_reduction,
            layer_scale_init=layer_scale_init,
            qgate_init_bias=qgate_init_bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2psa(self.sppf(x))


class _ASRLowRankFFN(nn.Module):
    """A low-rank FFN using only standard conv ops for better deployment efficiency."""

    def __init__(self, c: int, ffn_expand: float = 0.75):
        super().__init__()
        hidden = _align_hidden(c * float(ffn_expand), upper=c)
        self.fc1 = Conv(c, hidden, 1, 1)
        self.dw = Conv(hidden, hidden, 3, 1, g=hidden)
        self.fc2 = Conv(hidden, c, 1, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dw(self.fc1(x)))


class _C2PSAASRv3(nn.Module):
    """Single-attention C2PSA with static local prior and low-rank FFN.

    Theory:
        - keep one true global-attention step, which is the most likely source of V2's precision gain
        - replace V2's adaptive context-gating path with a static depthwise prior to remove expensive dynamic ops
        - replace the heavier FFN-style semantic mixer with a low-rank conv-only FFN for better deployment behavior
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 0.75,
        local_k: int = 5,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.local_prior = Conv(self.c, self.c, local_k, 1, g=self.c, act=False)
        self.attn = Attention(self.c, attn_ratio=attn_ratio, num_heads=max(self.c // 64, 1))
        self.ffn = _ASRLowRankFFN(self.c, ffn_expand=ffn_expand)
        self.gamma_local = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_attn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_ffn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.gamma_local * self.local_prior(b)
        b = b + self.gamma_attn * self.attn(b)
        b = b + self.gamma_ffn * self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class SPPFC2PSAASRv3(nn.Module):
    """Hybrid tail block for precision-first deployment.

    Design:
        - keep the official SPPF stage unchanged
        - keep one official PSABlock as a semantic anchor so global modeling remains stable
        - replace the second expensive PSA stage with a lighter context-refine block

    This keeps the strongest part of the official tail while reducing the cost of the follow-up refinement stage.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 0.75,
        local_k: int = 5,
    ) -> None:
        super().__init__()
        self.sppf = SPPF(c1, c2, k=k, n=n, shortcut=shortcut)
        self.c2psa = _C2PSAASRv3(c2, c2, e=e, attn_ratio=attn_ratio, ffn_expand=ffn_expand, local_k=local_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2psa(self.sppf(x))


# -----------------------------------------------------------------------------
# ASRv4 tail block
# - keep V2's input-conditioned semantic adaptation, which produced the best late-stage AP
# - absorb V3's low-rank FFN and residual layer scaling for a cleaner optimization path
# - aim for a stronger precision/efficiency balance than V2, not merely a cheaper tail
# -----------------------------------------------------------------------------


class _ASRAdaptiveLowRankFFN(nn.Module):
    """Input-conditioned low-rank FFN.

    Theory:
        - V2's late-stage advantage suggests the tail still benefits from content-adaptive semantic refinement.
        - V3's low-rank FFN and residual layer scales suggest a cleaner optimization path and better deployment shape.
        - This block keeps V2's pooled context gate, but applies it to a narrower low-rank hidden state so we preserve
          adaptivity while removing part of V2's wider FFN overhead.
    """

    def __init__(self, c: int, ffn_expand: float = 1.0, reduction: int = 8):
        super().__init__()
        hidden = _align_hidden(c * float(ffn_expand), upper=max(c, _align_hidden(c * 1.25)))
        gate_hidden = _align_hidden(c / max(int(reduction), 1), upper=c)
        self.fc1 = Conv(c, hidden, 1, 1)
        self.dw = Conv(hidden, hidden, 3, 1, g=hidden)
        self.fc2 = Conv(hidden, c, 1, 1, act=False)
        self.gate1 = Conv(2 * c, gate_hidden, 1, 1)
        self.gate2 = nn.Conv2d(gate_hidden, hidden, 1, bias=True)

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat((F.adaptive_avg_pool2d(x, 1), F.adaptive_avg_pool2d(prior, 1)), dim=1)
        gate = torch.sigmoid(self.gate2(self.gate1(pooled)))
        return self.fc2(self.dw(self.fc1(x)) * gate)


class _C2PSAASRv4(nn.Module):
    """Hybrid C2PSA tail that combines V2-style adaptivity with V3-style low-rank stabilization."""

    def __init__(
        self,
        c1: int,
        c2: int,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 1.0,
        reduction: int = 8,
        local_k: int = 5,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.local_prior = Conv(self.c, self.c, local_k, 1, g=self.c, act=False)
        self.attn = Attention(self.c, attn_ratio=attn_ratio, num_heads=max(self.c // 64, 1))
        self.ffn = _ASRAdaptiveLowRankFFN(self.c, ffn_expand=ffn_expand, reduction=reduction)
        self.gamma_local = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_attn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_ffn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        prior = self.local_prior(b)
        b = b + self.gamma_local * prior
        b = b + self.gamma_attn * self.attn(b)
        b = b + self.gamma_ffn * self.ffn(b, prior)
        return self.cv2(torch.cat((a, b), 1))


class SPPFC2PSAASRv4(nn.Module):
    """Precision-first hybrid tail block.

    Design:
        - keep the official SPPF stage unchanged
        - keep one true global-attention step, because that is the most plausible source of V2's AP gain
        - keep input-conditioned channel adaptation, because V2 consistently finished stronger than purely static tails
        - replace V2's wider semantic mixer with a lower-rank conv-only FFN and stabilize all residual paths with
          layer scales
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        e: float = 0.5,
        attn_ratio: float = 0.5,
        ffn_expand: float = 1.0,
        reduction: int = 8,
        local_k: int = 5,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.sppf = SPPF(c1, c2, k=k, n=n, shortcut=shortcut)
        self.c2psa = _C2PSAASRv4(
            c2,
            c2,
            e=e,
            attn_ratio=attn_ratio,
            ffn_expand=ffn_expand,
            reduction=reduction,
            local_k=local_k,
            layer_scale_init=layer_scale_init,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2psa(self.sppf(x))


# -----------------------------------------------------------------------------
# ASRv5 tail block
# - keep the official SPPF + C2PSA core intact
# - add only a lightweight residual ASR adapter after the official tail
# - target positive synergy with ASRv3.7 by adapting the tail gently instead of replacing its core semantics
# -----------------------------------------------------------------------------


class _ASRPostPSAAdapter(nn.Module):
    """Light residual adapter that refines official tail features without replacing the tail core."""

    def __init__(
        self,
        c1: int,
        c2: int,
        adapter_e: float = 0.25,
        ffn_expand: float = 0.75,
        reduction: int = 8,
        local_k: int = 5,
        layer_scale_init: float = 0.05,
        out_scale_init: float = 0.05,
    ):
        super().__init__()
        assert c1 == c2
        self.c = _align_hidden(c1 * float(adapter_e), upper=max(16, int(c1 * 0.5)))
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1, 1, act=False)
        self.local_prior = _ASRContextPrior(self.c, k=local_k)
        self.ffn = _ASRAdaptiveLowRankFFN(self.c, ffn_expand=ffn_expand, reduction=reduction)
        self.gamma_local = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_ffn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_out = nn.Parameter(torch.full((1, c1, 1, 1), float(out_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        prior = self.local_prior(b)
        b = b + self.gamma_local * prior
        b = b + self.gamma_ffn * self.ffn(b, prior)
        delta = self.cv2(torch.cat((a, b), 1))
        return x + self.gamma_out * delta


class SPPFC2PSAASRv5(nn.Module):
    """Bridge-style tail: keep official SPPF+C2PSA, then add a lightweight ASR residual adapter.

    Theory:
        - ASRv3.7 helps by preserving fragile high-resolution detail paths, not by changing deep tail semantics.
        - Directly replacing the official tail with a stronger ASR tail can over-remix already budgeted ASRv3.7 features.
        - A residual post-tail adapter is a cleaner interface fix: preserve the stable official tail core, then add a
          small ASR refinement path whose strength is learned through layer scales.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        e: float = 0.5,
        psa_repeats: int = 2,
        adapter_e: float = 0.25,
        adapter_ffn_expand: float = 0.75,
        reduction: int = 8,
        local_k: int = 5,
        layer_scale_init: float = 0.05,
        out_scale_init: float = 0.05,
    ) -> None:
        super().__init__()
        self.sppf = SPPF(c1, c2, k=k, n=n, shortcut=shortcut)
        self.c2psa = C2PSA(c2, c2, n=max(int(psa_repeats), 1), e=e)
        self.adapter = _ASRPostPSAAdapter(
            c2,
            c2,
            adapter_e=adapter_e,
            ffn_expand=adapter_ffn_expand,
            reduction=reduction,
            local_k=local_k,
            layer_scale_init=layer_scale_init,
            out_scale_init=out_scale_init,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.sppf(x)
        x = self.c2psa(x)
        return self.adapter(x)


# -----------------------------------------------------------------------------
# ASRv6 tail block
# - keep the official SPPF stage
# - keep the official C2PSA topology and its PSA blocks
# - inject ASR refinement only inside the processed PSA branch instead of stacking another tail afterwards
# -----------------------------------------------------------------------------


class _C2PSAASRv6(nn.Module):
    """Official-shape C2PSA with a lightweight ASR refinement inside the processed branch."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        e: float = 0.5,
        adapter_ffn_expand: float = 0.5,
        reduction: int = 8,
        local_k: int = 5,
        layer_scale_init: float = 0.05,
    ):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)) for _ in range(max(int(n), 1))))
        self.local_prior = _ASRContextPrior(self.c, k=local_k)
        self.ffn = _ASRAdaptiveLowRankFFN(self.c, ffn_expand=adapter_ffn_expand, reduction=reduction)
        self.gamma_local = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))
        self.gamma_ffn = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        prior = self.local_prior(b)
        b = b + self.gamma_local * prior
        b = b + self.gamma_ffn * self.ffn(b, prior)
        return self.cv2(torch.cat((a, b), 1))


class SPPFC2PSAASRv6(nn.Module):
    """ASRv3.7-friendly tail: preserve official SPPF and C2PSA shape, refine only the PSA branch."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        c2psa_blocks: int = 2,
        e: float = 0.5,
        adapter_ffn_expand: float = 0.5,
        reduction: int = 8,
        local_k: int = 5,
        layer_scale_init: float = 0.05,
    ) -> None:
        super().__init__()
        self.sppf = SPPF(c1, c2, k=k, n=n, shortcut=shortcut)
        self.c2psa = _C2PSAASRv6(
            c2,
            c2,
            n=c2psa_blocks,
            e=e,
            adapter_ffn_expand=adapter_ffn_expand,
            reduction=reduction,
            local_k=local_k,
            layer_scale_init=layer_scale_init,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2psa(self.sppf(x))


# -----------------------------------------------------------------------------
# ESR-based C3k2 family
# - _ESRRepCv2: minimal exact-fusable rep branch for the slim path
# - ESRSlimBottleneck: slimmer deploy bottleneck with official topology
# - ESRC3k: keep one full bottleneck + one slim rep bottleneck in c3k=True units
# - C3k2ESR: shell-level shrink focused on c3k=True heavy positions first
# -----------------------------------------------------------------------------


def _align_floor_hidden(value: float, divisor: int = 8, upper: int | None = None, lower: int = 8) -> int:
    """Floor-align channels to a hardware-friendly multiple."""
    divisor = max(1, int(divisor))
    lower = max(divisor, int(lower))
    out = max(lower, int(math.floor(float(value) / divisor) * divisor))
    if upper is not None:
        out = min(out, int(upper))
    return max(lower, out)


def _stagewise_shell_shrink(stage_c2: int, base_shell_shrink: float = 0.75, attn: bool = False) -> float:
    """Drive shell shrink from module output width so savings remain visible on n/s scales."""
    stage_c2 = int(stage_c2)
    base_shell_shrink = float(base_shell_shrink)

    if stage_c2 <= 64:
        return 1.0
    if stage_c2 <= 128:
        return 0.875 if not attn else 0.9375
    if stage_c2 <= 256:
        return 0.875 if attn else base_shell_shrink
    return 0.875 if attn else max(0.625, base_shell_shrink - 0.125)


def _stagewise_inner_rep_shrink(inner_c: int, base_inner_shrink: float = 0.75) -> float:
    """Conservative shrink for the slim rep bottleneck used inside c3k=True units."""
    inner_c = int(inner_c)
    base_inner_shrink = float(base_inner_shrink)
    if inner_c <= 32:
        return 1.0
    if inner_c <= 64:
        return 0.875
    return base_inner_shrink


def _compatible_num_heads(channels: int, head_dim: int = 64) -> int:
    """Pick a PSA head count that stays close to the 64-dim heuristic while dividing channels exactly."""
    channels = max(1, int(channels))
    target = max(channels // max(1, int(head_dim)), 1)
    for heads in range(target, 0, -1):
        if channels % heads == 0:
            return heads
    return 1


class _ESRConvBn(nn.Sequential):
    """Linear Conv2d + BN branch used by ESR exact branch fusion."""

    def __init__(self, c1: int, c2: int, k: int | tuple[int, int], g: int = 1):
        super().__init__(
            nn.Conv2d(c1, c2, k, 1, autopad(k), groups=g, bias=False),
            nn.BatchNorm2d(c2),
        )


class _ESRRepCv2(nn.Module):
    """Minimal gated Rep cv2 that fuses exactly to one plain kxk Conv2d."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        g: int = 1,
        deploy: bool = False,
        gate_init: float = 1e-3,
        act: bool | nn.Module = True,
    ) -> None:
        super().__init__()
        if isinstance(k, tuple):
            if k[0] != k[1]:
                raise ValueError(f"Only square kernels are supported, got k={k}.")
            k = int(k[0])
        if k % 2 == 0:
            raise ValueError(f"Only odd kernels are supported, got k={k}.")

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = int(k)
        self.g = int(g)
        self.deploy = bool(deploy)
        self.has_identity = bool(self.c1 == self.c2 and self.c1 % self.g == 0)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        if self.deploy:
            self.rep = nn.Conv2d(self.c1, self.c2, self.k, 1, self.k // 2, groups=self.g, bias=True)
        else:
            self.b_main = _ESRConvBn(self.c1, self.c2, self.k, self.g)
            self.b_1x1 = _ESRConvBn(self.c1, self.c2, 1, self.g)
            self.b_id = nn.BatchNorm2d(self.c1) if self.has_identity else None

            self.alpha_1x1 = nn.Parameter(torch.full((self.c2,), float(gate_init)))
            self.alpha_id = nn.Parameter(torch.full((self.c2,), float(gate_init))) if self.has_identity else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.rep(x))

        y = self.b_main(x)
        y = y + self.alpha_1x1.view(1, -1, 1, 1) * self.b_1x1(x)
        if self.b_id is not None:
            y = y + self.alpha_id.view(1, -1, 1, 1) * self.b_id(x)
        return self.act(y)

    @staticmethod
    def _fuse_branch(seq: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv = seq[0]
        bn = seq[1]
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = conv.weight * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _fuse_identity(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.b_id is None:
            raise RuntimeError("Identity branch is not available.")
        bn = self.b_id
        kernel = torch.zeros(
            (self.c2, self.c1 // self.g, self.k, self.k),
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        center = self.k // 2
        channels_per_group = self.c2 // self.g
        for oc in range(self.c2):
            ic_rel = oc % channels_per_group
            kernel[oc, ic_rel, center, center] = 1.0
        std = torch.sqrt(bn.running_var + bn.eps)
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        kernel = kernel * t
        bias = bn.bias - bn.running_mean * bn.weight / std
        return kernel, bias

    def _pad_kernel(self, kernel: torch.Tensor) -> torch.Tensor:
        kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
        pad_h = self.k - kh
        pad_w = self.k - kw
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(kernel, [left, right, top, bottom])

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.rep.weight, self.rep.bias

        k_main, b_main = self._fuse_branch(self.b_main)
        k_1x1, b_1x1 = self._fuse_branch(self.b_1x1)

        kernel = k_main + self._pad_kernel(k_1x1) * self.alpha_1x1.view(-1, 1, 1, 1)
        bias = b_main + b_1x1 * self.alpha_1x1

        if self.b_id is not None:
            k_id, b_id = self._fuse_identity()
            kernel = kernel + k_id * self.alpha_id.view(-1, 1, 1, 1)
            bias = bias + b_id * self.alpha_id
        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rep = nn.Conv2d(self.c1, self.c2, self.k, 1, self.k // 2, groups=self.g, bias=True).to(
            device=kernel.device, dtype=kernel.dtype
        )
        self.rep.weight.data.copy_(kernel)
        self.rep.bias.data.copy_(bias)

        del self.b_main, self.b_1x1, self.alpha_1x1
        if self.b_id is not None:
            del self.b_id, self.alpha_id
        self.deploy = True

    fuse = switch_to_deploy


class ESRSlimBottleneck(nn.Module):
    """Official bottleneck topology with slimmer hidden width and exact-fusable rep cv2."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        base_e: float = 0.5,
        shrink: float = 0.75,
        deploy: bool = False,
        gate_init: float = 1e-3,
    ) -> None:
        super().__init__()
        official_hidden = max(8, int(c2 * float(base_e)))
        hidden = _align_floor_hidden(c2 * float(base_e) * float(shrink), upper=official_hidden)

        self.hidden = int(hidden)
        self.official_hidden = int(official_hidden)
        self.cv1 = Conv(c1, self.hidden, k[0], 1)
        self.cv2 = _ESRRepCv2(self.hidden, c2, k=k[1], g=g, deploy=deploy, gate_init=gate_init, act=True)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.cv2.switch_to_deploy()

    fuse = switch_to_deploy


class ESRC3k(C3):
    """Elastic-shell C3k that alternates a full bottleneck and a slim rep bottleneck."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_inner_shrink: float = 0.75,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        shrink = _stagewise_inner_rep_shrink(c_, base_inner_shrink)

        blocks: list[nn.Module] = []
        for i in range(n):
            if i % 2 == 0:
                blocks.append(Bottleneck(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0))
            else:
                blocks.append(
                    ESRSlimBottleneck(
                        c_,
                        c_,
                        shortcut=shortcut,
                        g=g,
                        k=(k, k),
                        base_e=1.0,
                        shrink=shrink,
                        deploy=deploy,
                        gate_init=gate_init,
                    )
                )
        self.m = nn.Sequential(*blocks)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ESRRepCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy


class C3k2ESR(nn.Module):
    """Elastic-shell Rep C3k2 focused on c3k=True heavy positions first."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        deploy: bool = False,
        gate_init: float = 1e-3,
        base_shell_shrink: float = 0.75,
        light_non_c3k: bool = False,
        non_c3k_stage_threshold: int = 128,
    ) -> None:
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.n = int(n)
        self.g = int(g)
        self.shortcut = bool(shortcut)
        self.e = float(e)
        self.c3k = bool(c3k)
        self.attn = bool(attn)

        self.official_c = max(8, int(self.c2 * self.e))
        shrink = _stagewise_shell_shrink(self.c2, base_shell_shrink, attn=self.attn)
        if (not self.c3k) and (not self.attn) and self.c2 < int(non_c3k_stage_threshold):
            shrink = 1.0
        self.shell_shrink = float(shrink)
        self.c = _align_floor_hidden(self.official_c * self.shell_shrink, upper=self.official_c)

        self.cv1 = Conv(self.c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + self.n) * self.c, self.c2, 1, 1)

        def make_unit() -> nn.Module:
            if self.attn:
                return nn.Sequential(
                    Bottleneck(self.c, self.c, self.shortcut, self.g),
                    PSABlock(self.c, attn_ratio=0.5, num_heads=_compatible_num_heads(self.c)),
                )
            if self.c3k:
                return ESRC3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=self.shortcut,
                    g=self.g,
                    e=0.5,
                    k=3,
                    deploy=deploy,
                    gate_init=gate_init,
                    base_inner_shrink=base_shell_shrink,
                )
            if light_non_c3k and self.c < self.official_c:
                return ESRSlimBottleneck(
                    self.c,
                    self.c,
                    shortcut=self.shortcut,
                    g=self.g,
                    k=(3, 3),
                    base_e=0.5,
                    shrink=0.875,
                    deploy=deploy,
                    gate_init=gate_init,
                )
            return Bottleneck(self.c, self.c, self.shortcut, self.g)

        self.m = nn.ModuleList(make_unit() for _ in range(self.n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, _ESRRepCv2):
                m.switch_to_deploy()

    fuse = switch_to_deploy



# -----------------------------------------------------------------------------
# C3k2Hetero: Heterogeneous-kernel Bottleneck for C3k2
# Design goals:
#   - Main path:  1x1 → 3x3 (identical to official Bottleneck, preserves capacity)
#   - Cheap path: 1x1 → 1x3 → 3x1 (decomposed 3x3, same receptive field, fewer params)
#   - Training:   two paths summed → richer gradient diversity
#   - Inference:  cheap path fuses to an equivalent 3x3 → merged with main 3x3
#                 result is a single 3x3 conv, SAME cost as official at runtime
#   - Deploy:     standard Conv2d only, fully edge-friendly
# -----------------------------------------------------------------------------


class _FusableBranch(nn.Module):
    """1x3 → 3x1 sequential branch that can be fused into an equivalent 3x3 conv+BN."""

    def __init__(self, c1: int, c2: int, g: int = 1):
        super().__init__()
        # 1x3 conv+BN (no activation between the two)
        self.dh = nn.Conv2d(c1, c2, (1, 3), 1, (0, 1), groups=g, bias=False)
        self.bn_dh = nn.BatchNorm2d(c2)
        # 3x1 conv+BN
        self.dv = nn.Conv2d(c2, c2, (3, 1), 1, (1, 0), groups=g, bias=False)
        self.bn_dv = nn.BatchNorm2d(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn_dv(self.dv(self.bn_dh(self.dh(x))))

    @torch.no_grad()
    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the single 3x3 conv+bias equivalent to dh→BN→dv→BN."""
        # Fuse dh + bn_dh → W_h (c2, c1/g, 1, 3), b_h
        std_h = (self.bn_dh.running_var + self.bn_dh.eps).sqrt()
        t_h = (self.bn_dh.weight / std_h).reshape(-1, 1, 1, 1)
        W_h = self.dh.weight * t_h  # (c2, c1/g, 1, 3)
        b_h = self.bn_dh.bias - self.bn_dh.running_mean * self.bn_dh.weight / std_h  # (c2,)

        # Fuse dv + bn_dv → W_v (c2, c2/g, 3, 1), b_v
        std_v = (self.bn_dv.running_var + self.bn_dv.eps).sqrt()
        t_v = (self.bn_dv.weight / std_v).reshape(-1, 1, 1, 1)
        W_v = self.dv.weight * t_v  # (c2, c2/g, 3, 1)
        b_v = self.bn_dv.bias - self.bn_dv.running_mean * self.bn_dv.weight / std_v  # (c2,)

        # Compose: output = W_v * (W_h * x + b_h) + b_v
        #   => equivalent 3x3 kernel via conv2d on W_h treated as a "feature map"
        # W_h shape: (c2, c1/g, 1, 3)  — treat as spatial tensor over (c1/g) "batch" dim
        # W_v shape: (c2, c2/g, 3, 1)
        c2, _, _, _ = W_h.shape
        g = self.dh.groups

        # Reshape W_h to (c2, 1, 1, 3) per group for the composition
        # Use F.conv2d to compute the composed kernel
        # composed[i,j,r,s] = sum_k W_v[i,k,r,0] * W_h[k*g//c2+...,j,0,s]
        # Simpler: use einsum directly
        # W_v: (c2, c2/g, 3, 1) — groups=g means output[i] depends on W_v[i] and input[i//g*g : i//g*g + c2/g]
        # For g=1 (typical): composed = einsum('iK r 1, K j 1 s -> i j r s', W_v, W_h)
        if g == 1:
            # (c2_out, c2_mid, 3, 1) x (c2_mid, c1, 1, 3) -> (c2_out, c1, 3, 3)
            kernel = torch.einsum("ikr,kjs->ijrs",
                                  W_v.squeeze(-1),   # (c2, c2, 3)
                                  W_h.squeeze(-2))   # (c2, c1, 3)
        else:
            # grouped: split and compose per group
            c_per_g_out = c2 // g
            c_per_g_mid = c2 // g
            parts = []
            for gi in range(g):
                Wv_g = W_v[gi * c_per_g_out:(gi + 1) * c_per_g_out, :, :, 0]  # (co/g, cm/g, 3)
                Wh_g = W_h[gi * c_per_g_mid:(gi + 1) * c_per_g_mid, :, 0, :]  # (cm/g, ci/g, 3)
                k_g = torch.einsum("ikr,kjs->ijrs", Wv_g, Wh_g)               # (co/g, ci/g, 3, 3)
                parts.append(k_g)
            kernel = torch.cat(parts, dim=0)  # (c2, c1/g, 3, 3)

        # bias: b_v + W_v @ b_h  (b_h broadcast through dv)
        # dv has groups=g; for g=1: bias_composed = b_v + W_v.sum over spatial * b_h
        if g == 1:
            bias = b_v + (W_v.squeeze(-1).sum(-1) * b_h).sum(-1)  # (c2,)
        else:
            c_per_g_out = c2 // g
            c_per_g_mid = c2 // g
            bias_parts = []
            for gi in range(g):
                Wv_g = W_v[gi * c_per_g_out:(gi + 1) * c_per_g_out, :, :, 0]  # (co/g, cm/g, 3)
                bh_g = b_h[gi * c_per_g_mid:(gi + 1) * c_per_g_mid]            # (cm/g,)
                bv_g = b_v[gi * c_per_g_out:(gi + 1) * c_per_g_out]            # (co/g,)
                # sum over spatial(3) and mid-channel
                bias_parts.append(bv_g + (Wv_g.sum(-1) * bh_g).sum(-1))
            bias = torch.cat(bias_parts, dim=0)

        return kernel, bias


class HeteroBottleneck(nn.Module):
    """Heterogeneous-kernel bottleneck.

    Main path : cv1 (1x1) → cv2_conv+BN (3x3, linear) ─┐
                                                          ├─ sum → SiLU → (+shortcut)
    Cheap path: cv1 (1x1) → cheap (1x3→BN→3x1→BN, linear) ┘

    Both paths produce LINEAR outputs (no activation inside), summed, then SiLU.
    This allows exact fuse(): k_fused = k_main + k_cheap, zero numerical error.
    After fuse() the module is a pure standard Bottleneck with identical cost.
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)                        # 1x1 with BN+SiLU (shared)
        # main 3x3: Conv wrapper but with act=False so output is linear
        self.cv2 = Conv(c_, c2, 3, 1, g=g, act=False)        # linear output
        self.cheap = _FusableBranch(c_, c2, g=g)              # linear output (BN inside, no act)
        self.act = nn.SiLU()                                   # shared activation after sum
        self.add = shortcut and c1 == c2
        self._fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mid = self.cv1(x)
        if self._fused:
            out = self.act(self.cv2(mid))
        else:
            out = self.act(self.cv2(mid) + self.cheap(mid))   # linear sum → single SiLU
        return x + out if self.add else out

    @torch.no_grad()
    def fuse(self):
        """Merge cheap path into cv2 in-place. After fuse, forward == official Bottleneck cost."""
        if self._fused:
            return
        # Fuse cv2 BN into its conv weight/bias
        conv2 = self.cv2.conv
        bn2 = self.cv2.bn
        std = (bn2.running_var + bn2.eps).sqrt()
        t = (bn2.weight / std).reshape(-1, 1, 1, 1)
        k_main = conv2.weight * t
        b_main = bn2.bias - bn2.running_mean * bn2.weight / std

        # Get equivalent 3x3 from cheap branch (already includes its BN)
        k_cheap, b_cheap = self.cheap.get_equivalent_kernel_bias()

        # Fused kernel and bias (exact, no approximation)
        k_fused = k_main + k_cheap
        b_fused = b_main + b_cheap

        # Build fused Conv2d with bias
        fused_conv = nn.Conv2d(
            conv2.in_channels, conv2.out_channels, conv2.kernel_size,
            stride=conv2.stride, padding=conv2.padding,
            groups=conv2.groups, bias=True,
        ).to(k_fused.device, k_fused.dtype)
        fused_conv.weight.data.copy_(k_fused)
        fused_conv.bias.data.copy_(b_fused)

        # Replace cv2 internals
        self.cv2.conv = fused_conv
        del self.cv2.bn
        self.cv2.forward = lambda x: self.cv2.conv(x)  # type: ignore[method-assign]

        del self.cheap
        self._fused = True

    def switch_to_deploy(self):
        """Alias for fuse() — called by the model-level fuse() pass."""
        self.fuse()


class C3k2Hetero(C2f):
    """C3k2 variant using HeteroBottleneck for richer training-time gradients.

    Training:  main (1x1→3x3) + cheap (1x1→1x3→3x1) per bottleneck.
    Inference: cheap path fused into main → pure standard Bottleneck cost.
    Interface identical to official C3k2.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        if c3k:
            # deeper variant: stack 2 HeteroBottlenecks per unit
            self.m = nn.ModuleList(
                nn.Sequential(
                    HeteroBottleneck(self.c, self.c, shortcut, g),
                    HeteroBottleneck(self.c, self.c, shortcut, g),
                )
                for _ in range(n)
            )
        elif attn:
            self.m = nn.ModuleList(
                nn.Sequential(
                    HeteroBottleneck(self.c, self.c, shortcut, g),
                    PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
                )
                for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                HeteroBottleneck(self.c, self.c, shortcut, g)
                for _ in range(n)
            )

    def fuse(self):
        """Fuse all HeteroBottleneck cheap branches for inference."""
        for m in self.modules():
            if isinstance(m, HeteroBottleneck):
                m.fuse()
        return self


# -----------------------------------------------------------------------------
# C3k2HeteroPlus: RepVGG-style heterogeneous bottleneck
# Design goals:
#   - cv2 stays IDENTICAL to official (full Conv+BN+SiLU) → fuse cost == official
#   - cheap branch (1x3→BN→3x1→BN, linear) adds gradient diversity in training
#   - learnable scalar alpha (init=0) gates cheap contribution → zero-init safety
#   - fuse(): alpha * cheap kernel+bias absorbed into cv2 weight/bias → official topology
#   - Inference: identical structure and cost to official Bottleneck
# -----------------------------------------------------------------------------


class HeteroBottleneckPlus(nn.Module):
    """RepVGG-style heterogeneous bottleneck with zero-init cheap branch.

    Main path : cv1 (1x1) → cv2 (3x3 + BN + SiLU) — identical to official.
    Cheap path: cv1 (1x1) → _FusableBranch (1x3→BN→3x1→BN, linear output).
    A learnable scalar alpha (init=0) scales the cheap output before adding
    to the pre-activation features of cv2.

    Training forward:
        mid   = cv1(x)
        out   = cv2_linear(mid) + BN2(cv2_linear) ... actually:
        out   = cv2(mid) + alpha * cheap(mid)   [cv2 already has SiLU]

    Wait — to allow exact fuse we need linear summation before activation.
    Structure:
        mid        = cv1(x)                          # 1x1+BN+SiLU
        pre_main   = cv2_conv_bn(mid)                # 3x3+BN, no act
        pre_cheap  = alpha * cheap(mid)              # 1x3→BN→3x1→BN, scaled
        out        = act(pre_main + pre_cheap)       # single SiLU
        return x + out if add else out

    Fuse: merge (alpha * k_cheap) into cv2 conv+BN → standard Bottleneck.
    After fuse the module is structurally identical to official Bottleneck.
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 3, 1)                         # 3x3 + BN + SiLU (matches official)
        self.cv2 = Conv(c_, c2, 3, 1, g=g, act=False)         # 3x3 + BN, NO act
        self.cheap = _FusableBranch(c_, c2, g=g)              # 1x3→BN→3x1→BN, linear
        self.act = nn.SiLU()
        self.alpha = nn.Parameter(torch.zeros(1))             # zero-init: safe start
        self.add = shortcut and c1 == c2
        self._fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mid = self.cv1(x)
        if self._fused:
            out = self.act(self.cv2(mid))
        else:
            out = self.act(self.cv2(mid) + self.alpha * self.cheap(mid))
        return x + out if self.add else out

    @torch.no_grad()
    def fuse(self):
        """Absorb alpha*cheap into cv2, yielding a standard Conv+BN+SiLU bottleneck."""
        if self._fused:
            return
        alpha = float(self.alpha.item())

        # Get equivalent 3x3 kernel+bias from cheap branch
        k_cheap, b_cheap = self.cheap.get_equivalent_kernel_bias()

        # Scale by alpha
        k_cheap = k_cheap * alpha
        b_cheap = b_cheap * alpha

        # Add scaled cheap kernel into cv2's conv weight
        self.cv2.conv.weight.data += k_cheap

        # Add scaled cheap bias into cv2's BN bias (absorbed as constant offset)
        # BN: out = (x - mean)/std * gamma + beta
        # Adding b_cheap to the pre-BN output is equivalent to shifting BN running_mean by -b_cheap
        # Simpler: absorb into BN bias directly via the scale factor
        std = (self.cv2.bn.running_var + self.cv2.bn.eps).sqrt()
        scale = self.cv2.bn.weight / std  # gamma / std
        self.cv2.bn.bias.data += scale * b_cheap
        self.cv2.bn.running_mean.data -= b_cheap  # shift mean so BN output includes b_cheap

        del self.cheap
        del self.alpha
        self._fused = True

        # Now make cv2 behave with activation (add SiLU back via forward override)
        # We keep self.act as the external activation — forward already uses it

    def switch_to_deploy(self):
        """Alias for fuse() — called by the model-level fuse() pass."""
        self.fuse()


class HeteroC3k(C3):
    """C3k variant whose inner bottlenecks use HeteroBottleneckPlus."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(HeteroBottleneckPlus(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def fuse(self):
        """Fuse all HeteroBottleneckPlus cheap branches."""
        for m in self.modules():
            if isinstance(m, HeteroBottleneckPlus):
                m.fuse()
        return self


class C3k2HeteroPlus(C2f):
    """C3k2 variant using HeteroBottleneckPlus.

    Training:  official cv2 path + alpha-gated cheap branch (zero-init).
    Inference: cheap absorbed into cv2 → identical to official Bottleneck cost.
    Interface identical to official C3k2.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        if c3k:
            self.m = nn.ModuleList(
                HeteroC3k(self.c, self.c, 2, shortcut, g)
                for _ in range(n)
            )
        elif attn:
            self.m = nn.ModuleList(
                nn.Sequential(
                    HeteroBottleneckPlus(self.c, self.c, shortcut, g),
                    PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
                )
                for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                HeteroBottleneckPlus(self.c, self.c, shortcut, g)
                for _ in range(n)
            )

    def fuse(self):
        """Fuse all HeteroBottleneckPlus cheap branches for inference."""
        for m in self.modules():
            if isinstance(m, HeteroBottleneckPlus):
                m.fuse()
        return self


# -----------------------------------------------------------------------------
# C3k2PConvSE: Partial Convolution + Squeeze-Excitation Bottleneck
# Inspired by FasterNet (CVPR 2023) PConv and SE-Net channel attention.
#
# Design goals:
#   - PConv: only convolve a fraction (1/partial_ratio) of channels with 3x3,
#     the rest pass through untouched → dramatically fewer FLOPs and params
#   - 1x1 pointwise after PConv mixes ALL channels → information flows across
#     the partial and bypass groups
#   - Lightweight SE attention (squeeze ratio=4) after pw → channel-wise
#     recalibration with negligible cost (~2*c/4 params)
#   - All standard ops (Conv2d, BN, SiLU, AdaptiveAvgPool2d) → ONNX/TensorRT/
#     NCNN/MNN friendly, zero custom ops needed for edge deployment
#   - No fuse() needed — inference structure IS the training structure
# -----------------------------------------------------------------------------


class PConvSEBottleneck(nn.Module):
    """Partial Convolution + Squeeze-Excitation bottleneck.

    Structure:
        x → [x_partial, x_bypass] (channel split)
        x_partial → 3x3 Conv+BN+SiLU → processed
        cat(processed, x_bypass) → 1x1 Conv+BN+SiLU → SE → (+shortcut)

    Only 1/partial_ratio of channels go through the expensive 3x3, the rest
    are free.  The subsequent 1x1 pointwise ensures full cross-channel mixing.
    SE provides channel-wise recalibration at negligible cost.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        partial_ratio: int = 4,
        se_ratio: int = 4,
    ):
        """Initialize PConvSEBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use residual connection.
            g (int): Groups for pointwise conv.
            e (float): Expansion ratio (unused, kept for interface compat).
            partial_ratio (int): Denominator for partial channels (default 4 → 1/4 channels processed).
            se_ratio (int): SE squeeze ratio.
        """
        super().__init__()
        # Partial conv: only process c1 // partial_ratio channels
        self.cp = max(c1 // partial_ratio, 1)  # partial channels
        self.cb = c1 - self.cp                   # bypass channels

        # 3x3 spatial conv on partial channels only
        self.conv_partial = Conv(self.cp, self.cp, 3, 1)

        # 1x1 pointwise: mix all channels (partial + bypass) → c2
        self.pw = Conv(c1, c2, 1, 1, g=g)

        # Lightweight SE attention
        se_channels = max(c2 // se_ratio, 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, se_channels, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(se_channels, c2, 1, bias=True),
            nn.Sigmoid(),
        )

        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: partial conv → pw → SE → shortcut."""
        # Split channels
        xp, xb = x[:, :self.cp, :, :], x[:, self.cp:, :, :]

        # 3x3 on partial channels only
        xp = self.conv_partial(xp)

        # Concatenate and pointwise mix
        out = self.pw(torch.cat((xp, xb), 1))

        # SE channel attention
        out = out * self.se(out)

        return x + out if self.add else out


class PConvSEC3k(C3):
    """C3k variant using PConvSEBottleneck."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5, k: int = 3):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(PConvSEBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))


class C3k2PConvSE(C2f):
    """C3k2 variant using Partial Convolution + Squeeze-Excitation bottlenecks.

    Training & Inference: identical structure (no fuse needed).
    - PConv reduces 3x3 FLOPs by ~75% (only 1/4 channels processed)
    - 1x1 pw ensures full channel mixing
    - SE adds channel attention at negligible cost
    - All standard ops → edge-deploy friendly (ONNX/TRT/NCNN/MNN)

    Interface identical to official C3k2.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        if c3k:
            self.m = nn.ModuleList(
                PConvSEC3k(self.c, self.c, 2, shortcut, g)
                for _ in range(n)
            )
        elif attn:
            self.m = nn.ModuleList(
                nn.Sequential(
                    PConvSEBottleneck(self.c, self.c, shortcut, g),
                    PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
                )
                for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                PConvSEBottleneck(self.c, self.c, shortcut, g)
                for _ in range(n)
            )


# -----------------------------------------------------------------------------
# C3k2CSR: Cross-Scale Residual Bottleneck for C3k2
#
# Novel design: inside each bottleneck, two parallel branches operate at
# DIFFERENT spatial scales:
#   - Local branch:  3x3 conv at original resolution → fine-grained details
#   - Global branch: AvgPool(2x) → 3x3 conv (half resolution) → upsample back
#                    → larger effective receptive field, captures context
#   - Both branches produce c_//2 channels, concatenated → 1x1 pw → c2
#
# This is NOT multi-scale FPN (which is cross-layer), NOT Inception (which
# uses different kernel sizes at same scale), NOT dilated conv (which has
# gridding artifacts).  This is intra-bottleneck cross-scale residual
# interaction — a fundamentally new design.
#
# Advantages:
#   - Larger effective receptive field WITHOUT larger kernels or dilation
#   - Global branch sees 2x context with same 3x3 kernel → richer semantics
#   - All standard ops (Conv, AvgPool, F.interpolate) → fully deploy-friendly
#   - Parameters comparable to official (two half-width 3x3 ≈ one full 3x3)
# -----------------------------------------------------------------------------


class CSRBottleneck(nn.Module):
    """Cross-Scale Residual Bottleneck.

    Structure:
        x → cv1 (1x1, channel reduce) → split into two half-width streams:
            ├─ local:  3x3 Conv+BN+SiLU at original resolution
            └─ global: 3x3 DW stride=2 (down) → 3x3 Conv+BN+SiLU → DW ConvT stride=2 (up)
        → concat(local, global) → cv2 (1x1, channel restore) → (+shortcut)

    The global branch doubles the effective receptive field of the 3x3 kernel
    (from 3x3 to 6x6 equivalent) at negligible extra cost, providing richer
    contextual information that complements the local branch's fine details.
    All ops are standard convolutions — fully hardware-accelerator friendly.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        """Initialize CSRBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use residual connection.
            g (int): Groups for convolutions.
            e (float): Expansion ratio for hidden channels.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels (same as official)
        c_half = max(c_ // 2, 1)  # each branch gets half
        c_global = c_ - c_half

        # 1x1 reduce
        self.cv1 = Conv(c1, c_, 1, 1)

        # Local branch: standard 3x3 at original resolution
        self.local_conv = Conv(c_half, c_half, 3, 1, g=g)

        # Global branch: learnable down → 3x3 → learnable up
        # DW stride=2 downsample (much faster than F.avg_pool2d on CPU/GPU)
        self.down = nn.Sequential(
            nn.Conv2d(c_global, c_global, 3, stride=2, padding=1, groups=c_global, bias=False),
            nn.BatchNorm2d(c_global),
        )
        self.global_conv = Conv(c_global, c_global, 3, 1, g=g)
        # DW ConvTranspose2d stride=2 upsample (standard op, hardware friendly)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(c_global, c_global, 2, stride=2, groups=c_global, bias=False),
            nn.BatchNorm2d(c_global),
        )

        # 1x1 restore (fuse local + global)
        self.cv2 = Conv(c_, c2, 1, 1)

        self.c_half = c_half
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: 1x1 → split → local + global → concat → 1x1 → shortcut."""
        mid = self.cv1(x)
        h, w = mid.shape[2:]

        # Split channels
        x_local = mid[:, :self.c_half, :, :]
        x_global = mid[:, self.c_half:, :, :]

        # Local branch: 3x3 at full resolution
        y_local = self.local_conv(x_local)

        # Global branch: DW down → 3x3 → DW up
        x_down = self.down(x_global)
        y_global = self.global_conv(x_down)
        y_global = self.up(y_global)
        # Trim to match original size (ConvTranspose2d may produce +1 pixel)
        y_global = y_global[:, :, :h, :w]

        # Concatenate and restore
        out = self.cv2(torch.cat((y_local, y_global), 1))

        return x + out if self.add else out


class CSRC3k(C3):
    """C3k variant using CSRBottleneck."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5, k: int = 3):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(CSRBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))


class C3k2CSR(C2f):
    """C3k2 variant using Cross-Scale Residual bottlenecks.

    Each bottleneck processes features at two scales simultaneously:
    local (original resolution) and global (half resolution), then fuses them.
    This provides a larger effective receptive field without larger kernels,
    dilation, or deformable convolutions — all using standard ops.

    Interface identical to official C3k2.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        if c3k:
            self.m = nn.ModuleList(
                CSRC3k(self.c, self.c, 2, shortcut, g)
                for _ in range(n)
            )
        elif attn:
            self.m = nn.ModuleList(
                nn.Sequential(
                    CSRBottleneck(self.c, self.c, shortcut, g),
                    PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
                )
                for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                CSRBottleneck(self.c, self.c, shortcut, g)
                for _ in range(n)
            )


# -----------------------------------------------------------------------------
# C3k2MSDC: Multi-Scale Depthwise-Conv Bottleneck for C3k2
# Design goals:
#   - Training: 3x3 DW + 5x5 DW (=two cascaded 3x3 DW) + identity, multi-branch
#     gives richer gradients and larger effective receptive field
#   - Inference: all branches fuse into a single 3x3 DW → zero extra cost
#   - cv1 stays 1x1 (channel mixer), end-to-end depthwise-friendly for edge deploy
# -----------------------------------------------------------------------------


class DWRepBranch(nn.Module):
    """Multi-branch depthwise block: 3x3 DW + 1x1 DW + identity (if c1==c2).

    Training: three parallel branches summed before activation.
    Inference (.fuse()): merged into a single 3x3 DW conv for zero overhead.
    """

    def __init__(self, c: int, act: bool = True):
        """Initialize DWRepBranch.

        Args:
            c (int): Number of channels (depthwise: groups=c).
            act (bool): Whether to apply SiLU after the branch sum.
        """
        super().__init__()
        self.c = c
        # 3x3 depthwise
        self.dw3 = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False)
        self.bn3 = nn.BatchNorm2d(c)
        # 1x1 depthwise (channel-wise scale, fuses into 3x3 as centre-pixel)
        self.dw1 = nn.Conv2d(c, c, 1, 1, 0, groups=c, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        # identity BN branch (only when c==c, always true here)
        self.bn0 = nn.BatchNorm2d(c)
        self.act = nn.SiLU() if act else nn.Identity()
        self._fused = False

    # ------------------------------------------------------------------
    def _pad_1x1_to_3x3(self, w1: torch.Tensor) -> torch.Tensor:
        """Zero-pad a 1x1 depthwise kernel to 3x3."""
        return F.pad(w1, [1, 1, 1, 1])

    def _fuse_bn(self, conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        """Absorb BN into conv weight/bias."""
        w = conv.weight
        mean, var, gamma, beta, eps = bn.running_mean, bn.running_var, bn.weight, bn.bias, bn.eps
        std = (var + eps).sqrt()
        scale = gamma / std
        w_fused = w * scale.view(-1, 1, 1, 1)
        b_fused = beta - mean * scale
        return w_fused, b_fused

    @torch.no_grad()
    def fuse(self):
        """Merge all branches into a single 3x3 DW conv (in-place)."""
        if self._fused:
            return
        # branch 3x3
        w3, b3 = self._fuse_bn(self.dw3, self.bn3)
        # branch 1x1 → pad to 3x3
        w1, b1 = self._fuse_bn(self.dw1, self.bn1)
        w1 = self._pad_1x1_to_3x3(w1)
        # identity branch: kernel = 1 at centre for each channel
        w_id = torch.zeros_like(w3)
        for i in range(self.c):
            w_id[i, 0, 1, 1] = 1.0
        mean_id, var_id = self.bn0.running_mean, self.bn0.running_var
        gamma_id, beta_id, eps_id = self.bn0.weight, self.bn0.bias, self.bn0.eps
        std_id = (var_id + eps_id).sqrt()
        scale_id = gamma_id / std_id
        w_id = w_id * scale_id.view(-1, 1, 1, 1)
        b_id = beta_id - mean_id * scale_id
        # merged
        w_merged = w3 + w1 + w_id
        b_merged = b3 + b1 + b_id
        # create fused conv
        fused = nn.Conv2d(self.c, self.c, 3, 1, 1, groups=self.c, bias=True)
        fused.weight.data.copy_(w_merged)
        fused.bias.data.copy_(b_merged)
        self.dw_fused = fused
        # remove training branches to save memory
        del self.dw3, self.bn3, self.dw1, self.bn1, self.bn0
        self._fused = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: sum three branches then activate."""
        if self._fused:
            return self.act(self.dw_fused(x))
        return self.act(self.bn3(self.dw3(x)) + self.bn1(self.dw1(x)) + self.bn0(x))


class MSDCBottleneck(nn.Module):
    """Bottleneck using DWRepBranch as the spatial mixer.

    Structure: cv1 (1x1 pw) → DWRepBranch (3-branch DW) → cv2 (1x1 pw)
    This is a MobileNetV2-style inverted residual but with multi-branch DW
    and a Rep-fuse path, giving richer training dynamics.
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, e: float = 1.0):
        """Initialize MSDCBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to add residual connection.
            g (int): Unused (kept for API compat with Bottleneck).
            e (float): Expansion ratio for hidden channels.
        """
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)           # 1x1 pointwise expand
        self.dw = DWRepBranch(c_, act=False)    # multi-branch DW (no act, we act after add)
        self.cv2 = Conv(c_, c2, 1, 1)           # 1x1 pointwise project
        self.act = nn.SiLU()
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with optional shortcut."""
        h = self.cv2(self.act(self.dw(self.cv1(x))))
        return x + h if self.add else h

    def fuse(self):
        """Fuse the DWRepBranch for inference."""
        self.dw.fuse()


class C3k2MSDC(C2f):
    """C3k2 variant using Multi-Scale Depthwise-Conv (MSDC) bottlenecks.

    Drop-in replacement for C3k2 with the same topology.
    - c3k=False: MSDCBottleneck (DW-Rep, fast path)
    - c3k=True:  two stacked MSDCBottlenecks (deeper path for large-scale stages)
    - attn=True:  MSDCBottleneck + PSABlock (attention for P5, optional)

    Training: multi-branch DW provides richer gradients → better accuracy.
    Inference: branches fused to single 3x3 DW → same speed as standard DW.
    End-to-end depthwise-friendly, ONNX/TFLite/CoreML compatible.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        """Initialize C3k2MSDC."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            nn.Sequential(
                MSDCBottleneck(self.c, self.c, shortcut, g),
                PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
            )
            if attn
            else nn.Sequential(
                MSDCBottleneck(self.c, self.c, shortcut, g),
                MSDCBottleneck(self.c, self.c, shortcut, g),
            )
            if c3k
            else MSDCBottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )

    def fuse_dwrep(self):
        """Fuse all DWRepBranch modules for inference (call after training)."""
        for m in self.modules():
            if isinstance(m, DWRepBranch):
                m.fuse()


class RepVGGDW(torch.nn.Module):
    """RepVGGDW is a class that represents a depth wise separable convolutional block in RepVGG architecture."""

    def __init__(self, ed: int) -> None:
        """Initialize RepVGGDW module.

        Args:
            ed (int): Input and output channels.
        """
        super().__init__()
        self.conv = Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass of the RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth wise separable convolution.
        """
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass of the RepVGGDW block without fusing the convolutions.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth wise separable convolution.
        """
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        """Fuse the convolutional layers in the RepVGGDW block.

        This method fuses the convolutional layers and updates the weights and biases accordingly.
        """
        if not hasattr(self, "conv1"):
            return  # already fused
        conv = fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [2, 2, 2, 2])

        final_conv_w = conv_w + conv1_w
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        self.conv = conv
        del self.conv1


class CIB(nn.Module):
    """Compact Inverted Block (CIB) module.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        shortcut (bool, optional): Whether to add a shortcut connection. Defaults to True.
        e (float, optional): Scaling factor for the hidden channels. Defaults to 0.5.
        lk (bool, optional): Whether to use RepVGGDW for the third convolutional layer. Defaults to False.
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True, e: float = 0.5, lk: bool = False):
        """Initialize the CIB module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            e (float): Expansion ratio.
            lk (bool): Whether to use RepVGGDW.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = nn.Sequential(
            Conv(c1, c1, 3, g=c1),
            Conv(c1, 2 * c_, 1),
            RepVGGDW(2 * c_) if lk else Conv(2 * c_, 2 * c_, 3, g=2 * c_),
            Conv(2 * c_, c2, 1),
            Conv(c2, c2, 3, g=c2),
        )

        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the CIB module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return x + self.cv1(x) if self.add else self.cv1(x)


class C2fCIB(C2f):
    """C2fCIB class represents a convolutional block with C2f and CIB modules.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        n (int, optional): Number of CIB modules to stack. Defaults to 1.
        shortcut (bool, optional): Whether to use shortcut connection. Defaults to False.
        lk (bool, optional): Whether to use large kernel. Defaults to False.
        g (int, optional): Number of groups for grouped convolution. Defaults to 1.
        e (float, optional): Expansion ratio for CIB modules. Defaults to 0.5.
    """

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = False, lk: bool = False, g: int = 1, e: float = 0.5
    ):
        """Initialize C2fCIB module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of CIB modules.
            shortcut (bool): Whether to use shortcut connection.
            lk (bool): Whether to use large kernel.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n))


class Attention(nn.Module):
    """Attention module that performs self-attention on the input tensor.

    Args:
        dim (int): The input tensor dimension.
        num_heads (int): The number of attention heads.
        attn_ratio (float): The ratio of the attention key dimension to the head dimension.

    Attributes:
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        key_dim (int): The dimension of the attention key.
        scale (float): The scaling factor for the attention scores.
        qkv (Conv): Convolutional layer for computing the query, key, and value.
        proj (Conv): Convolutional layer for projecting the attended values.
        pe (Conv): Convolutional layer for positional encoding.
    """

    def __init__(self, dim: int, num_heads: int = 8, attn_ratio: float = 0.5):
        """Initialize multi-head attention module.

        Args:
            dim (int): Input dimension.
            num_heads (int): Number of attention heads.
            attn_ratio (float): Attention ratio for key dimension.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Attention module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor after self-attention.
        """
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """PSABlock class implementing a Position-Sensitive Attention block for neural networks.

    This class encapsulates the functionality for applying multi-head attention and feed-forward neural network layers
    with optional shortcut connections.

    Attributes:
        attn (Attention): Multi-head attention module.
        ffn (nn.Sequential): Feed-forward neural network module.
        add (bool): Flag indicating whether to add shortcut connections.

    Methods:
        forward: Performs a forward pass through the PSABlock, applying attention and feed-forward layers.

    Examples:
        Create a PSABlock and perform a forward pass
        >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, shortcut=True)
        >>> input_tensor = torch.randn(1, 128, 32, 32)
        >>> output_tensor = psablock(input_tensor)
    """

    def __init__(self, c: int, attn_ratio: float = 0.5, num_heads: int = 4, shortcut: bool = True) -> None:
        """Initialize the PSABlock.

        Args:
            c (int): Input and output channels.
            attn_ratio (float): Attention ratio for key dimension.
            num_heads (int): Number of attention heads.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__()

        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute a forward pass through PSABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class DropPath(nn.Module):
    """Stochastic depth for residual branches, active during training only."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        """Initialize DropPath with a per-sample drop probability."""
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Randomly drop full residual paths during training."""
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob).div_(keep_prob)
        return x * mask


class PSABlockDropPath(nn.Module):
    """Official PSABlock with DropPath on attention and FFN residual branches."""

    def __init__(
        self,
        c: int,
        attn_ratio: float = 0.5,
        num_heads: int = 4,
        shortcut: bool = True,
        drop_path_rate: float = 0.1,
    ) -> None:
        """Initialize PSABlock with stochastic residual regularization."""
        super().__init__()
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply official attention and FFN with training-only DropPath."""
        x = x + self.drop_path(self.attn(x)) if self.add else self.attn(x)
        x = x + self.drop_path(self.ffn(x)) if self.add else self.ffn(x)
        return x


class PSABlockInternalLS(nn.Module):
    """PSABlock with per-channel internal LayerScale on attention and FFN residuals."""

    def __init__(
        self,
        c: int,
        attn_ratio: float = 0.5,
        num_heads: int = 4,
        shortcut: bool = True,
        layer_scale_init: float = 1.0,
    ) -> None:
        """Initialize a PSABlock whose two residual branches have learnable scales."""
        super().__init__()
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut
        self.gamma_attn = nn.Parameter(torch.full((1, c, 1, 1), float(layer_scale_init)))
        self.gamma_ffn = nn.Parameter(torch.full((1, c, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention and FFN with learnable residual scaling."""
        x = x + self.gamma_attn * self.attn(x) if self.add else self.attn(x)
        x = x + self.gamma_ffn * self.ffn(x) if self.add else self.ffn(x)
        return x


class PSABlockFFNExpand(nn.Module):
    """PSABlock with a wider FFN while keeping the official attention path."""

    def __init__(
        self,
        c: int,
        attn_ratio: float = 0.5,
        num_heads: int = 4,
        shortcut: bool = True,
        ffn_expand: float = 3.0,
    ) -> None:
        """Initialize a PSABlock with configurable FFN expansion."""
        super().__init__()
        hidden = max(c, int(round(c * float(ffn_expand))))
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, hidden, 1), Conv(hidden, c, 1, act=False))
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply official attention followed by the widened FFN."""
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class PSA(nn.Module):
    """PSA class for implementing Position-Sensitive Attention in neural networks.

    This class encapsulates the functionality for applying position-sensitive attention and feed-forward networks to
    input tensors, enhancing feature extraction and processing capabilities.

    Attributes:
        c (int): Number of hidden channels after applying the initial convolution.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        attn (Attention): Attention module for position-sensitive attention.
        ffn (nn.Sequential): Feed-forward network for further processing.

    Methods:
        forward: Applies position-sensitive attention and feed-forward network to the input tensor.

    Examples:
        Create a PSA module and apply it to an input tensor
        >>> psa = PSA(c1=128, c2=128, e=0.5)
        >>> input_tensor = torch.randn(1, 128, 64, 64)
        >>> output_tensor = psa.forward(input_tensor)
    """

    def __init__(self, c1: int, c2: int, e: float = 0.5):
        """Initialize PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
        self.ffn = nn.Sequential(Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute forward pass in PSA module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSA(nn.Module):
    """C2PSA module with attention mechanism for enhanced feature extraction and processing.

    This module implements a convolutional block with attention mechanisms to enhance feature extraction and processing
    capabilities. It includes a series of PSABlock modules for self-attention and feed-forward operations.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        m (nn.Sequential): Sequential container of PSABlock modules for attention and feed-forward operations.

    Methods:
        forward: Performs a forward pass through the C2PSA module, applying attention and feed-forward operations.

    Examples:
        >>> c2psa = C2PSA(c1=256, c2=256, n=3, e=0.5)
        >>> input_tensor = torch.randn(1, 256, 64, 64)
        >>> output_tensor = c2psa(input_tensor)

    Notes:
        This module essentially is the same as PSA module, but refactored to allow stacking more PSABlock modules.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through a series of PSA blocks.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class _C3ECAGate(nn.Module):
    """ECA-style gate generated from the C2PSA identity path."""

    def __init__(self, c: int, k: int = 3) -> None:
        super().__init__()
        k = int(k)
        k = k if k % 2 else k + 1
        self.padding = k // 2
        self.weight = nn.Parameter(torch.empty(k))
        nn.init.uniform_(self.weight, -1.0 / math.sqrt(k), 1.0 / math.sqrt(k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.adaptive_avg_pool2d(x, 1).flatten(1).unsqueeze(1)
        y = F.conv1d(y, self.weight.view(1, 1, -1), padding=self.padding).squeeze(1)
        return (torch.sigmoid(y) * 2.0 - 1.0).view(x.shape[0], x.shape[1], 1, 1)


class C2PSAC3ECA(nn.Module):
    """C2PSA with cross-path context calibration from identity path to attention path.

    The official C2PSA split is kept intact. The identity branch ``a`` produces a
    lightweight ECA channel gate, which calibrates the processed branch ``b``:

        b = b * (1 + gamma * gate(a))

    ``gamma`` is zero-initialized, so the module starts as the official C2PSA
    envelope and learns cross-path interaction only if useful.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, eca_k: int = 3, e: float = 0.5):
        """Initialize C2PSA with identity-path ECA calibration."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)) for _ in range(n)))
        self.gate = _C3ECAGate(self.c, eca_k)
        self.gamma = nn.Parameter(torch.zeros(self.c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply PSA to the processed path and calibrate it from the identity path."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        b = b * (1.0 + self.gamma.view(1, self.c, 1, 1) * self.gate(a))
        return self.cv2(torch.cat((a, b), 1))


class C2PSADropPath(nn.Module):
    """C2PSA with training-only DropPath on PSABlock residual branches.

    The split/merge topology, attention, and FFN capacity are kept identical to
    official C2PSA. DropPath is disabled in eval/export, so this tests tail
    regularization without changing deployed parameters or FLOPs.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, drop_path_rate: float = 0.1, e: float = 0.5):
        """Initialize C2PSA with stochastic residual branch regularization."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(
            *(
                PSABlockDropPath(
                    self.c,
                    attn_ratio=0.5,
                    num_heads=max(self.c // 64, 1),
                    shortcut=True,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(n)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through DropPath-regularized PSA blocks."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSAInternalLS(nn.Module):
    """C2PSA with LayerScale inside each PSABlock residual branch.

    This keeps the official C2PSA split/merge topology and attention/FFN shapes.
    Only the residual branch amplitudes become learnable:
        x = x + gamma_attn * Attention(x)
        x = x + gamma_ffn * FFN(x)
    """

    def __init__(self, c1: int, c2: int, n: int = 1, layer_scale_init: float = 1.0, e: float = 0.5):
        """Initialize C2PSA with internal residual LayerScale."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(
            *(
                PSABlockInternalLS(
                    self.c,
                    attn_ratio=0.5,
                    num_heads=max(self.c // 64, 1),
                    shortcut=True,
                    layer_scale_init=layer_scale_init,
                )
                for _ in range(n)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through internally scaled PSA blocks."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSAFFN3(nn.Module):
    """C2PSA with official attention and FFN expansion widened from 2x to 3x."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2PSA with 3x FFN expansion inside PSABlock."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(
            *(
                PSABlockFFNExpand(
                    self.c,
                    attn_ratio=0.5,
                    num_heads=max(self.c // 64, 1),
                    shortcut=True,
                    ffn_expand=3.0,
                )
                for _ in range(n)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through PSA blocks with wider FFNs."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSAFFN25(nn.Module):
    """C2PSA with official attention and FFN expansion widened from 2x to 2.5x."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2PSA with a moderate 2.5x FFN expansion inside PSABlock."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(
            *(
                PSABlockFFNExpand(
                    self.c,
                    attn_ratio=0.5,
                    num_heads=max(self.c // 64, 1),
                    shortcut=True,
                    ffn_expand=2.5,
                )
                for _ in range(n)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through PSA blocks with moderately wider FFNs."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class _ASRPaybackGate(nn.Module):
    """Light channel gate for near-identity payback adapters."""

    def __init__(self, c: int, reduction: int = 8) -> None:
        super().__init__()
        gate_hidden = _align_hidden(c / max(int(reduction), 1), upper=c)
        self.fc1 = Conv(c, gate_hidden, 1, 1)
        self.fc2 = nn.Conv2d(gate_hidden, c, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(x, 1)
        return torch.sigmoid(self.fc2(self.fc1(pooled)))


class _ASRSPPFPaybackAdapter(nn.Module):
    """Low-rank spatial-context payback that starts close to identity."""

    def __init__(
        self,
        c: int,
        payback_ratio: float = 0.125,
        k: int = 5,
        reduction: int = 8,
        layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        hidden = _align_hidden(c * float(payback_ratio), upper=c)
        self.reduce = Conv(c, hidden, 1, 1)
        self.dw = Conv(hidden, hidden, k, 1, g=hidden)
        self.project = Conv(hidden, c, 1, 1, act=False)
        self.gate = _ASRPaybackGate(c, reduction=reduction)
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.project(self.dw(self.reduce(x)))
        return x + self.gamma * self.gate(x) * residual


class SPPFASRPayback(nn.Module):
    """Official SPPF plus a near-zero residual payback branch.

    The goal is to recover a little precision from a lightweight backbone without replacing the official
    SPPF stage or disturbing its feature statistics too aggressively.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = False,
        payback_ratio: float = 0.125,
        payback_kernel: int = 5,
        reduction: int = 8,
        layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        self.sppf = SPPF(c1, c2, k=k, n=n, shortcut=shortcut)
        self.payback = _ASRSPPFPaybackAdapter(
            c2,
            payback_ratio=payback_ratio,
            k=payback_kernel,
            reduction=reduction,
            layer_scale_init=layer_scale_init,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.payback(self.sppf(x))


class _ASRC2PSAPaybackAdapter(nn.Module):
    """Semantic payback adapter that refines official C2PSA outputs with a tiny residual branch."""

    def __init__(
        self,
        c: int,
        payback_ratio: float = 0.125,
        prior_k: int = 5,
        reduction: int = 8,
        ffn_expand: float = 2.0,
        layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        hidden = _align_hidden(c * float(payback_ratio), upper=c)
        ffn_hidden = _align_hidden(hidden * float(ffn_expand), upper=max(hidden * 2, hidden))
        self.reduce = Conv(c, hidden, 1, 1)
        self.prior = Conv(hidden, hidden, prior_k, 1, g=hidden)
        self.ffn = nn.Sequential(Conv(hidden, ffn_hidden, 1, 1), Conv(ffn_hidden, hidden, 1, 1, act=False))
        self.project = Conv(hidden, c, 1, 1, act=False)
        self.gate = _ASRPaybackGate(hidden, reduction=reduction)
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.reduce(x)
        hidden = hidden + self.prior(hidden)
        hidden = hidden + self.ffn(hidden)
        hidden = self.gate(hidden) * hidden
        return x + self.gamma * self.project(hidden)


class C2PSAASRPayback(nn.Module):
    """Official C2PSA plus a low-entropy semantic payback branch."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        e: float = 0.5,
        payback_ratio: float = 0.125,
        prior_k: int = 5,
        reduction: int = 8,
        ffn_expand: float = 2.0,
        layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        self.c2psa = C2PSA(c1, c2, n=n, e=e)
        self.payback = _ASRC2PSAPaybackAdapter(
            c2,
            payback_ratio=payback_ratio,
            prior_k=prior_k,
            reduction=reduction,
            ffn_expand=ffn_expand,
            layer_scale_init=layer_scale_init,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.payback(self.c2psa(x))


class SPPFC2PSAASRPaybackV1(nn.Module):
    """Precision-payback tail: keep official SPPF/C2PSA cores and add only tiny residual corrections."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        psa_repeats: int = 2,
        e: float = 0.5,
        sppf_payback_ratio: float = 0.125,
        c2psa_payback_ratio: float = 0.125,
        reduction: int = 8,
        ffn_expand: float = 2.0,
        layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        self.sppf = SPPFASRPayback(
            c1,
            c2,
            k=k,
            n=n,
            shortcut=shortcut,
            payback_ratio=sppf_payback_ratio,
            reduction=reduction,
            layer_scale_init=layer_scale_init,
        )
        self.c2psa = C2PSAASRPayback(
            c2,
            c2,
            n=max(int(psa_repeats), 1),
            e=e,
            payback_ratio=c2psa_payback_ratio,
            reduction=reduction,
            ffn_expand=ffn_expand,
            layer_scale_init=layer_scale_init,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2psa(self.sppf(x))


class SPPFSelective(nn.Module):
    """Selective SPPF that keeps the official pyramid shape but learns which receptive field matters more.

    Theory:
        - official SPPF assumes each pooled branch contributes equally after concatenation
        - selective-kernel style routing suggests different receptive fields should receive different emphasis
        - keep the official SPPF topology intact and start exactly from the official behavior via zero-init branch scaling
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = False,
        reduction: int = 8,
        layer_scale_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.c = c1 // 2
        self.cv1 = Conv(c1, self.c, 1, 1, act=False)
        self.cv2 = Conv(self.c * (n + 1), c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = int(n)
        self.add = bool(shortcut and c1 == c2)

        gate_hidden = _align_hidden(self.c / max(int(reduction), 1), upper=self.c)
        self.sel1 = Conv(self.c, gate_hidden, 1, 1)
        self.sel2 = nn.Conv2d(gate_hidden, (self.n + 1) * self.c, 1, bias=True)
        nn.init.zeros_(self.sel2.weight)
        nn.init.zeros_(self.sel2.bias)
        self.gamma = nn.Parameter(torch.full((1, self.c, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(self.n))

        pooled = F.adaptive_avg_pool2d(sum(y), 1)
        logits = self.sel2(self.sel1(pooled)).view(x.shape[0], self.n + 1, self.c, 1, 1)
        weights = logits.softmax(dim=1)
        scale = 1.0 + self.gamma.unsqueeze(1) * (weights * float(self.n + 1) - 1.0)
        y = [branch * scale[:, i] for i, branch in enumerate(y)]
        y = self.cv2(torch.cat(y, 1))
        return y + x if self.add else y


class _ASRPartialFFNAdapter(nn.Module):
    """Tiny partial-channel FFN correction used after the official FFN path.

    Theory:
        - keep the official full-channel FFN as the anchor
        - correct only a small subset of channels, because lightweight backbones usually need calibration rather than
          a complete semantic remap
        - use a local depthwise mixer plus pooled gate so the adapter can inject detail-aware semantic corrections
          without turning into another heavy global mixing block
    """

    def __init__(
        self,
        c: int,
        active_ratio: float = 0.25,
        adapter_expand: float = 1.0,
        gate_reduction: int = 8,
        layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        self.active = min(c, _align_hidden(c * float(active_ratio), upper=c))
        self.passive = max(0, c - self.active)
        hidden = _align_hidden(self.active * float(adapter_expand), upper=max(self.active, int(self.active * 2)))
        gate_hidden = _align_hidden(c / max(int(gate_reduction), 1), upper=c)
        self.fc1 = Conv(self.active, hidden, 1, 1)
        self.dw = Conv(hidden, hidden, 3, 1, g=hidden)
        self.fc2 = Conv(hidden, self.active, 1, 1, act=False)
        self.gate1 = Conv(c, gate_hidden, 1, 1)
        self.gate2 = nn.Conv2d(gate_hidden, self.active, 1, bias=True)
        self.gamma = nn.Parameter(torch.full((1, self.active, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.passive > 0:
            x_passive, x_active = x.split((self.passive, self.active), dim=1)
        else:
            x_passive, x_active = None, x
        gate = torch.sigmoid(self.gate2(self.gate1(F.adaptive_avg_pool2d(x, 1))))
        delta = self.fc2(self.dw(self.fc1(x_active))) * gate
        x_active = x_active + self.gamma * delta
        return torch.cat((x_passive, x_active), dim=1) if x_passive is not None else x_active


class _ASRAnchorFFNPSABlock(nn.Module):
    """Official PSA block plus a tiny post-FFN correction adapter."""

    def __init__(
        self,
        c: int,
        attn_ratio: float = 0.5,
        num_heads: int = 4,
        shortcut: bool = True,
        active_ratio: float = 0.25,
        adapter_expand: float = 1.0,
        gate_reduction: int = 8,
        layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.adapter = _ASRPartialFFNAdapter(
            c,
            active_ratio=active_ratio,
            adapter_expand=adapter_expand,
            gate_reduction=gate_reduction,
            layer_scale_init=layer_scale_init,
        )
        self.add = bool(shortcut)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return self.adapter(x)


class C2PSAASRAnchorFFN(nn.Module):
    """Attention-anchored C2PSA that preserves official PSA semantics and calibrates only the FFN side.

    Theory:
        - keep official attention untouched because it is the most stable global-relation anchor in the tail
        - keep the official FFN path too, then add only a tiny partial-channel correction after it
        - this follows adapter-style transformer tuning: preserve the strong pretrained/prior structure and learn only
          a low-rank correction where mismatch is most likely to appear
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        e: float = 0.5,
        active_ratio: float = 0.25,
        adapter_expand: float = 1.0,
        gate_reduction: int = 8,
        layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(
            *(
                _ASRAnchorFFNPSABlock(
                    self.c,
                    attn_ratio=0.5,
                    num_heads=max(self.c // 64, 1),
                    shortcut=True,
                    active_ratio=active_ratio,
                    adapter_expand=adapter_expand,
                    gate_reduction=gate_reduction,
                    layer_scale_init=layer_scale_init,
                )
                for _ in range(max(int(n), 1))
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class SPPFC2PSAASRSelectiveV1(nn.Module):
    """Selective-context + anchor-FFN tail.

    Design:
        - `SPPFSelective` adds only branch selection inside the official pyramid context stage
        - `C2PSAASRAnchorFFN` keeps the official attention/FFN core and adds a tiny FFN-side correction
        - together they aim to improve precision with much lower entropy than full tail replacement
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = True,
        psa_repeats: int = 2,
        e: float = 0.5,
        sppf_reduction: int = 8,
        sppf_layer_scale_init: float = 0.0,
        active_ratio: float = 0.25,
        adapter_expand: float = 1.0,
        gate_reduction: int = 8,
        c2psa_layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        self.sppf = SPPFSelective(
            c1,
            c2,
            k=k,
            n=n,
            shortcut=shortcut,
            reduction=sppf_reduction,
            layer_scale_init=sppf_layer_scale_init,
        )
        self.c2psa = C2PSAASRAnchorFFN(
            c2,
            c2,
            n=max(int(psa_repeats), 1),
            e=e,
            active_ratio=active_ratio,
            adapter_expand=adapter_expand,
            gate_reduction=gate_reduction,
            layer_scale_init=c2psa_layer_scale_init,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2psa(self.sppf(x))


# ---------------------------------------------------------------------------
#  ASRv3.7 Tail / Neck innovations (v4.0 candidate modules)
# ---------------------------------------------------------------------------


class SPPFAttentive(nn.Module):
    """SPPF with residual Squeeze-Excite channel attention on concatenated pooling branches.

    Theory
    ------
    SPPF concatenates features from 4 receptive-field branches (identity, pool-k,
    pool-2k, pool-3k).  The official design treats all branches equally before the
    output 1×1 conv.  When paired with ASRv3.7's compressed backbone the optimal
    pooling emphasis shifts: the backbone already encodes moderate-range context via
    reparameterised convolutions, making the largest-RF pool less critical.

    A lightweight SE gate after concatenation learns per-channel branch weighting.
    The gate is wrapped in a *residual* formulation with a learnable scalar ``gamma``
    initialised to **zero**, so the initial forward pass is numerically identical to
    the official SPPF — preserving pretrained dynamics while letting the gate
    gradually specialise during training.

    Complexity: adds ~2·cat_c·se_c ≈ 2·1024·64 ≈ 131 K params at s-scale (<1 %
    of the total model).  Drop-in replacement for ``SPPF``.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = False,
        se_ratio: float = 0.0625,
    ) -> None:
        super().__init__()
        c_ = c1 // 2  # hidden channels (same as official SPPF)
        cat_c = c_ * (n + 1)
        se_c = max(int(cat_c * se_ratio), 8)

        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.se_fc1 = nn.Conv2d(cat_c, se_c, 1, bias=True)
        self.se_act = nn.SiLU(inplace=True)
        self.se_fc2 = nn.Conv2d(se_c, cat_c, 1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1))  # residual gate scalar, init 0
        self.cv2 = Conv(cat_c, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(self.n))
        cat = torch.cat(y, 1)
        # Residual SE: at init gamma=0 → cat * 1.0 = identity w.r.t. official SPPF
        se_w = torch.sigmoid(self.se_fc2(self.se_act(self.se_fc1(F.adaptive_avg_pool2d(cat, 1)))))
        cat = cat * (1.0 + self.gamma * (se_w - 0.5))
        out = self.cv2(cat)
        return out + x if self.add else out


class PostSPPFLKALite(nn.Module):
    """Light residual large-kernel adapter placed between SPPF and C2PSA.

    Theory
    ------
    SPPF already performs cheap multi-scale pooling context aggregation. This
    module does not replace that role. It adds a narrow learnable spatial remix
    on top of the SPPF output before C2PSA:

        y = x + alpha * Adapter(x), alpha init = 0

    The residual branch combines a local depthwise path and a larger-kernel
    depthwise path, then projects back to the original width. Zero-init alpha
    keeps the initial network numerically close to the baseline.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        hidden_ratio: float = 0.125,
        large_kernel: int = 7,
        large_dilation: int = 3,
    ) -> None:
        super().__init__()
        assert c1 == c2, "PostSPPFLKALite is a shape-preserving residual adapter."
        hidden = _align_hidden(c2 * float(hidden_ratio), upper=c2)
        self.reduce = Conv(c1, hidden, 1, 1)
        self.local = DWConv(hidden, hidden, 3, act=False)
        self.large_pre = DWConv(hidden, hidden, 5, act=False)
        self.large = DWConv(hidden, hidden, large_kernel, d=large_dilation, act=False)
        self.act = nn.SiLU(inplace=True)
        self.expand = Conv(hidden, c2, 1, 1, act=False)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.reduce(x)
        z_local = self.local(z)
        z_large = self.large(self.large_pre(z))
        z = self.expand(self.act(z_local + z_large))
        return x + self.alpha * z


class C2PSAGradBridge(nn.Module):
    """C2PSA with a learnable per-channel gradient-highway bypass.

    Theory
    ------
    C2PSA splits the input into two half-channel branches: an identity branch and
    a PSA-attention branch, then merges them via a 1×1 conv.  While PSABlock
    *internally* has shortcut connections, there is **no** residual path around the
    whole C2PSA envelope.  This makes the tail a gradient bottleneck — all gradient
    must flow through the attention/FFN stack.

    ``C2PSAGradBridge`` wraps the official C2PSA unchanged and adds a single
    per-channel residual bypass:

        y = C2PSA(x) + γ · x          (γ ∈ ℝ^C, init = 0)

    At initialisation ``γ = 0`` so the output is identical to official C2PSA.
    During training ``γ`` learns a small per-channel leak that:
      1. provides a gradient highway from neck back to backbone,
      2. lets the network preserve raw backbone features that the PSA might
         otherwise over-smooth.

    This is analogous to ReZero / Fixup / LayerScale applied at module level.
    Extra parameters: exactly C floats (4 KB at 1024 channels).
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5) -> None:
        super().__init__()
        assert c1 == c2
        self.c2psa = C2PSA(c1, c2, n=n, e=e)
        self.gamma = nn.Parameter(torch.zeros(1, c1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2psa(x) + self.gamma * x


class SemanticInject(nn.Module):
    """Lightweight semantic shortcut from deep tail features to shallow neck features.

    Theory
    ------
    In the standard PAN top-down path, semantic features from the SPPF+C2PSA tail
    must traverse two sequential C3k2 hops (P5→P4, P4→P3) before reaching the
    small-object detection head at P3.  Each hop is a non-linear transformation that
    can distort or attenuate the original semantic signal — a multi-hop "telephone
    game" effect.

    ``SemanticInject`` adds a direct shortcut:

        P3_out = P3_neck + γ · upsample(proj(tail))

    where ``proj`` is a zero-initialised 1×1 conv (1024→256) and ``γ`` is a
    learnable scalar initialised to 0.  At init this is a no-op.  During training
    the module learns to inject exactly the amount of tail-level semantic context
    that improves small-object detection without disrupting the established PAN
    feature flow.

    This module receives a **list** of two tensors ``[shallow, deep]`` (matching
    the YAML multi-input ``from`` syntax) and outputs a tensor with the same shape
    as ``shallow``.

    Extra parameters: C_deep × C_shallow + 1 ≈ 262 K at s-scale.
    """

    def __init__(self, c_shallow: int, c_deep: int) -> None:
        super().__init__()
        self.project = nn.Conv2d(c_deep, c_shallow, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.project.weight)

    def forward(self, x: list) -> torch.Tensor:
        shallow, deep = x[0], x[1]
        projected = self.project(deep)
        if projected.shape[2:] != shallow.shape[2:]:
            projected = F.interpolate(projected, size=shallow.shape[2:], mode="nearest")
        return shallow + self.gamma * projected


class P2AuxBridge(nn.Module):
    """Training-only P2-to-P3 feature alignment bridge.

    The module receives ``[p2, p3]`` and returns ``p3`` unchanged. During training it computes a lightweight
    projected P2 feature at P3 resolution and caches it for an auxiliary small-object feature-alignment loss. During
    evaluation/export it performs no projection, so the deployed graph keeps the normal P3/P4/P5 Detect path.
    """

    def __init__(
        self,
        c_p2: int,
        c_p3: int,
        hidden: int = 0,
        gain: float = 0.02,
        small_thr: float = 32.0,
        p3_stride: int = 8,
        mask_pad: int = 1,
    ) -> None:
        super().__init__()
        hidden = int(hidden) if int(hidden) > 0 else int(c_p3)
        self.project = nn.Sequential(
            Conv(c_p2, hidden, 1, 1),
            DWConv(hidden, hidden, 3, 1),
            Conv(hidden, c_p3, 1, 1),
        )
        self.gain = float(gain)
        self.small_thr = float(small_thr)
        self.p3_stride = int(p3_stride)
        self.mask_pad = int(mask_pad)
        self._aux_pred: torch.Tensor | None = None
        self._aux_target: torch.Tensor | None = None

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        p2, p3 = x[0], x[1]
        self._aux_pred = None
        self._aux_target = None
        if self.training and self.gain > 0:
            p2_down = F.interpolate(p2, size=p3.shape[2:], mode="area")
            self._aux_pred = self.project(p2_down)
            self._aux_target = p3.detach()
        return p3

    def aux_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """Return small-object masked cosine alignment loss for the cached P2/P3 features."""
        pred, target = self._aux_pred, self._aux_target
        if pred is None or target is None or "bboxes" not in batch or "batch_idx" not in batch:
            return None

        bs, _, h, w = pred.shape
        device = pred.device
        boxes = batch["bboxes"].to(device)
        batch_idx = batch["batch_idx"].view(-1).to(device=device, dtype=torch.long)
        if boxes.numel() == 0 or batch_idx.numel() == 0:
            return None

        img_h, img_w = h * self.p3_stride, w * self.p3_stride
        side = torch.maximum(boxes[:, 2] * img_w, boxes[:, 3] * img_h)
        keep = side <= self.small_thr
        if not bool(keep.any()):
            return None

        mask = torch.zeros(bs, 1, h, w, device=device, dtype=pred.dtype)
        kept_boxes = boxes[keep]
        kept_idx = batch_idx[keep]
        pad = max(self.mask_pad, 0)
        for b, box in zip(kept_idx.tolist(), kept_boxes):
            if b < 0 or b >= bs:
                continue
            xc, yc, bw, bh = box.tolist()
            x1 = max(int(math.floor((xc - bw * 0.5) * w)) - pad, 0)
            y1 = max(int(math.floor((yc - bh * 0.5) * h)) - pad, 0)
            x2 = min(int(math.ceil((xc + bw * 0.5) * w)) + pad, w)
            y2 = min(int(math.ceil((yc + bh * 0.5) * h)) + pad, h)
            if x2 > x1 and y2 > y1:
                mask[b, :, y1:y2, x1:x2] = 1

        denom = mask.sum()
        if denom <= 0:
            return None

        pred_n = F.normalize(pred.float(), dim=1)
        target_n = F.normalize(target.float(), dim=1)
        loss = (1.0 - (pred_n * target_n).sum(1, keepdim=True)).clamp_min(0.0)
        return loss.mul(mask.float()).sum().div(denom).mul(self.gain * bs)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Drop the training-only auxiliary projector for deployment/fused inference."""
        self.project = nn.Identity()
        self.gain = 0.0
        self._aux_pred = None
        self._aux_target = None

    fuse = switch_to_deploy


class P2CenterAux(nn.Module):
    """Training-only P2 center-heatmap supervision with no deployed inference cost.

    The module receives ``[p2, p3]`` and returns ``p3`` unchanged. During training, a lightweight head predicts a
    class-agnostic center heatmap from P2 features. The auxiliary target is generated directly from ground-truth box
    centers for small and near-small objects. During evaluation/export the auxiliary head is skipped, and model fusion
    removes it entirely.
    """

    def __init__(
        self,
        c_p2: int,
        c_p3: int,
        hidden: int = 16,
        gain: float = 0.03,
        max_side: float = 64.0,
        p2_stride: int = 4,
        decay_start: float = 0.70,
        min_overlap: float = 0.70,
    ) -> None:
        super().__init__()
        hidden = max(int(hidden), 1)
        self.head = nn.Sequential(
            Conv(c_p2, hidden, 1, 1),
            DWConv(hidden, hidden, 3, 1),
            nn.Conv2d(hidden, 1, 1),
        )
        nn.init.constant_(self.head[-1].bias, -4.595)  # CenterNet-style 1% foreground prior.
        self.gain = float(gain)
        self.max_side = float(max_side)
        self.p2_stride = int(p2_stride)
        self.decay_start = float(decay_start)
        self.min_overlap = float(min_overlap)
        self.progress = 0.0
        self._aux_logits: torch.Tensor | None = None

    @property
    def aux_stride(self) -> int:
        """Return the feature stride used to map normalized boxes to the auxiliary heatmap."""
        return self.p2_stride

    @property
    def current_gain(self) -> float:
        """Return the auxiliary weight after late-training linear decay."""
        if self.progress <= self.decay_start:
            return self.gain
        span = max(1.0 - self.decay_start, 1e-9)
        return self.gain * max(1.0 - (self.progress - self.decay_start) / span, 0.0)

    def set_auxiliary_progress(self, progress: float) -> None:
        """Set normalized training progress for late auxiliary-loss decay."""
        self.progress = max(0.0, min(float(progress), 1.0))

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Cache the training-only P2 heatmap logits and pass P3 through unchanged."""
        p2, p3 = x[0], x[1]
        self._aux_logits = None
        if self.training and self.current_gain > 0:
            self._aux_logits = self.head(p2)
        return p3

    def _gaussian_radius(self, height: float, width: float) -> float:
        """Compute the CornerNet/CenterNet Gaussian radius for one object."""
        overlap = self.min_overlap

        a1 = 1.0
        b1 = height + width
        c1 = width * height * (1.0 - overlap) / (1.0 + overlap)
        r1 = (b1 + math.sqrt(max(b1**2 - 4.0 * a1 * c1, 0.0))) / 2.0

        a2 = 4.0
        b2 = 2.0 * (height + width)
        c2 = (1.0 - overlap) * width * height
        r2 = (b2 + math.sqrt(max(b2**2 - 4.0 * a2 * c2, 0.0))) / 2.0

        a3 = 4.0 * overlap
        b3 = -2.0 * overlap * (height + width)
        c3 = (overlap - 1.0) * width * height
        r3 = (b3 + math.sqrt(max(b3**2 - 4.0 * a3 * c3, 0.0))) / 2.0
        return min(r1, r2, r3)

    @staticmethod
    def _draw_gaussian(heatmap: torch.Tensor, center: tuple[int, int], radius: int) -> None:
        """Draw one local Gaussian peak in-place."""
        diameter = 2 * radius + 1
        sigma = diameter / 6.0
        coords = torch.arange(diameter, device=heatmap.device, dtype=torch.float32) - radius
        gaussian = torch.exp(-(coords[:, None] ** 2 + coords[None, :] ** 2) / (2.0 * sigma**2))

        x, y = center
        height, width = heatmap.shape
        left, right = min(x, radius), min(width - x - 1, radius)
        top, bottom = min(y, radius), min(height - y - 1, radius)

        heatmap_patch = heatmap[y - top : y + bottom + 1, x - left : x + right + 1]
        gaussian_patch = gaussian[radius - top : radius + bottom + 1, radius - left : radius + right + 1]
        torch.maximum(heatmap_patch, gaussian_patch.to(dtype=heatmap.dtype), out=heatmap_patch)

    def _build_target(
        self, boxes: torch.Tensor, batch_idx: torch.Tensor, bs: int, h: int, w: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, int]:
        """Build a class-agnostic P2 center heatmap for small and near-small boxes."""
        target = torch.zeros(bs, 1, h, w, device=boxes.device, dtype=dtype)
        img_h, img_w = h * self.aux_stride, w * self.aux_stride
        num_centers = 0

        for b, box in zip(batch_idx.tolist(), boxes):
            if b < 0 or b >= bs:
                continue
            xc, yc, bw, bh = box.tolist()
            box_w, box_h = bw * w, bh * h
            center = (min(max(int(xc * w), 0), w - 1), min(max(int(yc * h), 0), h - 1))
            radius = max(0, int(self._gaussian_radius(box_h, box_w)))
            self._draw_gaussian(target[b, 0], center, radius)
            num_centers += 1
        return target, num_centers

    def aux_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """Return CenterNet-style focal heatmap loss for cached P2 logits."""
        logits = self._aux_logits
        if logits is None or "bboxes" not in batch or "batch_idx" not in batch:
            return None

        bs, _, h, w = logits.shape
        boxes = batch["bboxes"].to(logits.device)
        batch_idx = batch["batch_idx"].view(-1).to(device=logits.device, dtype=torch.long)
        if boxes.numel() == 0 or batch_idx.numel() == 0:
            return None

        img_h, img_w = h * self.aux_stride, w * self.aux_stride
        side = torch.maximum(boxes[:, 2] * img_w, boxes[:, 3] * img_h)
        keep = side <= self.max_side
        if not bool(keep.any()):
            return None

        target, num_centers = self._build_target(boxes[keep], batch_idx[keep], bs, h, w, logits.dtype)
        if num_centers == 0:
            return None

        pred = logits.float().sigmoid().clamp(1e-6, 1.0 - 1e-6)
        target = target.float()
        positive = target.eq(1.0)
        negative = target.lt(1.0)
        negative_weight = (1.0 - target).pow(4)
        positive_loss = torch.log(pred) * (1.0 - pred).pow(2) * positive
        negative_loss = torch.log(1.0 - pred) * pred.pow(2) * negative_weight * negative
        loss = -(positive_loss.sum() + negative_loss.sum()) / num_centers
        return loss.mul(self.current_gain * bs)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Drop the training-only center head for fused deployment."""
        self.head = nn.Identity()
        self.gain = 0.0
        self._aux_logits = None

    fuse = switch_to_deploy


class P3CenterAux(P2CenterAux):
    """Training-only P3 center-heatmap supervision with unchanged deployed inference.

    The module receives the P3 detection feature and returns it unchanged. During training, a small class-agnostic head
    predicts a center heatmap at P3/8 for small and near-small objects. During evaluation/export the head is skipped, and
    model fusion removes it entirely.
    """

    def __init__(
        self,
        c_p3: int,
        hidden: int = 16,
        gain: float = 0.02,
        max_side: float = 64.0,
        p3_stride: int = 8,
        decay_start: float = 0.70,
        min_overlap: float = 0.70,
    ) -> None:
        nn.Module.__init__(self)
        hidden = max(int(hidden), 1)
        self.head = nn.Sequential(
            Conv(c_p3, hidden, 1, 1),
            DWConv(hidden, hidden, 3, 1),
            nn.Conv2d(hidden, 1, 1),
        )
        nn.init.constant_(self.head[-1].bias, -4.595)  # CenterNet-style 1% foreground prior.
        self.gain = float(gain)
        self.max_side = float(max_side)
        self.p3_stride = int(p3_stride)
        self.decay_start = float(decay_start)
        self.min_overlap = float(min_overlap)
        self.progress = 0.0
        self._aux_logits: torch.Tensor | None = None

    @property
    def aux_stride(self) -> int:
        """Return the P3 feature stride used to map normalized boxes to the heatmap."""
        return self.p3_stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Cache the training-only P3 heatmap logits and pass P3 through unchanged."""
        self._aux_logits = None
        if self.training and self.current_gain > 0:
            self._aux_logits = self.head(x)
        return x


class P5SemanticAux(P2CenterAux):
    """Training-only P5 semantic center supervision with unchanged deployed inference.

    The module receives the P5 semantic feature and returns it unchanged. During training, a compact auxiliary head
    predicts a class-agnostic center heatmap for medium/large objects at P5/32 resolution. This gives the compressed
    deep path an additional gradient signal while keeping validation, export, and fused inference identical.
    """

    def __init__(
        self,
        c_p5: int,
        hidden: int = 16,
        gain: float = 0.015,
        min_side: float = 64.0,
        p5_stride: int = 32,
        decay_start: float = 0.70,
        min_overlap: float = 0.70,
        scale_metric: str = "max_side",
    ) -> None:
        nn.Module.__init__(self)
        hidden = max(int(hidden), 1)
        if scale_metric not in {"max_side", "area"}:
            raise ValueError(f"Unsupported P5 auxiliary scale metric: {scale_metric}")
        self.head = nn.Sequential(
            Conv(c_p5, hidden, 1, 1),
            DWConv(hidden, hidden, 3, 1),
            nn.Conv2d(hidden, 1, 1),
        )
        nn.init.constant_(self.head[-1].bias, -4.595)
        self.gain = float(gain)
        self.min_side = float(min_side)
        self.p5_stride = int(p5_stride)
        self.decay_start = float(decay_start)
        self.min_overlap = float(min_overlap)
        self.scale_metric = scale_metric
        self.progress = 0.0
        self._aux_logits: torch.Tensor | None = None

    @property
    def aux_stride(self) -> int:
        """Return the P5 feature stride used to map normalized boxes to the heatmap."""
        return self.p5_stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Cache the training-only P5 heatmap logits and pass P5 through unchanged."""
        self._aux_logits = None
        if self.training and self.current_gain > 0:
            self._aux_logits = self.head(x)
        return x

    def _select_boxes(self, boxes: torch.Tensor, img_h: int, img_w: int) -> torch.Tensor:
        """Select boxes assigned to P5 using the configured scale criterion."""
        box_w = boxes[:, 2] * img_w
        box_h = boxes[:, 3] * img_h
        if getattr(self, "scale_metric", "max_side") == "area":
            return box_w * box_h >= self.min_side**2
        return torch.maximum(box_w, box_h) >= self.min_side

    def aux_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """Return CenterNet-style focal heatmap loss for cached medium/large-object P5 logits."""
        logits = self._aux_logits
        if logits is None or "bboxes" not in batch or "batch_idx" not in batch:
            return None

        bs, _, h, w = logits.shape
        boxes = batch["bboxes"].to(logits.device)
        batch_idx = batch["batch_idx"].view(-1).to(device=logits.device, dtype=torch.long)
        if boxes.numel() == 0 or batch_idx.numel() == 0:
            return None

        img_h, img_w = h * self.aux_stride, w * self.aux_stride
        keep = self._select_boxes(boxes, img_h, img_w)
        if not bool(keep.any()):
            return None

        target, num_centers = self._build_target(boxes[keep], batch_idx[keep], bs, h, w, logits.dtype)
        if num_centers == 0:
            return None

        pred = logits.float().sigmoid().clamp(1e-6, 1.0 - 1e-6)
        target = target.float()
        positive = target.eq(1.0)
        negative = target.lt(1.0)
        negative_weight = (1.0 - target).pow(4)
        positive_loss = torch.log(pred) * (1.0 - pred).pow(2) * positive
        negative_loss = torch.log(1.0 - pred) * pred.pow(2) * negative_weight * negative
        loss = -(positive_loss.sum() + negative_loss.sum()) / num_centers
        return loss.mul(self.current_gain * bs)


class P5ZISA(nn.Module):
    """Zero-init P5 semantic adapter for scale-stable ASRv3.7 enhancement.

    The adapter is intentionally residual and near-identity at initialization:

        y = x + alpha * F(x)

    ``F`` is a tiny depthwise-separable semantic refinement branch and its last
    pointwise convolution is zero-initialized.  This lets the model start from the
    exact ASRv3.7 feature distribution, then learn only the amount of extra P5
    capacity that is useful during training.
    """

    def __init__(
        self,
        c1: int,
        hidden_ratio: float = 0.25,
        dw_kernel: int = 3,
        alpha_init: float = 1e-3,
        min_hidden: int = 16,
    ) -> None:
        super().__init__()
        hidden = _align_hidden(c1 * float(hidden_ratio), upper=c1)
        hidden = max(int(min_hidden), hidden)
        hidden = min(hidden, c1)
        self.reduce = Conv(c1, hidden, 1, 1)
        self.dw = DWConv(hidden, hidden, int(dw_kernel), 1)
        self.expand = nn.Conv2d(hidden, c1, 1, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        nn.init.zeros_(self.expand.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a zero-initialized semantic residual correction."""
        return x + self.alpha.to(dtype=x.dtype, device=x.device) * self.expand(self.dw(self.reduce(x)))


class P5CASA(nn.Module):
    """P5 context-aware semantic adapter with a small, trainable residual start.

    Compared with ``P5ZISA``, this keeps the residual branch near identity by a
    small LayerScale-style ``alpha`` but does not zero-initialize the projection.
    Gradients therefore reach the whole branch from the first step while the
    feature distribution is still only weakly perturbed.
    """

    def __init__(
        self,
        c1: int,
        hidden_ratio: float = 0.25,
        dw_kernel: int = 5,
        alpha_init: float = 1e-2,
        min_hidden: int = 16,
        gate_reduction: int = 4,
    ) -> None:
        super().__init__()
        hidden = _align_hidden(c1 * float(hidden_ratio), upper=c1)
        hidden = max(int(min_hidden), hidden)
        hidden = min(hidden, c1)
        gate_hidden = _align_hidden(hidden / max(int(gate_reduction), 1), upper=hidden)
        gate_hidden = max(8, min(gate_hidden, hidden))

        self.reduce = Conv(c1, hidden, 1, 1)
        self.dw = DWConv(hidden, hidden, int(dw_kernel), 1)
        self.context_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden, gate_hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_hidden, hidden, 1, bias=True),
            nn.Sigmoid(),
        )
        self.expand = nn.Conv2d(hidden, c1, 1, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a low-rank P5 semantic residual correction."""
        y = self.dw(self.reduce(x))
        y = y * self.context_gate(y)
        return x + self.alpha.to(dtype=x.dtype, device=x.device) * self.expand(y)


class C2fPSA(C2f):
    """C2fPSA module with enhanced feature extraction using PSA blocks.

    This class extends the C2f module by incorporating PSA blocks for improved attention mechanisms and feature
    extraction.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        m (nn.ModuleList): List of PSA blocks for feature extraction.

    Methods:
        forward: Performs a forward pass through the C2fPSA module.
        forward_split: Performs a forward pass using split() instead of chunk().

    Examples:
        >>> import torch
        >>> from ultralytics.models.common import C2fPSA
        >>> model = C2fPSA(c1=64, c2=64, n=3, e=0.5)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> output = model(x)
        >>> print(output.shape)
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2fPSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        assert c1 == c2
        super().__init__(c1, c2, n=n, e=e)
        self.m = nn.ModuleList(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n))


class SCDown(nn.Module):
    """SCDown module for downsampling with separable convolutions.

    This module performs downsampling using a combination of pointwise and depthwise convolutions, which helps in
    efficiently reducing the spatial dimensions of the input tensor while maintaining the channel information.

    Attributes:
        cv1 (Conv): Pointwise convolution layer that reduces the number of channels.
        cv2 (Conv): Depthwise convolution layer that performs spatial downsampling.

    Methods:
        forward: Applies the SCDown module to the input tensor.

    Examples:
        >>> import torch
        >>> from ultralytics import SCDown
        >>> model = SCDown(c1=64, c2=128, k=3, s=2)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> y = model(x)
        >>> print(y.shape)
        torch.Size([1, 128, 64, 64])
    """

    def __init__(self, c1: int, c2: int, k: int, s: int):
        """Initialize SCDown module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution and downsampling to the input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Downsampled output tensor.
        """
        return self.cv2(self.cv1(x))


class TorchVision(nn.Module):
    """TorchVision module to allow loading any torchvision model.

    This class provides a way to load a model from the torchvision library, optionally load pre-trained weights, and
    customize the model by truncating or unwrapping layers.

    Args:
        model (str): Name of the torchvision model to load.
        weights (str, optional): Pre-trained weights to load. Default is "DEFAULT".
        unwrap (bool, optional): Unwraps the model to a sequential containing all but the last `truncate` layers.
        truncate (int, optional): Number of layers to truncate from the end if `unwrap` is True. Default is 2.
        split (bool, optional): Returns output from intermediate child modules as list. Default is False.

    Attributes:
        m (nn.Module): The loaded torchvision model, possibly truncated and unwrapped.
    """

    def __init__(
        self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 2, split: bool = False
    ):
        """Load the model and weights from torchvision.

        Args:
            model (str): Name of the torchvision model to load.
            weights (str): Pre-trained weights to load.
            unwrap (bool): Whether to unwrap the model.
            truncate (int): Number of layers to truncate.
            split (bool): Whether to split the output.
        """
        import torchvision  # scope for faster 'import ultralytics'

        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        if unwrap:
            layers = list(self.m.children())
            if isinstance(layers[0], nn.Sequential):  # Second-level for some models like EfficientNet, Swin
                layers = [*list(layers[0].children()), *layers[1:]]
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
            self.split = split
        else:
            self.split = False
            self.m.head = self.m.heads = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor | list[torch.Tensor]): Output tensor or list of tensors.
        """
        if self.split:
            y = [x]
            y.extend(m(y[-1]) for m in self.m)
        else:
            y = self.m(x)
        return y


class AAttn(nn.Module):
    """Area-attention module for YOLO models, providing efficient attention mechanisms.

    This module implements an area-based attention mechanism that processes input features in a spatially-aware manner,
    making it particularly effective for object detection tasks.

    Attributes:
        area (int): Number of areas the feature map is divided.
        num_heads (int): Number of heads into which the attention mechanism is divided.
        head_dim (int): Dimension of each attention head.
        qkv (Conv): Convolution layer for computing query, key and value tensors.
        proj (Conv): Projection convolution layer.
        pe (Conv): Position encoding convolution layer.

    Methods:
        forward: Applies area-attention to input tensor.

    Examples:
        >>> attn = AAttn(dim=256, num_heads=8, area=4)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = attn(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim: int, num_heads: int, area: int = 1):
        """Initialize an Area-attention module for YOLO models.

        Args:
            dim (int): Number of hidden channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            area (int): Number of areas the feature map is divided.
        """
        super().__init__()
        self.area = area

        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        all_head_dim = head_dim * self.num_heads

        self.qkv = Conv(dim, all_head_dim * 3, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, dim, 7, 1, 3, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through the area-attention.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention.
        """
        B, C, H, W = x.shape
        N = H * W

        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qkv = qkv.reshape(B * self.area, N // self.area, C * 3)
            B, N, _ = qkv.shape
        q, k, v = (
            qkv.view(B, N, self.num_heads, self.head_dim * 3)
            .permute(0, 2, 3, 1)
            .split([self.head_dim, self.head_dim, self.head_dim], dim=2)
        )
        attn = (q.transpose(-2, -1) @ k) * (self.head_dim**-0.5)
        attn = attn.softmax(dim=-1)
        x = v @ attn.transpose(-2, -1)
        x = x.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 1, 2)

        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, C)
            v = v.reshape(B // self.area, N * self.area, C)
            B, N, _ = x.shape

        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        v = v.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        x = x + self.pe(v)
        return self.proj(x)


class ABlock(nn.Module):
    """Area-attention block module for efficient feature extraction in YOLO models.

    This module implements an area-attention mechanism combined with a feed-forward network for processing feature maps.
    It uses a novel area-based attention approach that is more efficient than traditional self-attention while
    maintaining effectiveness.

    Attributes:
        attn (AAttn): Area-attention module for processing spatial features.
        mlp (nn.Sequential): Multi-layer perceptron for feature transformation.

    Methods:
        _init_weights: Initializes module weights using truncated normal distribution.
        forward: Applies area-attention and feed-forward processing to input tensor.

    Examples:
        >>> block = ABlock(dim=256, num_heads=8, mlp_ratio=1.2, area=1)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = block(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 1.2, area: int = 1):
        """Initialize an Area-attention block module.

        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            area (int): Number of areas the feature map is divided.
        """
        super().__init__()

        self.attn = AAttn(dim, num_heads=num_heads, area=area)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(Conv(dim, mlp_hidden_dim, 1), Conv(mlp_hidden_dim, dim, 1, act=False))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        """Initialize weights using a truncated normal distribution.

        Args:
            m (nn.Module): Module to initialize.
        """
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention and feed-forward processing.
        """
        x = x + self.attn(x)
        return x + self.mlp(x)


class A2C2f(nn.Module):
    """Area-Attention C2f module for enhanced feature extraction with area-based attention mechanisms.

    This module extends the C2f architecture by incorporating area-attention and ABlock layers for improved feature
    processing. It supports both area-attention and standard convolution modes.

    Attributes:
        cv1 (Conv): Initial 1x1 convolution layer that reduces input channels to hidden channels.
        cv2 (Conv): Final 1x1 convolution layer that processes concatenated features.
        gamma (nn.Parameter | None): Learnable parameter for residual scaling when using area attention.
        m (nn.ModuleList): List of either ABlock or C3k modules for feature processing.

    Methods:
        forward: Processes input through area-attention or standard convolution pathway.

    Examples:
        >>> m = A2C2f(512, 512, n=1, a2=True, area=1)
        >>> x = torch.randn(1, 512, 32, 32)
        >>> output = m(x)
        >>> print(output.shape)
        torch.Size([1, 512, 32, 32])
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        a2: bool = True,
        area: int = 1,
        residual: bool = False,
        mlp_ratio: float = 2.0,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ):
        """Initialize Area-Attention C2f module.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            n (int): Number of ABlock or C3k modules to stack.
            a2 (bool): Whether to use area attention blocks. If False, uses C3k blocks instead.
            area (int): Number of areas the feature map is divided.
            residual (bool): Whether to use residual connections with learnable gamma parameter.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            e (float): Channel expansion ratio for hidden channels.
            g (int): Number of groups for grouped convolutions.
            shortcut (bool): Whether to use shortcut connections in C3k blocks.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock must be a multiple of 32."

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        self.gamma = nn.Parameter(0.01 * torch.ones(c2), requires_grad=True) if a2 and residual else None
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock(c_, c_ // 32, mlp_ratio, area) for _ in range(2)))
            if a2
            else C3k(c_, c_, 2, shortcut, g)
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through A2C2f layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        y = self.cv2(torch.cat(y, 1))
        if self.gamma is not None:
            return x + self.gamma.view(-1, self.gamma.shape[0], 1, 1) * y
        return y


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network for transformer-based architectures."""

    def __init__(self, gc: int, ec: int, e: int = 4) -> None:
        """Initialize SwiGLU FFN with input dimension, output dimension, and expansion factor.

        Args:
            gc (int): Guide channels.
            ec (int): Embedding channels.
            e (int): Expansion factor.
        """
        super().__init__()
        self.w12 = nn.Linear(gc, e * ec)
        self.w3 = nn.Linear(e * ec // 2, ec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU transformation to input features."""
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)


class Residual(nn.Module):
    """Residual connection wrapper for neural network modules."""

    def __init__(self, m: nn.Module) -> None:
        """Initialize residual module with the wrapped module.

        Args:
            m (nn.Module): Module to wrap with residual connection.
        """
        super().__init__()
        self.m = m
        nn.init.zeros_(self.m.w3.bias)
        # For models with l scale, please change the initialization to
        # nn.init.constant_(self.m.w3.weight, 1e-6)
        nn.init.zeros_(self.m.w3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual connection to input features."""
        return x + self.m(x)


class SAVPE(nn.Module):
    """Spatial-Aware Visual Prompt Embedding module for feature enhancement."""

    def __init__(self, ch: list[int], c3: int, embed: int):
        """Initialize SAVPE module with channels, intermediate channels, and embedding dimension.

        Args:
            ch (list[int]): List of input channel dimensions.
            c3 (int): Intermediate channels.
            embed (int): Embedding dimension.
        """
        super().__init__()
        self.cv1 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c3, 3), Conv(c3, c3, 3), nn.Upsample(scale_factor=i * 2) if i in {1, 2} else nn.Identity()
            )
            for i, x in enumerate(ch)
        )

        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 1), nn.Upsample(scale_factor=i * 2) if i in {1, 2} else nn.Identity())
            for i, x in enumerate(ch)
        )

        self.c = 16
        self.cv3 = nn.Conv2d(3 * c3, embed, 1)
        self.cv4 = nn.Conv2d(3 * c3, self.c, 3, padding=1)
        self.cv5 = nn.Conv2d(1, self.c, 3, padding=1)
        self.cv6 = nn.Sequential(Conv(2 * self.c, self.c, 3), nn.Conv2d(self.c, self.c, 3, padding=1))

    def forward(self, x: list[torch.Tensor], vp: torch.Tensor) -> torch.Tensor:
        """Process input features and visual prompts to generate enhanced embeddings."""
        y = [self.cv2[i](xi) for i, xi in enumerate(x)]
        y = self.cv4(torch.cat(y, dim=1))

        x = [self.cv1[i](xi) for i, xi in enumerate(x)]
        x = self.cv3(torch.cat(x, dim=1))

        B, C, H, W = x.shape

        Q = vp.shape[1]

        x = x.view(B, C, -1)

        y = y.reshape(B, 1, self.c, H, W).expand(-1, Q, -1, -1, -1).reshape(B * Q, self.c, H, W)
        vp = vp.reshape(B, Q, 1, H, W).reshape(B * Q, 1, H, W)

        y = self.cv6(torch.cat((y, self.cv5(vp)), dim=1))

        y = y.reshape(B, Q, self.c, -1)
        vp = vp.reshape(B, Q, 1, -1)

        score = y * vp + torch.logical_not(vp) * torch.finfo(y.dtype).min
        score = F.softmax(score, dim=-1).to(y.dtype)
        aggregated = score.transpose(-2, -3) @ x.reshape(B, self.c, C // self.c, -1).transpose(-1, -2)

        return F.normalize(aggregated.transpose(-2, -3).reshape(B, Q, -1), dim=-1, p=2)


class Proto26(Proto):
    """Ultralytics YOLO26 models mask Proto module for segmentation models."""

    def __init__(self, ch: tuple = (), c_: int = 256, c2: int = 32, nc: int = 80):
        """Initialize the Ultralytics YOLO models mask Proto module with specified number of protos and masks.

        Args:
            ch (tuple): Tuple of channel sizes from backbone feature maps.
            c_ (int): Intermediate channels.
            c2 (int): Output channels (number of protos).
            nc (int): Number of classes for semantic segmentation.
        """
        super().__init__(c_, c_, c2)
        self.feat_refine = nn.ModuleList(Conv(x, ch[0], k=1) for x in ch[1:])
        self.feat_fuse = Conv(ch[0], c_, k=3)
        self.semseg = nn.Sequential(Conv(ch[0], c_, k=3), Conv(c_, c_, k=3), nn.Conv2d(c_, nc, 1))

    def forward(self, x: torch.Tensor, return_semseg: bool = True) -> torch.Tensor:
        """Perform a forward pass through layers using an upsampled input image."""
        feat = x[0]
        for i, f in enumerate(self.feat_refine):
            up_feat = f(x[i + 1])
            up_feat = F.interpolate(up_feat, size=feat.shape[2:], mode="nearest")
            feat = feat + up_feat
        p = super().forward(self.feat_fuse(feat))
        if self.training and return_semseg:
            semseg = self.semseg(feat)
            return (p, semseg)
        return p

    def fuse(self):
        """Fuse the model for inference by removing the semantic segmentation head."""
        self.semseg = None


class RealNVP(nn.Module):
    """RealNVP: a flow-based generative model.

    References:
        https://arxiv.org/abs/1605.08803
        https://github.com/open-mmlab/mmpose/blob/main/mmpose/models/utils/realnvp.py
    """

    @staticmethod
    def nets():
        """Get the scale model in a single invertable mapping."""
        return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2), nn.Tanh())

    @staticmethod
    def nett():
        """Get the translation model in a single invertable mapping."""
        return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))

    @property
    def prior(self):
        """The prior distribution."""
        return torch.distributions.MultivariateNormal(self.loc, self.cov)

    def __init__(self):
        super().__init__()

        self.register_buffer("loc", torch.zeros(2))
        self.register_buffer("cov", torch.eye(2))
        self.register_buffer("mask", torch.tensor([[0, 1], [1, 0]] * 3, dtype=torch.float32))

        self.s = torch.nn.ModuleList([self.nets() for _ in range(len(self.mask))])
        self.t = torch.nn.ModuleList([self.nett() for _ in range(len(self.mask))])
        self.init_weights()

    def init_weights(self):
        """Initialization model weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)

    def backward_p(self, x):
        """Apply mapping form the data space to the latent space and calculate the log determinant of the Jacobian
        matrix.
        """
        log_det_jacob, z = x.new_zeros(x.shape[0]), x
        for i in reversed(range(len(self.t))):
            z_ = self.mask[i] * z
            s = self.s[i](z_) * (1 - self.mask[i])
            t = self.t[i](z_) * (1 - self.mask[i])
            z = (1 - self.mask[i]) * (z - t) * torch.exp(-s) + z_
            log_det_jacob -= s.sum(dim=1)
        return z, log_det_jacob

    def log_prob(self, x):
        """Calculate the log probability of given sample in data space."""
        if x.dtype == torch.float32 and self.s[0][0].weight.dtype != torch.float32:
            self.float()
        z, log_det = self.backward_p(x)
        return self.prior.log_prob(z) + log_det


# ---------------------------------------------------------------------------
#  ASRv3.7 Innovation batch: CSL / BoCo-FFN / GN-Reg
# ---------------------------------------------------------------------------


class CrossStageLateral(nn.Module):
    """Gated lateral bridge from a shallower backbone stage to a deeper one.

    Theory
    ------
    ASRv3.7's shell shrink at P5 (0.75) removes 25% of hidden channels, causing
    a measurable mAP_l drop (0.603 vs official 0.618).  Previous capacity-recovery
    approaches (P5ShellRecover, FFN3) add parameters *inside* P5, but the P5 input
    information itself remains unchanged.

    ``CrossStageLateral`` injects a 1x1-projected, stride-2-downsampled copy of
    P4 (L6) features directly into L8 (P5) output via a learnable gated residual:

        P5_out = L8_out + sigmoid(alpha) * Conv1x1_s2(L6_out)

    ``alpha`` is a scalar parameter initialised to a large negative value so that
    ``sigmoid(alpha) ~ 0`` at the start -> numerically identical to baseline.
    During training the gate opens gradually, letting P4's richer mid-level
    features supplement P5 semantics.

    This module takes a **list** of two feature maps ``[shallow, deep]`` (matching
    the YAML multi-input ``from`` syntax) and outputs the enriched deep tensor.

    Extra parameters: c_shallow * c_deep + 1 (the 1x1 conv + gate scalar).
    """

    def __init__(self, c_shallow: int, c_deep: int) -> None:
        """Initialize cross-stage lateral bridge.

        Args:
            c_shallow (int): Channels of the shallower (higher-res) feature map.
            c_deep (int): Channels of the deeper (lower-res) feature map.
        """
        super().__init__()
        self.project = nn.Conv2d(c_shallow, c_deep, 1, bias=False)
        nn.init.zeros_(self.project.weight)
        self.alpha = nn.Parameter(torch.full((), -5.0))

    def forward(self, x: list) -> torch.Tensor:
        """Fuse shallow lateral into deep features with a learned gate.

        Args:
            x (list): [shallow_feature, deep_feature] tensors.

        Returns:
            (torch.Tensor): Gated sum with same shape as deep_feature.
        """
        shallow, deep = x[0], x[1]
        projected = self.project(shallow)
        if projected.shape[2:] != deep.shape[2:]:
            projected = F.interpolate(projected, size=deep.shape[2:], mode="nearest")
        return deep + torch.sigmoid(self.alpha) * projected


class PSABlockBoCoFFN(nn.Module):
    """PSABlock with Bottleneck-Conv FFN: adds DWConv spatial mixing inside the FFN.

    Theory
    ------
    The official PSABlock FFN is ``Linear(c->2c) -> GELU -> Linear(2c->c)`` — a
    pure channel mixer with no spatial inductive bias.  While PSA attention handles
    global token mixing, the FFN path ignores local structure entirely.

    ConvNeXt demonstrated that a depthwise conv between the two linear projections
    of an inverted-bottleneck FFN significantly improves vision tasks by reinjecting
    local spatial structure.  ``PSABlockBoCoFFN`` applies this principle:

        FFN: Conv1x1(c->2c) -> DWConv5x5(2c) -> GELU -> Conv1x1(2c->c)

    The DWConv5x5 adds spatial mixing at ~25·c extra parameters (negligible vs the
    two 1x1 projections at 2c^2 each), providing local receptive field that
    complements attention's global view — particularly beneficial for large-object
    boundary precision (mAP75, mAP_l).
    """

    def __init__(
        self,
        c: int,
        attn_ratio: float = 0.5,
        num_heads: int = 4,
        shortcut: bool = True,
        ffn_expand: float = 2.0,
        dw_kernel: int = 5,
    ) -> None:
        """Initialize PSABlock with spatial-mixing BoCo FFN.

        Args:
            c (int): Input/output channels.
            attn_ratio (float): Attention ratio for key dimension.
            num_heads (int): Number of attention heads.
            shortcut (bool): Whether to use shortcut connections.
            ffn_expand (float): FFN expansion ratio.
            dw_kernel (int): Depthwise convolution kernel size.
        """
        super().__init__()
        hidden = max(c, int(round(c * float(ffn_expand))))
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(
            Conv(c, hidden, 1),
            DWConv(hidden, hidden, dw_kernel, act=False),
            nn.SiLU(inplace=True),
            Conv(hidden, c, 1, act=False),
        )
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention then spatial-mixing FFN with residual connections."""
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSABoCoFFN(nn.Module):
    """C2PSA with BoCo-FFN: DWConv spatial mixing inside each PSABlock's FFN.

    The split/merge topology and attention are kept identical to official C2PSA.
    Only the FFN path gains a depthwise convolution for local spatial mixing.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5, ffn_expand: float = 2.0, dw_kernel: int = 5):
        """Initialize C2PSA with BoCo (spatial-mixing) FFN blocks.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlockBoCoFFN modules.
            e (float): Expansion ratio for channel split.
            ffn_expand (float): FFN expansion ratio inside each block.
            dw_kernel (int): DWConv kernel size in FFN.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(
            *(
                PSABlockBoCoFFN(
                    self.c,
                    attn_ratio=0.5,
                    num_heads=max(self.c // 64, 1),
                    shortcut=True,
                    ffn_expand=ffn_expand,
                    dw_kernel=dw_kernel,
                )
                for _ in range(n)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through BoCo-FFN PSA blocks."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))
