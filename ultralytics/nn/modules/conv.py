# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Convolution modules."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = (
    "CBAM",
    "ChannelAttention",
    "Concat",
    "Conv",
    "Conv2",
    "ConvTranspose",
    "AAConvDown",
    "P3PhasePreserveDown",
    "P5SemanticPreserveDown",
    "DistributionAlignedTopDownConcat",
    "ASRGuardedTopDownConcat",
    "DCNv2Conv",
    "DWConv",
    "DWConvTranspose2d",
    "Focus",
    "GhostConv",
    "Index",
    "LightConv",
    "RepConv",
    "SpatialAttention",
    "TopDownDynamicWeightedConcat",
    "WeightedConcat",
)


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution module with batch normalization and activation.

    Attributes:
        conv (nn.Conv2d): Convolutional layer.
        bn (nn.BatchNorm2d): Batch normalization layer.
        act (nn.Module): Activation function layer.
        default_act (nn.Module): Default activation function (SiLU).
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Apply convolution and activation without batch normalization.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv(x))


class Conv2(Conv):
    """Simplified RepConv module with Conv fusing.

    Attributes:
        conv (nn.Conv2d): Main 3x3 convolutional layer.
        cv2 (nn.Conv2d): Additional 1x1 convolutional layer.
        bn (nn.BatchNorm2d): Batch normalization layer.
        act (nn.Module): Activation function layer.
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv2 layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__(c1, c2, k, s, p, g=g, d=d, act=act)
        self.cv2 = nn.Conv2d(c1, c2, 1, s, autopad(1, p, d), groups=g, dilation=d, bias=False)  # add 1x1 conv

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv(x) + self.cv2(x)))

    def forward_fuse(self, x):
        """Apply fused convolution, batch normalization and activation to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv(x)))

    def fuse_convs(self):
        """Fuse parallel convolutions."""
        w = torch.zeros_like(self.conv.weight.data)
        i = [x // 2 for x in w.shape[2:]]
        w[:, :, i[0] : i[0] + 1, i[1] : i[1] + 1] = self.cv2.weight.data.clone()
        self.conv.weight.data += w
        self.__delattr__("cv2")
        self.forward = self.forward_fuse


class BlurPool(nn.Module):
    """Fixed low-pass filtering before spatial downsampling."""

    def __init__(self, c: int, k: int = 3, s: int = 2):
        """Initialize a depthwise binomial blur filter."""
        super().__init__()
        if k == 3:
            filt = torch.tensor([1.0, 2.0, 1.0])
        elif k == 5:
            filt = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
        else:
            raise ValueError(f"BlurPool supports k=3 or k=5, got k={k}.")
        filt = filt[:, None] * filt[None, :]
        filt = filt / filt.sum()
        self.channels = int(c)
        self.stride = int(s)
        self.padding = k // 2
        self.register_buffer("kernel", filt.view(1, 1, k, k).repeat(self.channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply fixed depthwise blur and downsample."""
        return F.conv2d(x, self.kernel, stride=self.stride, padding=self.padding, groups=self.channels)


class AAConvDown(nn.Module):
    """Anti-aliased stride-2 downsampling followed by a standard Conv block.

    The trainable Conv uses stride 1 on the already downsampled feature map, so
    trainable parameters match the original stride-2 Conv. The fixed blur keeps
    more low-frequency object evidence when moving from P4 to P5.
    """

    def __init__(self, c1: int, c2: int, k: int = 3, blur_k: int = 3, act=True):
        """Initialize anti-aliased downsampling convolution."""
        super().__init__()
        self.blur = BlurPool(c1, k=blur_k, s=2)
        self.conv = Conv(c1, c2, k, 1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply blur-pool downsampling, then stride-1 convolution."""
        return self.conv(self.blur(x))


class P3PhasePreserveDown(nn.Module):
    """P2-to-P3 downsampling with a phase-preserving branch that fuses exactly for deployment."""

    default_act = nn.SiLU()

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 2, gate_init: float = 1e-2, act=True):
        """Initialize the baseline stride-2 path and gated four-phase residual path."""
        super().__init__()
        if int(k) != 3 or int(s) != 2:
            raise ValueError(f"P3PhasePreserveDown requires k=3 and s=2, got k={k}, s={s}.")
        if int(c1) != int(c2):
            raise ValueError(
                f"P3PhasePreserveDown requires equal input and output channels, got c1={c1}, c2={c2}."
            )
        self.c1 = self.c2 = int(c1)
        self.main = Conv(self.c1, self.c2, 3, 2, act=False)
        self.phase_shuffle = nn.PixelUnshuffle(2)
        self.phase = Conv(4 * self.c1, self.c2, 1, 1, g=self.c1, act=False)
        self.phase_scale = nn.Parameter(torch.full((self.c2,), float(gate_init)))
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add softly gated phase-preserving evidence to the standard downsampling response."""
        phase = self.phase(self.phase_shuffle(x)) * self.phase_scale.reshape(1, -1, 1, 1)
        return self.act(self.main(x) + phase)

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the equivalent single convolution after deployment fusion."""
        return self.act(self.reparam(x))

    @staticmethod
    def _fuse_conv_bn(branch: Conv) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the equivalent kernel and bias of one Conv-BN branch."""
        kernel = branch.conv.weight
        scale = branch.bn.weight / torch.sqrt(branch.bn.running_var + branch.bn.eps)
        return kernel * scale.reshape(-1, 1, 1, 1), branch.bn.bias - branch.bn.running_mean * scale

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed each 2x2 phase projection in the matching support of the main 3x3 kernel."""
        main_kernel, main_bias = self._fuse_conv_bn(self.main)
        phase_pointwise, phase_bias = self._fuse_conv_bn(self.phase)
        phase_kernel = torch.zeros_like(main_kernel)
        channel = torch.arange(self.c1, device=main_kernel.device)
        phase_kernel[channel, channel, 1:3, 1:3] = phase_pointwise[:, :, 0, 0].reshape(self.c1, 2, 2)

        scale = self.phase_scale.reshape(-1, 1, 1, 1)
        return main_kernel + scale * phase_kernel, main_bias + self.phase_scale * phase_bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Replace both training branches with one equivalent 3x3 stride-2 convolution."""
        if hasattr(self, "reparam"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam = nn.Conv2d(self.c1, self.c2, 3, 2, 1, bias=True).to(kernel.device, kernel.dtype)
        self.reparam.weight.data.copy_(kernel)
        self.reparam.bias.data.copy_(bias)
        self.reparam.requires_grad_(False)
        del self.main
        del self.phase_shuffle
        del self.phase
        del self.phase_scale
        self.forward = self.forward_fuse

    fuse = switch_to_deploy


class P5SemanticPreserveDown(nn.Module):
    """P5-only semantic-preserving downsampling with exact deploy-time fusion.

    The standard learned stride-2 convolution remains the main path. A gated binomial low-pass path supplements
    semantic evidence during training, then both paths fuse into one 3x3 stride-2 convolution for deployment.
    """

    default_act = nn.SiLU()

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 2, gate_init: float = 1e-2, act=True):
        """Initialize the learned main path and fusable low-pass residual path."""
        super().__init__()
        if int(k) != 3 or int(s) != 2:
            raise ValueError(f"P5SemanticPreserveDown requires k=3 and s=2, got k={k}, s={s}.")
        self.c1, self.c2 = int(c1), int(c2)
        self.main = Conv(self.c1, self.c2, 3, 2, act=False)
        self.blur = BlurPool(self.c1, k=3, s=2)
        self.low = Conv(self.c1, self.c2, 1, 1, g=math.gcd(self.c1, self.c2), act=False)
        self.low_scale = nn.Parameter(torch.full((self.c2,), float(gate_init)))
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse main and softly gated low-pass responses during training."""
        low = self.low(self.blur(x)) * self.low_scale.reshape(1, -1, 1, 1)
        return self.act(self.main(x) + low)

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the equivalent single convolution after deployment fusion."""
        return self.act(self.reparam(x))

    @staticmethod
    def _fuse_conv_bn(branch: Conv) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the equivalent kernel and bias of one Conv-BN branch."""
        kernel = branch.conv.weight
        scale = branch.bn.weight / torch.sqrt(branch.bn.running_var + branch.bn.eps)
        return kernel * scale.reshape(-1, 1, 1, 1), branch.bn.bias - branch.bn.running_mean * scale

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compose the low-pass projection and add it to the standard 3x3 kernel."""
        main_kernel, main_bias = self._fuse_conv_bn(self.main)
        low_pointwise, low_bias = self._fuse_conv_bn(self.low)
        low_kernel = torch.zeros_like(main_kernel)

        groups = self.low.conv.groups
        inputs_per_group = self.c1 // groups
        outputs_per_group = self.c2 // groups
        blur_kernel = self.blur.kernel[:, 0]
        for group in range(groups):
            in_slice = slice(group * inputs_per_group, (group + 1) * inputs_per_group)
            out_slice = slice(group * outputs_per_group, (group + 1) * outputs_per_group)
            projection = low_pointwise[out_slice, :, 0, 0].unsqueeze(-1).unsqueeze(-1)
            low_kernel[out_slice, in_slice] = projection * blur_kernel[in_slice].unsqueeze(0)

        scale = self.low_scale.reshape(-1, 1, 1, 1)
        return main_kernel + scale * low_kernel, main_bias + self.low_scale * low_bias

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Replace the training branches with one equivalent 3x3 stride-2 convolution."""
        if hasattr(self, "reparam"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam = nn.Conv2d(self.c1, self.c2, 3, 2, 1, bias=True).to(kernel.device, kernel.dtype)
        self.reparam.weight.data.copy_(kernel)
        self.reparam.bias.data.copy_(bias)
        self.reparam.requires_grad_(False)
        del self.main
        del self.blur
        del self.low
        del self.low_scale
        self.forward = self.forward_fuse

    fuse = switch_to_deploy


class DCNv2Conv(nn.Module):
    """Modulated deformable convolution with BN and activation.

    The offset/mask branch is zero-initialized, so the initial offsets are zero and the modulation mask is one
    (`2 * sigmoid(0)`). This makes the module start as a geometry-adaptive version of a standard convolution while
    preserving stable early optimization.
    """

    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True, deform_groups=1):
        """Initialize a DCNv2 convolution layer."""
        super().__init__()
        if isinstance(k, tuple):
            if len(k) != 2 or k[0] != k[1]:
                raise ValueError(f"DCNv2Conv only supports square kernels, got {k}.")
            k = k[0]
        p = autopad(k, p, d)
        if int(deform_groups) != 1:
            raise ValueError("DCNv2Conv currently supports deform_groups=1 only.")
        self.k = int(k)
        self.s = int(s)
        self.p = int(p)
        self.d = int(d)
        self.g = int(g)
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.deform_groups = int(deform_groups)
        if self.c1 % self.g != 0 or self.c2 % self.g != 0:
            raise ValueError(f"Invalid groups={g} for channels c1={c1}, c2={c2}.")
        self.offset_mask = nn.Conv2d(c1, self.deform_groups * 3 * self.k * self.k, self.k, s, p, dilation=d)
        self.weight = nn.Parameter(torch.empty(c2, c1 // self.g, self.k, self.k))
        self.bias = None
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.constant_(self.offset_mask.weight, 0.0)
        nn.init.constant_(self.offset_mask.bias, 0.0)

    def forward(self, x):
        """Apply modulated deformable convolution."""
        om = self.offset_mask(x)
        offset_channels = 2 * self.k * self.k * self.deform_groups
        offset = om[:, :offset_channels]
        mask = 2.0 * torch.sigmoid(om[:, offset_channels:])
        return self.act(self.bn(self._deform_conv2d_pytorch(x, offset, mask)))

    def forward_fuse(self, x):
        """Apply deformable convolution with fused BN parameters."""
        om = self.offset_mask(x)
        offset_channels = 2 * self.k * self.k * self.deform_groups
        offset = om[:, :offset_channels]
        mask = 2.0 * torch.sigmoid(om[:, offset_channels:])
        return self.act(self._deform_conv2d_pytorch(x, offset, mask))

    def _deform_conv2d_pytorch(self, x, offset, mask):
        """Pure PyTorch modulated deformable convolution for low-resolution P5 ablations."""
        b, c, h, w = x.shape
        h_out, w_out = offset.shape[-2:]
        k2 = self.k * self.k

        offset = offset.view(b, k2, 2, h_out, w_out)
        mask = mask.view(b, k2, h_out, w_out)

        oy, ox = torch.meshgrid(
            torch.arange(h_out, device=x.device, dtype=x.dtype),
            torch.arange(w_out, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        ky, kx = torch.meshgrid(
            torch.arange(self.k, device=x.device, dtype=x.dtype),
            torch.arange(self.k, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        base_y = oy[None, None] * self.s - self.p + ky.reshape(1, k2, 1, 1) * self.d
        base_x = ox[None, None] * self.s - self.p + kx.reshape(1, k2, 1, 1) * self.d
        sample_y = base_y + offset[:, :, 0]
        sample_x = base_x + offset[:, :, 1]

        norm_y = sample_y * (2.0 / max(h - 1, 1)) - 1.0
        norm_x = sample_x * (2.0 / max(w - 1, 1)) - 1.0
        grid = torch.stack((norm_x, norm_y), dim=-1).reshape(b * k2, h_out, w_out, 2)
        x_rep = x[:, None].expand(b, k2, c, h, w).reshape(b * k2, c, h, w)
        sampled = F.grid_sample(x_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        sampled = sampled.reshape(b, k2, c, h_out, w_out) * mask[:, :, None]
        sampled = sampled.permute(0, 2, 1, 3, 4).reshape(b, c * k2, h_out, w_out)

        weight = self.weight.reshape(self.c2, (self.c1 // self.g) * k2, 1, 1)
        return F.conv2d(sampled, weight, self.bias, groups=self.g)

    @torch.no_grad()
    def switch_to_deploy(self):
        """Fuse BatchNorm parameters into the deformable convolution weights."""
        if not isinstance(self.bn, nn.BatchNorm2d):
            return
        scale = self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)
        self.weight.data.mul_(scale.reshape(-1, 1, 1, 1))
        bias = torch.zeros_like(self.bn.running_mean) if self.bias is None else self.bias.data
        bias = (bias - self.bn.running_mean) * scale + self.bn.bias
        self.bias = nn.Parameter(bias)
        self.bn = nn.Identity()
        self.forward = self.forward_fuse


class LightConv(nn.Module):
    """Light convolution module with 1x1 and depthwise convolutions.

    This implementation is based on the PaddleDetection HGNetV2 backbone.

    Attributes:
        conv1 (Conv): 1x1 convolution layer.
        conv2 (DWConv): Depthwise convolution layer.
    """

    def __init__(self, c1, c2, k=1, act=nn.ReLU()):
        """Initialize LightConv layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size for depthwise convolution.
            act (nn.Module): Activation function.
        """
        super().__init__()
        self.conv1 = Conv(c1, c2, 1, act=False)
        self.conv2 = DWConv(c2, c2, k, act=act)

    def forward(self, x):
        """Apply 2 convolutions to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.conv2(self.conv1(x))


class DWConv(Conv):
    """Depth-wise convolution module."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        """Initialize depth-wise convolution with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DWConvTranspose2d(nn.ConvTranspose2d):
    """Depth-wise transpose convolution module."""

    def __init__(self, c1, c2, k=1, s=1, p1=0, p2=0):
        """Initialize depth-wise transpose convolution with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p1 (int): Padding.
            p2 (int): Output padding.
        """
        super().__init__(c1, c2, k, s, p1, p2, groups=math.gcd(c1, c2))


class ConvTranspose(nn.Module):
    """Convolution transpose module with optional batch normalization and activation.

    Attributes:
        conv_transpose (nn.ConvTranspose2d): Transposed convolution layer.
        bn (nn.BatchNorm2d | nn.Identity): Batch normalization layer.
        act (nn.Module): Activation function layer.
        default_act (nn.Module): Default activation function (SiLU).
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=2, s=2, p=0, bn=True, act=True):
        """Initialize ConvTranspose layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int): Padding.
            bn (bool): Use batch normalization.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(c1, c2, k, s, p, bias=not bn)
        self.bn = nn.BatchNorm2d(c2) if bn else nn.Identity()
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply transposed convolution, batch normalization and activation to input.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv_transpose(x)))

    def forward_fuse(self, x):
        """Apply activation and convolution transpose operation to input.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv_transpose(x))


class Focus(nn.Module):
    """Focus module for concentrating feature information.

    Slices input tensor into 4 parts and concatenates them in the channel dimension.

    Attributes:
        conv (Conv): Convolution layer.
    """

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        """Initialize Focus module with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act=act)
        # self.contract = Contract(gain=2)

    def forward(self, x):
        """Apply Focus operation and convolution to input tensor.

        Input shape is (B, C, W, H) and output shape is (B, 4C, W/2, H/2).

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.conv(torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]), 1))
        # return self.conv(self.contract(x))


class GhostConv(nn.Module):
    """Ghost Convolution module.

    Generates more features with fewer parameters by using cheap operations.

    Attributes:
        cv1 (Conv): Primary convolution.
        cv2 (Conv): Cheap operation convolution.

    References:
        https://github.com/huawei-noah/Efficient-AI-Backbones
    """

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        """Initialize Ghost Convolution module with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            g (int): Groups.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        c_ = c2 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, k, s, None, g, act=act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, act=act)

    def forward(self, x):
        """Apply Ghost Convolution to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor with concatenated features.
        """
        y = self.cv1(x)
        return torch.cat((y, self.cv2(y)), 1)


class RepConv(nn.Module):
    """RepConv module with training and deploy modes.

    This module is used in RT-DETR and can fuse convolutions during inference for efficiency.

    Attributes:
        conv1 (Conv): 3x3 convolution.
        conv2 (Conv): 1x1 convolution.
        bn (nn.BatchNorm2d, optional): Batch normalization for identity branch.
        act (nn.Module): Activation function.
        default_act (nn.Module): Default activation function (SiLU).

    References:
        https://github.com/DingXiaoH/RepVGG/blob/main/repvgg.py
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, d=1, act=True, bn=False, deploy=False):
        """Initialize RepConv module with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
            bn (bool): Use batch normalization for identity branch.
            deploy (bool): Deploy mode for inference.
        """
        super().__init__()
        assert k == 3 and p == 1
        self.g = g
        self.c1 = c1
        self.c2 = c2
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        self.bn = nn.BatchNorm2d(num_features=c1) if bn and c2 == c1 and s == 1 else None
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(c1, c2, 1, s, p=(p - k // 2), g=g, act=False)

    def forward_fuse(self, x):
        """Forward pass for deploy mode.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv(x))

    def forward(self, x):
        """Forward pass for training mode.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        id_out = 0 if self.bn is None else self.bn(x)
        return self.act(self.conv1(x) + self.conv2(x) + id_out)

    def get_equivalent_kernel_bias(self):
        """Calculate equivalent kernel and bias by fusing convolutions.

        Returns:
            (torch.Tensor): Equivalent kernel
            (torch.Tensor): Equivalent bias
        """
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        kernelid, biasid = self._fuse_bn_tensor(self.bn)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1):
        """Pad a 1x1 kernel to 3x3 size.

        Args:
            kernel1x1 (torch.Tensor): 1x1 convolution kernel.

        Returns:
            (torch.Tensor): Padded 3x3 kernel.
        """
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch):
        """Fuse batch normalization with convolution weights.

        Args:
            branch (Conv | nn.BatchNorm2d | None): Branch to fuse.

        Returns:
            kernel (torch.Tensor): Fused kernel.
            bias (torch.Tensor): Fused bias.
        """
        if branch is None:
            return 0, 0
        if isinstance(branch, Conv):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        elif isinstance(branch, nn.BatchNorm2d):
            if not hasattr(self, "id_tensor"):
                input_dim = self.c1 // self.g
                kernel_value = np.zeros((self.c1, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.c1):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def fuse_convs(self):
        """Fuse convolutions for inference by creating a single equivalent convolution."""
        if hasattr(self, "conv"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(
            in_channels=self.conv1.conv.in_channels,
            out_channels=self.conv1.conv.out_channels,
            kernel_size=self.conv1.conv.kernel_size,
            stride=self.conv1.conv.stride,
            padding=self.conv1.conv.padding,
            dilation=self.conv1.conv.dilation,
            groups=self.conv1.conv.groups,
            bias=True,
        ).requires_grad_(False)
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__("conv1")
        self.__delattr__("conv2")
        if hasattr(self, "nm"):
            self.__delattr__("nm")
        if hasattr(self, "bn"):
            self.__delattr__("bn")
        if hasattr(self, "id_tensor"):
            self.__delattr__("id_tensor")


class ChannelAttention(nn.Module):
    """Channel-attention module for feature recalibration.

    Applies attention weights to channels based on global average pooling.

    Attributes:
        pool (nn.AdaptiveAvgPool2d): Global average pooling.
        fc (nn.Conv2d): Fully connected layer implemented as 1x1 convolution.
        act (nn.Sigmoid): Sigmoid activation for attention weights.

    References:
        https://github.com/open-mmlab/mmdetection/tree/v3.0.0rc1/configs/rtmdet
    """

    def __init__(self, channels: int) -> None:
        """Initialize Channel-attention module.

        Args:
            channels (int): Number of input channels.
        """
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply channel attention to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Channel-attended output tensor.
        """
        return x * self.act(self.fc(self.pool(x)))


class SpatialAttention(nn.Module):
    """Spatial-attention module for feature recalibration.

    Applies attention weights to spatial dimensions based on channel statistics.

    Attributes:
        cv1 (nn.Conv2d): Convolution layer for spatial attention.
        act (nn.Sigmoid): Sigmoid activation for attention weights.
    """

    def __init__(self, kernel_size=7):
        """Initialize Spatial-attention module.

        Args:
            kernel_size (int): Size of the convolutional kernel (3 or 7).
        """
        super().__init__()
        assert kernel_size in {3, 7}, "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        """Apply spatial attention to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Spatial-attended output tensor.
        """
        return x * self.act(self.cv1(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module.

    Combines channel and spatial attention mechanisms for comprehensive feature refinement.

    Attributes:
        channel_attention (ChannelAttention): Channel attention module.
        spatial_attention (SpatialAttention): Spatial attention module.
    """

    def __init__(self, c1, kernel_size=7):
        """Initialize CBAM with given parameters.

        Args:
            c1 (int): Number of input channels.
            kernel_size (int): Size of the convolutional kernel for spatial attention.
        """
        super().__init__()
        self.channel_attention = ChannelAttention(c1)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        """Apply channel and spatial attention sequentially to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Attended output tensor.
        """
        return self.spatial_attention(self.channel_attention(x))


class Concat(nn.Module):
    """Concatenate a list of tensors along specified dimension.

    Attributes:
        d (int): Dimension along which to concatenate tensors.
    """

    def __init__(self, dimension=1):
        """Initialize Concat module.

        Args:
            dimension (int): Dimension along which to concatenate tensors.
        """
        super().__init__()
        self.d = dimension

    def forward(self, x: list[torch.Tensor]):
        """Concatenate input tensors along specified dimension.

        Args:
            x (list[torch.Tensor]): List of input tensors.

        Returns:
            (torch.Tensor): Concatenated tensor.
        """
        return torch.cat(x, self.d)


class WeightedConcat(nn.Module):
    """Scale each input branch with learnable normalized weights before concatenation."""

    def __init__(self, dimension=1, num_inputs=2, eps=1e-4, preserve_scale=True):
        """Initialize WeightedConcat.

        Args:
            dimension (int): Dimension along which to concatenate tensors.
            num_inputs (int): Number of input feature branches.
            eps (float): Numerical stability term for normalized branch weights.
            preserve_scale (bool): Preserve plain Concat magnitude at initialization.
        """
        super().__init__()
        self.d = dimension
        self.num_inputs = int(num_inputs)
        self.eps = float(eps)
        self.preserve_scale = bool(preserve_scale)
        self.w = nn.Parameter(torch.ones(self.num_inputs))

    def forward(self, x: list[torch.Tensor]):
        """Apply learnable branch scaling and concatenate tensors."""
        if len(x) != self.num_inputs:
            raise ValueError(f"WeightedConcat expected {self.num_inputs} inputs, got {len(x)}")
        weight = torch.relu(self.w)
        weight = weight / (weight.sum() + self.eps)
        if self.preserve_scale:
            weight = weight * self.num_inputs
        return torch.cat([xi * weight[i].to(dtype=xi.dtype, device=xi.device) for i, xi in enumerate(x)], self.d)


class TopDownDynamicWeightedConcat(nn.Module):
    """Dynamic preserve-scale weighted concat for top-down semantic/lateral fusion."""

    def __init__(
        self,
        dimension=1,
        channels: list[int] | tuple[int, ...] | None = None,
        reduction=16,
        min_hidden=8,
        eps=1e-4,
        preserve_scale=True,
    ):
        """Initialize dynamic weighted concat.

        Args:
            dimension (int): Dimension along which to concatenate tensors.
            channels (list[int] | tuple[int, ...] | None): Input channels for each branch.
            reduction (int): Reduction ratio for each branch scorer.
            min_hidden (int): Minimum hidden width for branch scorers.
            eps (float): Numerical stability term for normalized branch weights.
            preserve_scale (bool): Preserve plain Concat magnitude at initialization.
        """
        super().__init__()
        self.d = dimension
        self.channels = [int(c) for c in (channels or [1, 1])]
        self.num_inputs = len(self.channels)
        self.eps = float(eps)
        self.preserve_scale = bool(preserve_scale)
        self.base_logits = nn.Parameter(torch.ones(self.num_inputs))
        self.scorers = nn.ModuleList()
        for c in self.channels:
            hidden = max(int(min_hidden), max(1, c // int(reduction)))
            scorer = nn.Sequential(nn.Linear(c, hidden), nn.SiLU(inplace=True), nn.Linear(hidden, 1))
            nn.init.zeros_(scorer[-1].weight)
            nn.init.zeros_(scorer[-1].bias)
            self.scorers.append(scorer)

    def forward(self, x: list[torch.Tensor]):
        """Apply sample-adaptive branch scaling and concatenate tensors."""
        if len(x) != self.num_inputs:
            raise ValueError(f"TopDownDynamicWeightedConcat expected {self.num_inputs} inputs, got {len(x)}")
        logits = []
        for xi, scorer in zip(x, self.scorers):
            pooled = torch.nn.functional.adaptive_avg_pool2d(xi, 1).flatten(1)
            logits.append(scorer(pooled).squeeze(1))
        logits = torch.stack(logits, dim=1) + self.base_logits.view(1, -1)
        weight = torch.nn.functional.softplus(logits)
        weight = weight / (weight.sum(dim=1, keepdim=True) + self.eps)
        if self.preserve_scale:
            weight = weight * self.num_inputs
        return torch.cat([xi * weight[:, i].view(-1, 1, 1, 1).to(dtype=xi.dtype, device=xi.device) for i, xi in enumerate(x)], self.d)


class ASRGuardedTopDownConcat(nn.Module):
    """Lateral-conditioned gate for ASR top-down feature fusion."""

    def __init__(self, dimension=1, channels: list[int] | tuple[int, ...] | None = None, reduction=32, min_hidden=8):
        """Initialize guarded top-down concat.

        Args:
            dimension (int): Dimension along which to concatenate tensors.
            channels (list[int] | tuple[int, ...] | None): Input channels as [top_down, lateral].
            reduction (int): Reduction ratio for the lateral gate bottleneck.
            min_hidden (int): Minimum hidden width for the lateral gate.
        """
        super().__init__()
        self.d = dimension
        self.channels = [int(c) for c in (channels or [1, 1])]
        if len(self.channels) != 2:
            raise ValueError(f"ASRGuardedTopDownConcat expects 2 input channel entries, got {len(self.channels)}")
        c_top, c_lateral = self.channels
        hidden = max(int(min_hidden), max(1, c_lateral // int(reduction)))
        self.log_gain = nn.Parameter(torch.zeros(1))
        self.gate = nn.Sequential(
            nn.Conv2d(c_lateral, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_top, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x: list[torch.Tensor]):
        """Gate only the top-down branch using lateral evidence, then concatenate."""
        if len(x) != 2:
            raise ValueError(f"ASRGuardedTopDownConcat expected 2 inputs, got {len(x)}")
        top_down, lateral = x
        pooled = F.adaptive_avg_pool2d(lateral, 1)
        gate = torch.sigmoid(self.gate(pooled))
        gain = torch.exp(self.log_gain.to(dtype=top_down.dtype, device=top_down.device) * gate)
        return torch.cat((top_down * gain, lateral), self.d)


class DistributionAlignedTopDownConcat(nn.Module):
    """Concat with learnable top-down distribution alignment.

    This starts as a near-plain ``Concat`` and can gradually normalize the
    top-down semantic branch to the lateral branch's per-sample mean/std.  The
    goal is to reduce P3/P4 distribution drift while keeping the downstream C3k2
    block unchanged.
    """

    def __init__(self, dimension=1, eps=1e-5, align_init=-8.0):
        super().__init__()
        self.d = dimension
        self.eps = float(eps)
        self.align_logit = nn.Parameter(torch.tensor(float(align_init)))

    def forward(self, x: list[torch.Tensor]):
        """Align the top-down branch statistics toward the lateral branch, then concatenate."""
        if len(x) != 2:
            raise ValueError(f"DistributionAlignedTopDownConcat expected 2 inputs, got {len(x)}")
        top_down, lateral = x
        reduce_dims = (1, 2, 3)
        td_mean = top_down.mean(dim=reduce_dims, keepdim=True)
        td_std = top_down.var(dim=reduce_dims, keepdim=True, unbiased=False).add(self.eps).sqrt()
        lat_mean = lateral.mean(dim=reduce_dims, keepdim=True)
        lat_std = lateral.var(dim=reduce_dims, keepdim=True, unbiased=False).add(self.eps).sqrt()
        aligned = (top_down - td_mean) / td_std * lat_std + lat_mean
        strength = torch.sigmoid(self.align_logit).to(dtype=top_down.dtype, device=top_down.device)
        top_down = top_down + strength * (aligned - top_down)
        return torch.cat((top_down, lateral), self.d)


class Index(nn.Module):
    """Returns a particular index of the input.

    Attributes:
        index (int): Index to select from input.
    """

    def __init__(self, index=0):
        """Initialize Index module.

        Args:
            index (int): Index to select from input.
        """
        super().__init__()
        self.index = index

    def forward(self, x: list[torch.Tensor]):
        """Select and return a particular index from input.

        Args:
            x (list[torch.Tensor]): List of input tensors.

        Returns:
            (torch.Tensor): Selected tensor.
        """
        return x[self.index]
