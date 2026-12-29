import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P

import math


__all__ = [
    "Conv2d",
    "ConvScale2d",
    "ConvScaleTranspose2d",
    "Conv3d",
    "ConvScale3d",
    "ConvScaleTranspose3d",
    "joint_gain",
]


def joint_gain(weight, n=None):
    """
    Largest singular value, over all frequencies, of the out x in matrix K_hat(omega) given by the
    FFT of the kernel zero-padded to n^d (for in_channels == 1: sqrt(sum_j |K_hat_j|^2)).
    d = weight.ndim - 2 (2D or 3D kernels); n defaults to 64 (2D) / 32 (3D).
    """
    d = weight.ndim - 2
    n = n or (64 if d == 2 else 32)
    k_hat = torch.fft.rfftn(weight, s=(n,) * d, dim=tuple(range(-d, 0)))  # out x in x n.. x (n//2+1)
    if weight.shape[1] == 1:
        return (k_hat.abs() ** 2).sum(dim=0)[0].max().sqrt()
    k_hat = k_hat.permute(*range(2, 2 + d), 0, 1)  # freqs x out x in
    return torch.linalg.svdvals(k_hat).max()


class Conv2d(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        invariant=False,
        stride=1,
        dilation=1,
        groups=1,
        bias=False,
        zero_mean=False,
        bound_norm=False,
        pad=True,
        pad_mode="zeros",
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.invariant = invariant
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.zero_mean = zero_mean
        self.bound_norm = bound_norm
        self.reduction_dim = (1, 2, 3)
        self.pad = pad

        p = kernel_size // 2
        self.pad_op = Pad(pad=p, mode=pad_mode)

        # add the parameter
        if self.invariant:
            assert self.kernel_size == 3
            weight = torch.empty(out_channels, in_channels, 1, 3)
        else:
            weight = torch.empty(
                out_channels, in_channels, self.kernel_size, self.kernel_size
            )
        self.weight = nn.Parameter(weight)
        # insert them using a normal distribution
        nn.init.normal_(
            self.weight.data, 0.0, math.sqrt(1 / (in_channels * kernel_size**2))
        )

    def get_weight(self):
        if self.invariant:
            weight = torch.empty(
                self.out_channels,
                self.in_channels,
                self.kernel_size,
                self.kernel_size,
                device=self.weight.device,
            )
            weight[:, :, 1, 1] = self.weight[:, :, 0, 0]
            weight[:, :, ::2, ::2] = self.weight[:, :, 0, 2].view(
                self.out_channels, self.in_channels, 1, 1
            )
            weight[:, :, 1::2, ::2] = self.weight[:, :, 0, 1].view(
                self.out_channels, self.in_channels, 1, 1
            )
            weight[:, :, ::2, 1::2] = self.weight[:, :, 0, 1].view(
                self.out_channels, self.in_channels, 1, 1
            )
        else:
            weight = self.weight

        if self.zero_mean:
            weight = weight - torch.mean(weight, dim=self.reduction_dim, keepdim=True)
        if self.bound_norm == "spectral_joint":
            # joint (all filters together) spectral norm bound, as in WCRR
            return weight / joint_gain(weight).clip(min=1)
        if self.bound_norm:
            norm = torch.sum(weight**2, dim=self.reduction_dim, keepdim=True).sqrt()
            weight = weight / norm.clip(min=1)

        return weight

    def forward(self, x):
        # construct the kernel
        weight = self.get_weight()
        # compute the convolution
        x = self.pad_op(x)
        return F.conv2d(
            x, weight, self.bias, self.stride, 0, self.dilation, self.groups
        )

    def backward(self, x, output_shape=None):
        # construct the kernel
        weight = self.get_weight()

        # determine the output padding
        if not output_shape is None:
            output_padding = (
                output_shape[2] - ((x.shape[2] - 1) * self.stride + 1),
                output_shape[3] - ((x.shape[3] - 1) * self.stride + 1),
            )
        else:
            output_padding = 0

        # compute the convolution
        x = F.conv_transpose2d(
            x,
            weight,
            self.bias,
            self.stride,
            0,
            output_padding,
            self.groups,
            self.dilation,
        )
        x = self.pad_op.backward(x)
        return x

    def extra_repr(self):
        s = "({out_channels}, {in_channels}, {kernel_size}), invariant={invariant}"
        if self.stride != 1:
            s += ", stride={stride}"
        if self.dilation != 1:
            s += ", dilation={dilation}"
        if self.groups != 1:
            s += ", groups={groups}"
        if not self.bias is None:
            s += ", bias=True"
        if self.zero_mean:
            s += ", zero_mean={zero_mean}"
        if self.bound_norm:
            s += ", bound_norm={bound_norm}"
        return s.format(**self.__dict__)


class ConvScale2d(Conv2d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        invariant=False,
        groups=1,
        stride=2,
        bias=False,
        zero_mean=False,
        bound_norm=False,
        pad_mode="zeros",
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            invariant=invariant,
            stride=stride,
            dilation=1,
            groups=groups,
            bias=bias,
            zero_mean=zero_mean,
            bound_norm=bound_norm,
            pad_mode=pad_mode,
        )

        # create the convolution kernel
        if self.stride > 1:
            k = torch.as_tensor([1, 4, 6, 4, 1], dtype=torch.float32)[:, None]
            k = k @ k.T
            k /= k.sum()
            self.register_buffer("blur", k.reshape(1, 1, 5, 5))

        # overwrite padding op
        p = (kernel_size + 4 * stride // 2) // 2
        self.pad_op = Pad(pad=p, mode=pad_mode)

    def get_weight(self):
        weight = super().get_weight()
        if self.stride > 1:
            weight = weight.reshape(-1, 1, self.kernel_size, self.kernel_size)
            for i in range(self.stride // 2):
                weight = F.conv2d(weight, self.blur, padding=4)
            weight = weight.reshape(
                self.out_channels,
                self.in_channels,
                self.kernel_size + 2 * self.stride,
                self.kernel_size + 2 * self.stride,
            )
        return weight


class ConvScaleTranspose2d(ConvScale2d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        invariant=False,
        groups=1,
        stride=2,
        bias=False,
        zero_mean=False,
        bound_norm=False,
        pad_mode="zeros",
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            invariant=invariant,
            groups=groups,
            stride=stride,
            bias=bias,
            zero_mean=zero_mean,
            bound_norm=bound_norm,
            pad_mode=pad_mode,
        )

    def forward(self, x, output_shape):
        return super().backward(x, output_shape)

    def backward(self, x):
        return super().forward(x)


def symmetric_pad(x, p, ndim):
    """Symmetric padding (edge sample included) of the last `ndim` axes."""
    if p == 1:  # one voxel: the same as replicate, a single native copy instead of one per axis
        return F.pad(x, (1,) * (2 * ndim), mode="replicate")
    for ax in range(-ndim, 0):
        x = torch.cat([x.narrow(ax, 0, p).flip(ax), x, x.narrow(ax, x.shape[ax] - p, p).flip(ax)], dim=ax)
    return x


def symmetric_pad_T(x, p, ndim):
    """Exact adjoint of symmetric_pad: the surplus is accumulated on the mirrored border."""
    if p == 1:
        adjoint = (torch.ops.aten.replication_pad2d_backward if ndim == 2
                   else torch.ops.aten.replication_pad3d_backward)
        inner = x.detach()[(..., *(slice(1, -1),) * ndim)]  # only gives the output shape
        return adjoint(x, inner, (1,) * (2 * ndim))
    for ax in range(-1, -ndim - 1, -1):
        n = x.shape[ax] - 2 * p
        out = x.narrow(ax, p, n).clone()
        out.narrow(ax, 0, p).add_(x.narrow(ax, 0, p).flip(ax))
        out.narrow(ax, n - p, p).add_(x.narrow(ax, x.shape[ax] - p, p).flip(ax))
        x = out
    return x


class Pad(torch.nn.Module):
    def __init__(self, pad, mode="zeros", ndim=2, value=0):
        super().__init__()
        if mode not in ("zeros", "symmetric"):
            raise ValueError(f"pad_mode must be 'zeros' or 'symmetric', got {mode!r}")
        self.pad = pad
        self.mode = mode
        self.ndim = ndim
        if mode == "zeros":
            pad = (pad,) * (2 * ndim)
            self.f = lambda x: torch.nn.functional.pad(
                x, pad=pad, mode="constant", value=value
            )
        else:
            self.f = lambda x: symmetric_pad(x, self.pad, ndim)

    def forward(self, x):
        if self.pad > 0:
            x = self.f(x)
        return x

    def backward(self, x):
        if self.pad > 0:
            if self.mode == "symmetric":
                return symmetric_pad_T(x, self.pad, self.ndim)
            p = self.pad
            return x[(..., *(slice(p, -p),) * self.ndim)]
        else:
            return x


# class Pad(torch.nn.Module):
#     def __init__(self, pad, mode="reflect", value=0):
#         super().__init__()
#         self.pad = pad
#         pad = (pad, pad, pad, pad)
#         self.f = lambda x: torch.nn.functional.pad(
#             x, pad=pad, mode=mode, value=value
#         )

#     def forward(self, x):
#         if self.pad > 0:
#             x = self.f(x)
#         return x

#     def backward(self, x):
#         if self.pad > 0:
#             n, c, h, w = x.shape
#             with torch.enable_grad():
#                 tmp = x.new_ones(n, c, h-2*self.pad, w-2*self.pad).requires_grad_(True)
#                 out = torch.autograd.grad(self.f(tmp), tmp, grad_outputs=x, create_graph=x.requires_grad)[0]
#             if not x.requires_grad:
#                 out = out.detach()
#             return out
#         else:
#             return x


class Conv3d(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        invariant=False,
        stride=1,
        dilation=1,
        groups=1,
        bias=False,
        zero_mean=False,
        bound_norm=False,
        pad=True,
        pad_mode="zeros",
    ):
        super().__init__()
        if invariant:
            raise ValueError("invariant=True is only supported in 2D")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.invariant = invariant
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.zero_mean = zero_mean
        self.bound_norm = bound_norm
        self.reduction_dim = (1, 2, 3, 4)
        self.pad = pad
        self.pad_mode = pad_mode

        p = kernel_size // 2
        self.pad_op = Pad(pad=p, mode=pad_mode, ndim=3)

        # add the parameter
        weight = torch.empty(
            out_channels, in_channels, kernel_size, kernel_size, kernel_size
        )
        self.weight = nn.Parameter(weight)
        # insert them using a normal distribution
        nn.init.normal_(
            self.weight.data, 0.0, math.sqrt(1 / (in_channels * kernel_size**3))
        )

    def get_weight(self):
        weight = self.weight

        if self.zero_mean:
            weight = weight - torch.mean(weight, dim=self.reduction_dim, keepdim=True)
        if self.bound_norm == "spectral_joint":
            return weight / joint_gain(weight).clip(min=1)
        if self.bound_norm:
            norm = torch.sum(weight**2, dim=self.reduction_dim, keepdim=True).sqrt()
            weight = weight / norm.clip(min=1)

        return weight

    def forward(self, x):
        # construct the kernel
        weight = self.get_weight()
        # compute the convolution
        x = self.pad_op(x)
        return F.conv3d(
            x, weight, self.bias, self.stride, 0, self.dilation, self.groups
        )

    def backward(self, x, output_shape=None):
        # construct the kernel
        weight = self.get_weight()

        # determine the output padding
        if not output_shape is None:
            output_padding = (
                output_shape[2] - ((x.shape[2] - 1) * self.stride + 1),
                output_shape[3] - ((x.shape[3] - 1) * self.stride + 1),
                output_shape[4] - ((x.shape[4] - 1) * self.stride + 1),
            )
        else:
            output_padding = 0

        # compute the convolution
        x = F.conv_transpose3d(
            x,
            weight,
            self.bias,
            self.stride,
            0,
            output_padding,
            self.groups,
            self.dilation,
        )
        x = self.pad_op.backward(x)
        return x

    def extra_repr(self):
        s = "({out_channels}, {in_channels}, {kernel_size}), invariant={invariant}"
        if self.stride != 1:
            s += ", stride={stride}"
        if self.dilation != 1:
            s += ", dilation={dilation}"
        if self.groups != 1:
            s += ", groups={groups}"
        if not self.bias is None:
            s += ", bias=True"
        if self.zero_mean:
            s += ", zero_mean={zero_mean}"
        if self.bound_norm:
            s += ", bound_norm={bound_norm}"
        if self.pad_mode != "zeros":
            s += ", pad_mode={pad_mode}"
        return s.format(**self.__dict__)


class ConvScale3d(Conv3d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        invariant=False,
        groups=1,
        stride=2,
        bias=False,
        zero_mean=False,
        bound_norm=False,
        pad_mode="zeros",
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            invariant=invariant,
            stride=stride,
            dilation=1,
            groups=groups,
            bias=bias,
            zero_mean=zero_mean,
            bound_norm=bound_norm,
            pad_mode=pad_mode,
        )

        # create the convolution kernel
        if self.stride > 1:
            k = torch.as_tensor([1, 4, 6, 4, 1], dtype=torch.float32)
            k = torch.einsum("i,j,k->ijk", k, k, k)
            k /= k.sum()
            self.register_buffer("blur", k.reshape(1, 1, 5, 5, 5))

        # overwrite padding op
        p = (kernel_size + 4 * stride // 2) // 2
        self.pad_op = Pad(pad=p, mode=pad_mode, ndim=3)

    def get_weight(self):
        weight = super().get_weight()
        if self.stride > 1:
            weight = weight.reshape(
                -1, 1, self.kernel_size, self.kernel_size, self.kernel_size
            )
            for i in range(self.stride // 2):
                weight = F.conv3d(weight, self.blur, padding=4)
            weight = weight.reshape(
                self.out_channels,
                self.in_channels,
                self.kernel_size + 2 * self.stride,
                self.kernel_size + 2 * self.stride,
                self.kernel_size + 2 * self.stride,
            )
        return weight


class ConvScaleTranspose3d(ConvScale3d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        invariant=False,
        groups=1,
        stride=2,
        bias=False,
        zero_mean=False,
        bound_norm=False,
        pad_mode="zeros",
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            invariant=invariant,
            groups=groups,
            stride=stride,
            bias=bias,
            zero_mean=zero_mean,
            bound_norm=bound_norm,
            pad_mode=pad_mode,
        )

    def forward(self, x, output_shape):
        return super().backward(x, output_shape)

    def backward(self, x):
        return super().forward(x)
