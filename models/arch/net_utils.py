import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        _, c, _, _ = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, c, 1, 1) * y + bias.view(1, c, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps
        _, c, _, _ = grad_output.size()
        y, var, weight = ctx.saved_tensors
        g = grad_output * weight.view(1, c, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)
        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1.0 / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return (
            gx,
            (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0),
            grad_output.sum(dim=3).sum(dim=2).sum(dim=0),
            None,
        )


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.register_parameter("weight", nn.Parameter(torch.ones(channels)))
        self.register_parameter("bias", nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)


class DownSample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class UpSample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class CABlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))

    def forward(self, x):
        return x * self.ca(x)


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SinBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block1 = nn.Sequential(
            LayerNorm2d(c),
            nn.Conv2d(c, c * 2, 1),
            nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2),
            SimpleGate(),
            CABlock(c),
            nn.Conv2d(c, c, 1),
        )
        self.block2 = nn.Sequential(
            LayerNorm2d(c), nn.Conv2d(c, c * 2, 1), SimpleGate(), nn.Conv2d(c, c, 1)
        )
        self.a = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.b = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = self.block1(inp)
        x_skip = inp + x * self.a
        x = self.block2(x_skip)
        out = x_skip + x * self.b
        return out


class FourierUnit(nn.Module):
    def __init__(self, channels, fft_norm="ortho"):
        super().__init__()
        self.conv_layer = nn.Conv2d(
            channels * 2,
            channels * 2,
            kernel_size=3,
            padding=1,
            groups=channels * 2,
        )
        self.fft_norm = fft_norm
        self.ln = LayerNorm2d(channels * 2)

    def forward(self, x):
        batch, _, _, _ = x.shape
        fft_dim = (-2, -1)
        ffted = torch.fft.rfftn(x, dim=fft_dim, norm=self.fft_norm)
        ffted = torch.stack((ffted.real, ffted.imag), dim=-1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()
        ffted = ffted.view((batch, -1) + ffted.size()[3:])
        ffted = self.conv_layer(ffted)
        _, c_c, c_h, c_w = ffted.shape
        ffted = F.gelu(
            self.ln(
                ffted.reshape(batch, c_c, -1)
                .transpose(-2, -1)
                .contiguous()
                .transpose(-2, -1)
                .contiguous()
                .reshape(batch, c_c, c_h, c_w)
            )
        )
        ffted = (
            ffted.view((batch, -1, 2) + ffted.size()[2:])
            .permute(0, 1, 3, 4, 2)
            .contiguous()
        )
        ffted = torch.complex(ffted[..., 0], ffted[..., 1])
        output = torch.fft.irfftn(ffted, s=x.shape[-2:], dim=fft_dim, norm=self.fft_norm)
        return output


class ffcFFN(nn.Module):
    def __init__(self, channels, expansion_factor=2):
        super().__init__()
        self.norm = LayerNorm2d(channels)
        hidden_channels = int(channels * expansion_factor)
        self.project_in = nn.Conv2d(channels, hidden_channels * 2, kernel_size=1, bias=False)
        self.conv_local = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
            groups=hidden_channels,
            bias=False,
        )
        self.conv_global = FourierUnit(hidden_channels)
        self.project_out = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        x_local, x_global = self.project_in(self.norm(x)).chunk(2, dim=1)
        x_local = self.conv_local(x_local)
        x_global = self.conv_global(x_global)
        x = self.project_out(x_local * x_global)
        return x


class simpleFFN(nn.Module):
    def __init__(self, dim, expansion_factor, crossOrself="self"):
        super().__init__()
        hidden_channels = int(dim * expansion_factor)
        self.crossOrself = crossOrself
        if self.crossOrself == "self":
            self.norm1 = LayerNorm2d(dim)
            self.project_in = nn.Conv2d(dim, hidden_channels * 2, kernel_size=1)
        else:
            self.norm1 = LayerNorm2d(dim * 2)
            self.project_in = nn.Conv2d(dim * 2, hidden_channels * 2, kernel_size=1, groups=2)

        self.dwconv = nn.Conv2d(
            hidden_channels * 2,
            hidden_channels * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_channels * 2,
        )
        self.project_out = nn.Conv2d(hidden_channels, dim, kernel_size=1)

    def forward(self, x, y=None):
        if self.crossOrself == "self" and y is None:
            x = self.project_in(self.norm1(x))
        elif self.crossOrself != "self" and y is not None:
            x = self.project_in(self.norm1(torch.cat([x, y], dim=1)))

        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = self.project_out(x1 * F.gelu(x2))
        return x
