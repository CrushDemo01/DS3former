import torch
import torch.nn as nn
import torch.nn.functional as F
from models.arch.net_utils import (
    LayerNorm2d,
    UpSample,
    DownSample,
    simpleFFN,
    ffcFFN,
    SinBlock,
)
from models.arch.swin_det import FeatureTransformerBlock


class SparseDualAtt(nn.Module):
    # SparseGSA, dual, neg_relu
    def __init__(self, channels, num_heads, crossOrSelf="self", bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.crossOrSelf = crossOrSelf
        if crossOrSelf == "self":
            self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=bias)
            self.qkv_dwconv = nn.Conv2d(
                channels * 3,
                channels * 3,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=channels * 3,
                bias=bias,
            )
        elif crossOrSelf == "cross":
            self.q = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)
            self.q_dwconv = nn.Conv2d(
                channels, channels, kernel_size=3, stride=1, padding=1, bias=bias
            )
            self.kv = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=bias)
            self.kv_dwconv = nn.Conv2d(
                channels * 2,
                channels * 2,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=channels * 2,
                bias=bias,
            )

        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)
        self.project_out_2 = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)

    def forward(self, Q, KV=None):
        if self.crossOrSelf == "self" and KV is None:
            q, k, v = self.qkv_dwconv(self.qkv(Q)).chunk(3, dim=1)
        elif self.crossOrSelf == "cross" and KV is not None:
            kv = self.kv_dwconv(self.kv(KV))
            k, v = kv.chunk(2, dim=1)
            q = self.q_dwconv(self.q(Q))

        b, _, h, w = q.shape

        q = q.reshape(b, self.num_heads, -1, h * w)
        k = k.reshape(b, self.num_heads, -1, h * w)
        v = v.reshape(b, self.num_heads, -1, h * w)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)

        attn = torch.matmul(q, k.transpose(-2, -1).contiguous()) * self.temperature

        positive_attn = torch.relu(attn) ** 2
        negative_attn = torch.relu(-attn) ** 2
        positive_out = self.project_out(
            torch.matmul(positive_attn, v).reshape(b, -1, h, w)
        )
        negative_out = self.project_out_2(
            torch.matmul(negative_attn, v).reshape(b, -1, h, w)
        )
        return positive_out, negative_out


class DualSelfAtt(nn.Module):
    # SparseGSA, dual, neg_relu
    def __init__(self, channels, num_heads, bias=True):
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.norm2 = LayerNorm2d(channels)
        self.attn1 = SparseDualAtt(channels, num_heads, crossOrSelf="self", bias=bias)
        self.attn2 = SparseDualAtt(channels, num_heads, crossOrSelf="self", bias=bias)

    def forward(self, x, y):
        positive_out_x, negative_out_x = self.attn1(self.norm1(x))
        positive_out_y, negative_out_y = self.attn2(self.norm2(y))
        return positive_out_x + negative_out_y, positive_out_y + negative_out_x


class DualCrossAtt(nn.Module):
    # SparseGSA, dual, neg_relu
    def __init__(self, channels, num_heads, bias=True):
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.norm2 = LayerNorm2d(channels)
        self.attn1 = SparseDualAtt(channels, num_heads, crossOrSelf="cross", bias=bias)
        self.attn2 = SparseDualAtt(channels, num_heads, crossOrSelf="cross", bias=bias)

    def forward(self, x_q, x, y_q, y):
        positive_out_x, negative_out_x = self.attn1(self.norm1(x_q), self.norm1(x))
        positive_out_y, negative_out_y = self.attn2(self.norm2(y_q), self.norm2(y))
        return positive_out_x + negative_out_y, positive_out_y + negative_out_x


class DualCrossEncTransformer(nn.Module):
    def __init__(self, channels, num_heads, expansion_factor) -> None:
        super().__init__()
        self.attn = DualCrossAtt(channels, num_heads)
        # self.ffn1 = GDFN(channels, expansion_factor)
        # self.ffn2 = GDFN(channels, expansion_factor)
        self.ffn1 = simpleFFN(channels, expansion_factor, "cross")
        self.ffn2 = simpleFFN(channels, expansion_factor, "cross")

    def forward(
        self, x_q, x, y_q, y
    ):  # torch.Size([1, 64, 100, 150]) torch.Size([1, 192, 25, 38])
        attn_t, attn_r = self.attn(x_q, x, y_q, y)
        # print("attn_t.shape, x.shape", attn_t.shape, x.shape)
        # # 数据类型
        # print("attn_t.dtype, x.dtype", attn_t.dtype, x.dtype)
        x = x + attn_t
        y = y + attn_r
        ffn_t, ffn_r = self.ffn1(x, x_q), self.ffn2(y, y_q)
        return x + ffn_t, y + ffn_r


class DualTransformer_ffcFFN(nn.Module):
    def __init__(self, channels, num_heads, expansion_factor, bias=False):
        super().__init__()
        self.attn = DualSelfAtt(channels, num_heads)
        # self.ffn1 = GDFN(channels, expansion_factor)
        # self.ffn2 = GDFN(channels, expansion_factor)
        # self.ffn1 = simpleFFN(channels, expansion_factor)
        # self.ffn2 = simpleFFN(channels, expansion_factor)
        self.ffn1 = ffcFFN(channels, expansion_factor)
        self.ffn2 = ffcFFN(channels, expansion_factor)

    def forward(self, x, y):
        attn_x, attn_y = self.attn(x, y)
        x = x + attn_x
        y = y + attn_y
        ffn_t, ffn_r = self.ffn1(x), self.ffn2(y)
        return x + ffn_t, y + ffn_r


class MiddleLayer_U(nn.Module):
    def __init__(self, num_blocks, channels, num_heads, expansion_factor) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.blocks.append(
                DualCrossEncTransformer(channels, num_heads, expansion_factor)
            )

    def forward(self, x_q, y_q, enc_x=None, enc_y=None):
        x, y = enc_x, enc_y
        for i in range(len(self.blocks)):
            x, y = self.blocks[i](x_q, x, y_q, y)
        return x, y


class DecLayer_ffcFFN(nn.Module):
    def __init__(
        self, num_blocks, channels, num_heads, expansion_factor, bias=False
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.blocks.append(
                DualTransformer_ffcFFN(channels, num_heads, expansion_factor)
            )

    def forward(self, x, y):
        for block in self.blocks:
            x, y = block(x, y)
        return x, y


class DS3former(nn.Module):
    def __init__(
        self,
        num_blocks=[4, 6, 6, 8],
        num_heads=[1, 2, 4, 8],
        channels=[48, 96, 192, 384],
        expansion_factor=2.66,
        backbone_weight_path="./weights/swin_large_o365_finetune.pth",
    ):
        super().__init__()
        self.pretrain_net = FeatureTransformerBlock(
            out_channels_list=channels, ckpt_path=backbone_weight_path
        )
        self.embedding = nn.Conv2d(3, channels[0] * 2, kernel_size=3, padding=1)

        self.encoders = nn.ModuleList(
            [
                DecLayer_ffcFFN(
                    num_blocks[2], channels[2], num_heads[2], expansion_factor
                ),
                DecLayer_ffcFFN(
                    num_blocks[1], channels[1], num_heads[1], expansion_factor
                ),
                DecLayer_ffcFFN(
                    num_blocks[0], channels[0], num_heads[0], expansion_factor
                ),
            ]
        )
        self.encoders_pt = nn.ModuleList(
            [
                DecLayer_ffcFFN(
                    num_blocks[3], channels[3], num_heads[3], expansion_factor
                ),
                DecLayer_ffcFFN(
                    num_blocks[2], channels[2], num_heads[2], expansion_factor
                ),
                DecLayer_ffcFFN(
                    num_blocks[1], channels[1], num_heads[1], expansion_factor
                ),
                DecLayer_ffcFFN(
                    num_blocks[0], channels[0], num_heads[0], expansion_factor
                ),
            ]
        )

        self.middlers = nn.ModuleList(
            [
                MiddleLayer_U(
                    num_blocks[2], channels[2], num_heads[2], expansion_factor
                ),
                MiddleLayer_U(
                    num_blocks[1], channels[1], num_heads[1], expansion_factor
                ),
                MiddleLayer_U(
                    num_blocks[0], channels[0], num_heads[0], expansion_factor
                ),
            ]
        )

        self.downs = nn.ModuleList(
            [DownSample(num_ch) for num_ch in list(reversed(channels))[1:]]
        )
        self.downs_r = nn.ModuleList(
            [DownSample(num_ch) for num_ch in list(reversed(channels))[1:]]
        )
        self.ups = nn.ModuleList(
            [UpSample(num_ch) for num_ch in list(reversed(channels))[:-1]]
        )
        self.ups_r = nn.ModuleList(
            [UpSample(num_ch) for num_ch in list(reversed(channels))[:-1]]
        )

        self.reduces = nn.ModuleList(
            [
                nn.Conv2d(channels[i], channels[i - 1], kernel_size=1, bias=False)
                for i in reversed(range(1, len(channels)))
            ]
        )
        self.reduces_r = nn.ModuleList(
            [
                nn.Conv2d(channels[i], channels[i - 1], kernel_size=1, bias=False)
                for i in reversed(range(1, len(channels)))
            ]
        )

        self.decoders = nn.ModuleList(
            [
                DecLayer_ffcFFN(
                    num_blocks[3], channels[3], num_heads[3], expansion_factor
                ),
                DecLayer_ffcFFN(
                    num_blocks[2], channels[2], num_heads[2], expansion_factor
                ),
                DecLayer_ffcFFN(
                    num_blocks[1], channels[1], num_heads[1], expansion_factor
                ),
            ]
        )

        self.refinement = DecLayer_ffcFFN(
            num_blocks[0], channels[1], num_heads[0], expansion_factor
        )
        self.lrm = nn.Sequential(
            SinBlock(channels[1]),
            nn.Conv2d(channels[1], 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )
        self.output_t_s = nn.ModuleList(
            [
                nn.Conv2d(channels[3], 3, kernel_size=3, padding=1, bias=False),
                nn.Conv2d(channels[2], 3, kernel_size=3, padding=1, bias=False),
                nn.Conv2d(channels[1], 3, kernel_size=3, padding=1, bias=False),
                nn.Conv2d(channels[1], 3, kernel_size=3, padding=1, bias=False),
            ]
        )
        self.output_r_s = self.output_t_s
        # self.output_r_s = nn.ModuleList([
        #     nn.Conv2d(channels[3], 3, kernel_size=3, padding=1, bias=False),
        #     nn.Conv2d(channels[2], 3, kernel_size=3, padding=1, bias=False),
        #     nn.Conv2d(channels[1], 3, kernel_size=3, padding=1, bias=False),
        #     nn.Conv2d(channels[1], 3, kernel_size=3, padding=1, bias=False),
        #     ])
        self.img_param = nn.Parameter(torch.ones(1, 3, 1, 1))

    def forward(self, x, feats_x=None):
        pt_t, pt_r = self.pretrain_net(x)
        img_x = x

        en_t, en_r = self.embedding(img_x).chunk(2, dim=1)
        encoder_outs = []
        for i in reversed(range(len(self.encoders))):
            en_t, en_r = self.encoders[i](en_t, en_r)
            encoder_outs.append([en_t, en_r])
            en_t, en_r = self.downs[i](en_t), self.downs_r[i](en_r)
        encoder_outs.append([en_t, en_r])

        output_ts = []
        output_rs = []

        et, er = encoder_outs.pop()  # torch.Size([1, 256, 28, 28])
        ptt, ptr = self.encoders_pt[0](pt_t[0], pt_r[0])
        t, r = self.decoders[0](et + ptt, er + ptr)  # torch.Size([1, 256, 28, 28])
        output_ts.append(self.output_t_s[0](t))
        output_rs.append(self.output_r_s[0](r))

        t = self.ups[0](t)
        r = self.ups_r[0](r)  # torch.Size([1, 128, 56, 56])
        et, er = encoder_outs.pop()  # torch.Size([1, 128, 56, 56])
        ptt, ptr = self.encoders_pt[1](pt_t[1], pt_r[1])
        t_y, r_y = self.middlers[0](t, r, et + ptt, er + ptr)
        t = self.reduces[0](torch.cat([t, t_y], dim=1))
        r = self.reduces_r[0](torch.cat([r, r_y], dim=1))

        t, r = self.decoders[1](t, r)
        output_ts.append(self.output_t_s[1](t))
        output_rs.append(self.output_r_s[1](r))

        t = self.ups[1](t)
        r = self.ups_r[1](r)
        et, er = encoder_outs.pop()
        ptt, ptr = self.encoders_pt[2](pt_t[2], pt_r[2])
        t_y, r_y = self.middlers[1](t, r, et + ptt, er + ptr)
        t = self.reduces[1](torch.cat([t, t_y], dim=1))
        r = self.reduces_r[1](torch.cat([r, r_y], dim=1))

        t, r = self.decoders[2](t, r)
        output_ts.append(self.output_t_s[2](t))
        output_rs.append(self.output_r_s[2](r))

        t = self.ups[2](t)
        r = self.ups_r[2](r)
        et, er = encoder_outs.pop()
        ptt, ptr = self.encoders_pt[3](pt_t[3], pt_r[3])
        t_y, r_y = self.middlers[2](t, r, et + ptt, er + ptr)

        t, r = self.refinement(torch.cat([t, t_y], dim=1), torch.cat([r, r_y], dim=1))
        rr = self.lrm(t + r)
        t = self.output_t_s[3](t) + self.img_param * img_x
        r = self.output_r_s[3](r)

        return t, r, output_ts, output_rs, rr
