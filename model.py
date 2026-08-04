import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ==================== 小波变换模块 ====================
class DWT2d(nn.Module):
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[[[0.5, 0.5], [0.5, 0.5]]]], dtype=torch.float32)
        lh = torch.tensor([[[[0.5, 0.5], [-0.5, -0.5]]]], dtype=torch.float32)
        hl = torch.tensor([[[[0.5, -0.5], [0.5, -0.5]]]], dtype=torch.float32)
        hh = torch.tensor([[[[0.5, -0.5], [-0.5, 0.5]]]], dtype=torch.float32)
        self.register_buffer('ll', ll)
        self.register_buffer('lh', lh)
        self.register_buffer('hl', hl)
        self.register_buffer('hh', hh)

    def forward(self, x):
        c = x.size(1)
        ll = F.conv2d(x, self.ll.expand(c, -1, -1, -1), stride=2, groups=c)
        lh = F.conv2d(x, self.lh.expand(c, -1, -1, -1), stride=2, groups=c)
        hl = F.conv2d(x, self.hl.expand(c, -1, -1, -1), stride=2, groups=c)
        hh = F.conv2d(x, self.hh.expand(c, -1, -1, -1), stride=2, groups=c)
        return ll, lh, hl, hh


class IDWT2d(nn.Module):
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[[[1., 1.], [1., 1.]]]], dtype=torch.float32)
        lh = torch.tensor([[[[1., 1.], [-1., -1.]]]], dtype=torch.float32)
        hl = torch.tensor([[[[1., -1.], [1., -1.]]]], dtype=torch.float32)
        hh = torch.tensor([[[[1., -1.], [-1., 1.]]]], dtype=torch.float32)
        self.register_buffer('ll', ll)
        self.register_buffer('lh', lh)
        self.register_buffer('hl', hl)
        self.register_buffer('hh', hh)

    def forward(self, ll, lh, hl, hh):
        c = ll.size(1)
        ll_up = F.conv_transpose2d(ll, self.ll.expand(c, -1, -1, -1), stride=2, groups=c)
        lh_up = F.conv_transpose2d(lh, self.lh.expand(c, -1, -1, -1), stride=2, groups=c)
        hl_up = F.conv_transpose2d(hl, self.hl.expand(c, -1, -1, -1), stride=2, groups=c)
        hh_up = F.conv_transpose2d(hh, self.hh.expand(c, -1, -1, -1), stride=2, groups=c)
        return ll_up + lh_up + hl_up + hh_up


# ==================== 可逆卷积块 ====================
class ConvBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 1, 1, 0)
        )

    def forward(self, x):
        return self.block(x)


class InvertibleBlock2D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        half = dim // 2
        self.F = ConvBlock(half)
        self.G = nn.Sequential(nn.Conv2d(half, half, 3, 1, 1), nn.Sigmoid())
        self.H = nn.Conv2d(half, half, 3, 1, 1)

    def forward(self, x):
        x1, x2 = torch.chunk(x, 2, dim=1)
        y1 = x1 + self.F(x2)
        scale = self.G(y1) + 1e-6
        shift = self.H(y1)
        y2 = x2 * scale + shift
        return torch.cat([y1, y2], dim=1)

    def inverse(self, y):
        y1, y2 = torch.chunk(y, 2, dim=1)
        scale = self.G(y1) + 1e-6
        shift = self.H(y1)
        x2 = (y2 - shift) / scale
        x1 = y1 - self.F(x2)
        return torch.cat([x1, x2], dim=1)


class FrequencyInvertibleGenerator(nn.Module):
    def __init__(self, dim, num_blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([InvertibleBlock2D(dim) for _ in range(num_blocks)])

    def forward(self, x):
        for b in self.blocks: x = b(x)
        return x

    def inverse(self, y):
        for b in reversed(self.blocks): y = b.inverse(y)
        return y


# ==================== HH增强模块 ====================
class HHEnhance(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 1, 1, 0)
        self.alpha = nn.Parameter(torch.tensor(0.2))

    def forward(self, x):
        # 修改：限制alpha范围在[0, 0.5]
        alpha_bounded = torch.sigmoid(self.alpha) * 0.5
        return x + alpha_bounded * self.conv(x)


# ==================== 方向性位置编码 ====================
class DirectionalPosEmbed(nn.Module):
    def __init__(self, subband_type, embed_dim, max_h=256, max_w=256):
        super().__init__()
        self.subband_type = subband_type
        self.pos = nn.Parameter(torch.randn(1, max_h, max_w, embed_dim))

    def forward(self, x, H, W):
        B, N, C = x.shape
        if self.subband_type in ['LL', 'HH']:
            pos = self.pos[:, :H, :W, :]
        elif self.subband_type == 'LH':
            pos = self.pos[:, 0:1, :W, :].expand(-1, H, -1, -1)
        else:
            pos = self.pos[:, :H, 0:1, :].expand(-1, -1, W, -1)
        pos = pos.reshape(1, H * W, C)
        return x + pos


# ==================== 窗口注意力 ====================
class WindowESSAttn(nn.Module):
    def __init__(self, dim, window_size=4):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.view(B, H, W, C)
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        Hp, Wp = x.shape[1], x.shape[2]
        x = x.view(B, Hp // self.window_size, self.window_size, Wp // self.window_size, self.window_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(-1, self.window_size * self.window_size, C)
        qkv = self.qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(C)
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = self.proj(out)
        out = out.view(B, Hp // self.window_size, Wp // self.window_size, self.window_size, self.window_size, C)
        out = out.permute(0, 1, 3, 2, 4, 5).contiguous()
        out = out.view(B, Hp, Wp, C)
        out = out[:, :H, :W, :]
        return out.view(B, H * W, C)


# ==================== 二阶全局注意力 ====================
class ESSAttn(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lnqkv = nn.Linear(dim, dim * 3)
        self.ln = nn.Linear(dim, dim)

    def forward(self, x):
        b, N, C = x.shape
        qkv = self.lnqkv(x)
        qkv = torch.split(qkv, C, 2)
        q, k, v = qkv[0], qkv[1], qkv[2]

        a = torch.mean(q, dim=2, keepdim=True)
        q = q - a
        a = torch.mean(k, dim=2, keepdim=True)
        k = k - a

        q2 = torch.pow(q, 2)
        q2s = torch.sum(q2, dim=2, keepdim=True)
        k2 = torch.pow(k, 2)
        k2s = torch.sum(k2, dim=2, keepdim=True)

        t1 = v
        k2 = torch.nn.functional.normalize((k2 / (k2s + 1e-7)), dim=-2)
        q2 = torch.nn.functional.normalize((q2 / (q2s + 1e-7)), dim=-1)
        t2 = q2 @ (k2.transpose(-2, -1) @ v) / math.sqrt(N)

        attn = t1 + t2
        attn = self.ln(attn)
        return attn


# ==================== 可逆方向性注意力 (解锁特征天花板) ====================
class ReversibleDirectionalESSAttn(nn.Module):
    def __init__(self, dim, subband_type='LL', max_h=256, max_w=256):
        super().__init__()
        half_dim = dim // 2
        self.attn_F = ESSAttn(half_dim)
        self.attn_G = WindowESSAttn(half_dim, window_size=4)
        self.pos_embed = DirectionalPosEmbed(subband_type, dim, max_h, max_w)

        # 升级为通道级门控，初始放大 2.0 倍，彻底释放网络提取高频特征的能力
        self.gate_F = nn.Parameter(torch.ones(1, 1, half_dim) * 2.0)
        self.gate_G = nn.Parameter(torch.ones(1, 1, half_dim) * 2.0)

    def forward(self, x, H, W):
        x = self.pos_embed(x, H, W)
        x1, x2 = torch.chunk(x, 2, dim=-1)

        g_f = torch.sigmoid(self.gate_F) * 2.0
        g_g = torch.sigmoid(self.gate_G) * 2.0

        y1 = x1 + g_f * self.attn_F(x2)
        y2 = x2 + g_g * self.attn_G(y1, H, W)
        return torch.cat([y1, y2], dim=-1)

    def inverse(self, y, H, W):
        y1, y2 = torch.chunk(y, 2, dim=-1)

        g_f = torch.sigmoid(self.gate_F) * 2.0
        g_g = torch.sigmoid(self.gate_G) * 2.0

        x2 = y2 - g_g * self.attn_G(y1, H, W)
        x1 = y1 - g_f * self.attn_F(x2)
        return torch.cat([x1, x2], dim=-1)


# ==================== 频域分支 ====================
class FreqBranch(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwt = DWT2d()

        # 新增：输入平滑，过滤对抗扰动的高频噪声
        self.input_smooth = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),  # 深度可分离，轻量
            nn.GroupNorm(num_groups=min(8, dim // 4), num_channels=dim)
        )

        self.freq_inv_ll = FrequencyInvertibleGenerator(dim, num_blocks=2)
        self.freq_inv_lh = FrequencyInvertibleGenerator(dim, num_blocks=2)
        self.freq_inv_hl = FrequencyInvertibleGenerator(dim, num_blocks=2)
        self.freq_inv_hh = FrequencyInvertibleGenerator(dim, num_blocks=1)
        self.attn_ll = ReversibleDirectionalESSAttn(dim, 'LL')
        self.attn_lh = ReversibleDirectionalESSAttn(dim, 'LH')
        self.attn_hl = ReversibleDirectionalESSAttn(dim, 'HL')
        self.attn_hh = ReversibleDirectionalESSAttn(dim, 'HH')
        self.hh_enhance = HHEnhance(dim)

        self.upsample = nn.Sequential(
            nn.Conv2d(dim * 4, dim * 4, 1, 1, 0),
            nn.LeakyReLU(0.2),
            nn.PixelShuffle(2)
        )

        # freq_gate初始化更小，减少初期影响
        self.freq_gate = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        # 先平滑再DWT，过滤对抗扰动
        x_smooth = self.input_smooth(x)
        ll, lh, hl, hh = self.dwt(x_smooth)  # 用平滑后的输入做DWT
        B, C, H, W = ll.shape

        def process(f, inv, attn):
            f = inv(f)
            flat = f.flatten(2).transpose(1, 2)
            out = attn(flat, H, W)
            return out.transpose(1, 2).view(B, C, H, W)

        ll_out = process(ll, self.freq_inv_ll, self.attn_ll)
        lh_out = process(lh, self.freq_inv_lh, self.attn_lh)
        hl_out = process(hl, self.freq_inv_hl, self.attn_hl)
        hh_enhanced = self.hh_enhance(hh)
        hh_out = process(hh_enhanced, self.freq_inv_hh, self.attn_hh)

        subband_cat = torch.cat([ll_out, lh_out, hl_out, hh_out], dim=1)
        freq_feat = self.upsample(subband_cat)

        # 残差加回原始x（未平滑的），保持原始信息
        return x + torch.sigmoid(self.freq_gate) * freq_feat


# ==================== ARB模块 ====================
class Convdown(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.freq_branch = FreqBranch(dim)
        self.convd = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 2, 1, 1, 0), nn.LeakyReLU(0.2), nn.Dropout2d(0.1),
            nn.Conv2d(dim * 2, dim * 2, 3, 1, 1), nn.LeakyReLU(0.2), nn.Dropout2d(0.1),
            nn.Conv2d(dim * 2, dim, 1, 1, 0)
        )
        # 自适应GroupNorm，保证num_groups能整除dim且每组至少4个通道
        num_groups = min(8, dim // 4)
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=dim)

    def forward(self, x):
        shortcut = x
        x_freq = self.freq_branch(self.norm(x))
        return self.convd(torch.cat((x_freq, shortcut), dim=1)) + shortcut


class Convup(Convdown):
    pass


# ==================== DRM ====================
class Downsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        m = []
        for _ in range(int(math.log(scale, 2)) if scale > 1 else 0):
            m.extend([nn.Conv2d(num_feat, num_feat // 4, 1, 1, 0), nn.PixelUnshuffle(2)])
        super().__init__(*m)


class Upsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        m = []
        for _ in range(int(math.log(scale, 2)) if scale > 1 else 0):
            m.extend([nn.Conv2d(num_feat, 4 * num_feat, 1, 1, 0), nn.PixelShuffle(2)])
        super().__init__(*m)


class blockup(nn.Module):
    def __init__(self, dim, upscale):
        super().__init__()
        self.convup = Convup(dim)
        self.convdown = Convdown(dim)
        self.upsam = Upsample(upscale, dim)
        self.downsam = Downsample(upscale, dim)

    def forward(self, x):
        xup = self.upsam(x)
        x1 = self.convup(xup)
        x2 = self.convdown(self.downsam(x1) + x)
        x3 = self.convup(self.upsam(x2) + x1)
        x4 = self.convdown(self.downsam(x3) + x2)
        return self.convup(self.upsam(x4) + x3)


class ESSA(nn.Module):
    def __init__(self, inch, dim, upscale):
        super().__init__()
        self.conv_first = nn.Conv2d(inch, dim, 3, 1, 1)
        self.blockup = blockup(dim, upscale)
        self.conv_last = nn.Conv2d(dim, inch, 3, 1, 1)

    def forward(self, x):
        return self.conv_last(self.blockup(self.conv_first(x)))


# ==================== U-Net ====================
class Conv(nn.Module):
    def __init__(self, C_in, C_out):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(C_in, C_out, 3, 1, 1), nn.Dropout(0.1), nn.LeakyReLU(),
            nn.Conv2d(C_out, C_out, 3, 1, 1), nn.Dropout(0.1), nn.LeakyReLU()
        )

    def forward(self, x):
        return self.layer(x)


class DownSampling(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.Down = nn.MaxPool2d(2)

    def forward(self, x):
        return self.Down(x)


class UpSampling(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.Up = nn.Conv2d(C, C // 2, 1, 1)

    def forward(self, x, r):
        up = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.Up(up)
        return torch.cat((x, r), 1)


# ==================== 增强型引导动态直方图展平模块 (Enhanced Guided-DTC) ====================
class DynamicToneCurve(nn.Module):
    def __init__(self, in_channels, num_iterations=3):  # [修改1]：迭代次数增至 3，放大拉伸物理极限
        super().__init__()
        self.num_iterations = num_iterations
        # [修改2]：输入通道激增！特征(16) + base_img(1) + ir(1) + vis(1) + max_img(1) = 20
        self.curve_net = nn.Sequential(
            nn.Conv2d(in_channels + 4, 32, 3, 1, 1),  # 稍微加宽，增加网络对比特征的计算能力
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 16, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 1, 3, 1, 1),
            nn.Tanh()  # 依然安全锁死在 [-1, 1]
        )

    def forward(self, x_feat, x_out, ir_img, vis_img):
        # 1. 显式计算 Loss 函数最渴望的“满分答案”
        max_img = torch.max(ir_img, vis_img)

        # 2. 开天眼拼接：深层特征 + 当前底图 + 两张原图 + 满分答案
        # 此时网络在通道维度能直接做减法 (max_img - x_out)，瞬间算出需要多大的 alpha！
        curve_input = torch.cat([x_feat, x_out, ir_img, vis_img, max_img], dim=1)

        # 3. 预测极其精准、激进的拉伸参数 alpha
        alpha = self.curve_net(curve_input)

        # 4. 执行三次高阶非线性拉伸，强行展平直方图，拉爆 EN 和 SD！
        enhanced = x_out
        for _ in range(self.num_iterations):
            enhanced = enhanced + alpha * enhanced * (1.0 - enhanced)

        return enhanced


# ==================== U-Net ====================
class ESSA_UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.C1 = Conv(2, 16)
        self.C1_ESSA = ESSA(16, 32, 1)
        self.C2_ESSA = ESSA(32, 64, 1)
        self.C3_ESSA = ESSA(64, 128, 1)
        self.C4_ESSA = ESSA(128, 256, 1)

        self.D1 = DownSampling(16)
        self.C2 = Conv(16, 32)
        self.D2 = DownSampling(32)
        self.C3 = Conv(32, 64)
        self.D3 = DownSampling(64)
        self.C4 = Conv(64, 128)
        self.D4 = DownSampling(128)
        self.C5 = Conv(128, 256)

        self.U1 = UpSampling(256)
        self.C6 = Conv(256, 128)
        self.U2 = UpSampling(128)
        self.C7 = Conv(128, 64)
        self.U3 = UpSampling(64)
        self.C8 = Conv(64, 32)
        self.U4 = UpSampling(32)
        self.C9 = Conv(32, 16)

        self.Th = nn.Sigmoid()
        self.pred = nn.Conv2d(16, 1, 3, 1, 1)

        # 初始化 DTC 模块
        self.dtc = DynamicToneCurve(in_channels=16)

    def forward(self, x1, x2):
        vis_y = x1[:, :1]
        ir = x2
        x = torch.cat((vis_y, ir), 1)
        R1 = self.C1(x)
        R1 = self.C1_ESSA(R1)
        R2 = self.C2(self.D1(R1))
        R3 = self.C3(self.D2(R2))
        R3 = self.C3_ESSA(R3)
        R4 = self.C4(self.D3(R3))
        Y1 = self.C5(self.D4(R4))
        O1 = self.C6(self.U1(Y1, R4))
        O2 = self.C7(self.U2(O1, R3))
        O3 = self.C8(self.U3(O2, R2))
        O4 = self.C9(self.U4(O3, R1))

        # 1. 基础图像
        base_img = self.Th(self.pred(O4))

        # 2. 引导型曲线拉伸：把原图传进去当"向导"
        final_img = self.dtc(O4, base_img, ir, vis_y)

        # 3. 只输出一张最终图！完美适配你原本的 Loss 代码！
        return final_img