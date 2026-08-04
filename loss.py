import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim

# ==================== 基础损失 (MSE + SSIM) ====================
class fusion_loss_adv(nn.Module):
    def __init__(self):
        super(fusion_loss_adv, self).__init__()

    def forward(self, generate_img_adv, generate_img):
        loss_mse = F.mse_loss(generate_img_adv, generate_img)
        loss_ssim = 1 - ssim(generate_img_adv, generate_img)
        loss_total = 100 * loss_mse + 100 * loss_ssim
        return loss_total, loss_mse, loss_ssim

# ==================== 频域模块 ====================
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
        device = x.device
        ll = self.ll.to(device)
        lh = self.lh.to(device)
        hl = self.hl.to(device)
        hh = self.hh.to(device)
        c = x.size(1)
        ll_out = F.conv2d(x, ll.repeat(c, 1, 1, 1), stride=2, groups=c)
        lh_out = F.conv2d(x, lh.repeat(c, 1, 1, 1), stride=2, groups=c)
        hl_out = F.conv2d(x, hl.repeat(c, 1, 1, 1), stride=2, groups=c)
        hh_out = F.conv2d(x, hh.repeat(c, 1, 1, 1), stride=2, groups=c)
        return ll_out, lh_out, hl_out, hh_out

# ==================== 频域损失 ====================
class FrequencyContentLoss(nn.Module):
    def __init__(self, lambda_low=1.0, lambda_struct=0.5, lambda_high_cap=0.1):
        super().__init__()
        self.lambda_low = lambda_low
        self.lambda_struct = lambda_struct
        self.lambda_high_cap = lambda_high_cap
        self.dwt = DWT2d()

    def forward(self, img_fusion, img_ir, img_vis):
        f_ll, f_lh, f_hl, f_hh = self.dwt(img_fusion)
        ir_ll, ir_lh, ir_hl, ir_hh = self.dwt(img_ir)
        vis_ll, vis_lh, vis_hl, vis_hh = self.dwt(img_vis)

        # 低频：均值约束
        loss_low = F.l1_loss(f_ll, (ir_ll + vis_ll) / 2)

        # 结构约束
        loss_struct = F.l1_loss(img_fusion, torch.max(img_ir, img_vis))

        # 高频上界约束：融合的高频不能超过两个源图像高频的最大值
        # 这是一个软上界，只惩罚超出的部分
        max_lh = torch.max(ir_lh.abs(), vis_lh.abs())
        max_hl = torch.max(ir_hl.abs(), vis_hl.abs())
        max_hh = torch.max(ir_hh.abs(), vis_hh.abs())

        loss_high_cap = (
            F.relu(f_lh.abs() - max_lh).mean() +
            F.relu(f_hl.abs() - max_hl).mean() +
            F.relu(f_hh.abs() - max_hh).mean()
        ) / 3

        return (self.lambda_low * loss_low +
                self.lambda_struct * loss_struct +
                self.lambda_high_cap * loss_high_cap)

# ==================== 组合损失 ====================
class CombinedLoss(nn.Module):
    def __init__(self, alpha_max=0.46, k=7e-4):
        super().__init__()
        self.alpha_max = alpha_max
        self.k = k
        self.base_loss = fusion_loss_adv()
        self.freq_loss = FrequencyContentLoss(lambda_low=1.0, lambda_struct=0.5)
        self.register_buffer("step", torch.zeros(1))
        self.register_buffer("freq_ema", torch.tensor(1.0))

    def forward(self, img_fusion, pseudo_label, img_ir, img_vis):
        device = img_fusion.device

        if self.step.device != device:
            self.step = self.step.to(device)
        if self.freq_ema.device != device:
            self.freq_ema = self.freq_ema.to(device)

        if self.training:
            self.step += 1

        step = self.step.clamp(max=50000)
        alpha = self.alpha_max * (1 - torch.exp(-self.k * step))

        base_total, _, _ = self.base_loss(img_fusion, pseudo_label)
        freq_total = self.freq_loss(img_fusion, img_ir, img_vis)

        with torch.no_grad():
            self.freq_ema = 0.99 * self.freq_ema + 0.01 * freq_total.detach()

        freq_total_norm = freq_total / (self.freq_ema + 1e-6)

        with torch.no_grad():
            ratio = base_total.detach() / (freq_total_norm.detach() + 1e-6)
            balance = torch.clamp(ratio, 1.0, 1.2)  # 再缩小动态范围
            warm = torch.clamp(self.step / 2000, 0, 1)
            warm = warm.to(device)
            balance = balance.to(device)
            balance = balance * warm

        total = base_total + alpha * balance * freq_total_norm
        return total, base_total, freq_total

# ==================== 对抗损失 ====================
class AdversarialTotalLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super().__init__()
        self.combined_loss = CombinedLoss(alpha)

    def forward(self, img_fusion_clean, img_fusion_adv, pseudo_label, img_ir, img_vis):
        loss_clean, base_clean, freq_clean = self.combined_loss(
            img_fusion_clean, pseudo_label, img_ir, img_vis
        )
        loss_adv, base_adv, freq_adv = self.combined_loss(
            img_fusion_adv, pseudo_label, img_ir, img_vis
        )
        total = loss_clean + loss_adv
        return total, (loss_clean, loss_adv), (base_clean, base_adv), (freq_clean, freq_adv)