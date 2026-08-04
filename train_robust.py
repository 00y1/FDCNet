import os
import time
import torch
import random
import logging
import datetime
import warnings
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.data import DataLoader
from pytorch_msssim import ssim

# 导入你的模块
from model import ESSA_UNet
from loss import CombinedLoss
from dataset import fusion_dataset_gt
from logger import setup_logger
from rgb2ycbcr import RGB2YCrCb

# 基础设置
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
warnings.filterwarnings('ignore')


def seed_everything(seed=3407):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def attack(image_vis, image_ir, image_gt, model, step_size=1 / 255, total_steps=3, epsilon=4 / 255):
    """
    PGD 攻击生成对抗样本
    """
    model.eval()
    image_vis = image_vis.cuda()
    image_ir = image_ir.cuda()
    image_gt_y = RGB2YCrCb(image_gt)[:, :1].cuda()

    # 随机初始化扰动
    adv_img_vis = Variable(image_vis.data + torch.randn_like(image_vis) * 0.001, requires_grad=True)
    adv_img_ir = Variable(image_ir.data + torch.randn_like(image_ir) * 0.001, requires_grad=True)

    for _ in range(total_steps):
        model.zero_grad()
        adv_vis_y = RGB2YCrCb(adv_img_vis)[:, :1]
        logits = model(adv_vis_y, adv_img_ir)

        # 攻击损失：MSE + SSIM
        loss_atk = F.mse_loss(logits, image_gt_y) + (1 - ssim(logits, image_gt_y))
        loss_atk.backward()

        with torch.no_grad():
            # 更新可见光扰动
            adv_img_vis += step_size * adv_img_vis.grad.sign()
            eta_v = torch.clamp(adv_img_vis - image_vis, -epsilon, epsilon)
            adv_img_vis = torch.clamp(image_vis + eta_v, 0, 1)

            # 更新红外扰动
            adv_img_ir += step_size * adv_img_ir.grad.sign()
            eta_i = torch.clamp(adv_img_ir - image_ir, -epsilon, epsilon)
            adv_img_ir = torch.clamp(image_ir + eta_i, 0, 1)

        adv_img_vis = adv_img_vis.detach().requires_grad_(True)
        adv_img_ir = adv_img_ir.detach().requires_grad_(True)

    return adv_img_vis.detach(), adv_img_ir.detach()


def train(logger=None):
    seed_everything()
    model_path = './model'
    os.makedirs(model_path, exist_ok=True)

    # 初始化模型与损失函数
    train_model = ESSA_UNet().cuda()
    criterion = CombinedLoss().cuda()

    # 学习率固定为 1e-5
    optimizer = torch.optim.Adam(train_model.parameters(), lr=1e-5)

    # 数据加载
    ir_path = '/root/autodl-tmp/project/A2RNet-main-1/datasets/M3FD/Ir/'
    vis_path = '/root/autodl-tmp/project/A2RNet-main-1/datasets/M3FD/Vis/'
    gt_path = '/root/autodl-tmp/project/A2RNet-main-1/datasets/M3FD/gt/'

    train_dataset = fusion_dataset_gt(ir_path=ir_path, vis_path=vis_path, gt_path=gt_path)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=4, pin_memory=True)
    train_loader.n_iter = len(train_loader)

    # 断点续训逻辑
    start_epoch = 0
    checkpoint_path = os.path.join(model_path, 'latest_checkpoint.pth')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        train_model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        logger.info(f"Loaded checkpoint, resuming from epoch {start_epoch}")
    else:
        logger.info("No checkpoint found, training from scratch.")

    # 时间统计
    st = glob_st = time.time()
    logger.info('Train start! (Improved Attention + CombinedLoss + Adv Training)')

    epochs = 50
    for epo in range(start_epoch, epochs):
        for it, (image_vis, image_ir, image_gt, name) in enumerate(train_loader):
            # 数据准备
            image_vis = image_vis.cuda()
            image_ir = image_ir.cuda()
            image_gt_y = RGB2YCrCb(image_gt)[:, :1].cuda()
            image_vis_y = RGB2YCrCb(image_vis)[:, :1]

            # 1. 生成对抗样本 (Attack)
            image_vis_adv, image_ir_adv = attack(image_vis, image_ir, image_gt, train_model)

            # 2. 训练模式前向传播
            train_model.train()
            optimizer.zero_grad()

            # Clean 分支
            logits_clean = train_model(image_vis_y, image_ir)
            loss_clean, base_c, freq_c = criterion(logits_clean, image_gt_y, image_ir, image_vis_y)

            # Adv 分支
            vis_adv_y = RGB2YCrCb(image_vis_adv)[:, :1]
            logits_adv = train_model(vis_adv_y, image_ir_adv)
            loss_adv, base_a, freq_a = criterion(logits_adv, image_gt_y, image_ir, image_vis_y)

            # 总损失
            loss = loss_clean + loss_adv
            loss.backward()

            # 梯度裁剪防炸
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), max_norm=0.1)
            optimizer.step()

            # 3. 日志打印 (恢复你喜欢的格式)
            ed = time.time()
            t_intv, glob_t_intv = ed - st, ed - glob_st
            now_it = train_loader.n_iter * epo + it + 1
            max_it = train_loader.n_iter * epochs

            # 计算 ETA
            eta_seconds = int((max_it - now_it) * (glob_t_intv / now_it))
            eta_str = str(datetime.timedelta(seconds=eta_seconds))

            if now_it % 10 == 0:
                msg = ', '.join(
                    [
                        'step: {it}/{max_it}',
                        'loss: {loss:.4f}',
                        'loss_clean: {loss_c:.4f}',
                        'base_c: {base_c:.4f}',
                        'freq_c: {freq_c:.4f}',
                        'loss_adv: {loss_a:.4f}',
                        'base_a: {base_a:.4f}',
                        'freq_a: {freq_a:.4f}',
                        'eta: {eta}',
                        'time: {time:.4f}',
                    ]
                ).format(
                    it=now_it,
                    max_it=max_it,
                    loss=loss.item(),
                    loss_c=loss_clean.item(),
                    base_c=base_c.item(),
                    freq_c=freq_c.item(),
                    loss_a=loss_adv.item(),
                    base_a=base_a.item(),
                    freq_a=freq_a.item(),
                    time=t_intv,
                    eta=eta_str,
                )
                logger.info(msg)
                st = ed

        # 每个 Epoch 保存检查点
        checkpoint = {
            'epoch': epo,
            'model_state_dict': train_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }
        torch.save(checkpoint, checkpoint_path)

    # 最终模型保存
    final_file = os.path.join(model_path, 'ESSA_Combined_Adv_Final.pth')
    torch.save(train_model.state_dict(), final_file)
    logger.info(f"Train model saved as: {final_file}")


if __name__ == "__main__":
    logpath = './logs'
    os.makedirs(logpath, exist_ok=True)
    setup_logger(logpath)
    logger = logging.getLogger()
    train(logger)
    print("Train finish!")