import torch
import torch.nn as nn
import torch.nn.functional as F
from model.Mask_VQ_VAE.networks import LearnableColorMask

class DualOutputLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=0.5, gamma=0.25, delta=0.5):
        super().__init__()
        self.alpha = alpha  # 重建损失权重
        self.beta = beta    # 输出1的权重
        self.gamma = gamma  # VQ损失权重
        self.delta = delta  # mask_loss的权重
        self.mask = LearnableColorMask()
        
    def forward(self, output1, output2, vq_loss, target1, target2):
        masked_output1 = self.mask(output1)
        masked_output2 = self.mask(output2)
        # 遮罩
        masked_target1 = self.mask(target1)
        masked_target2 = self.mask(target2)
        mask_loss1 = F.mse_loss(masked_output1, masked_target1)
        mask_loss2 = F.mse_loss(masked_output2, masked_target2)
        mask_loss = mask_loss1 + mask_loss2
        # 重建损失
        recon_loss1 = F.mse_loss(output1, target1)
        recon_loss2 = F.mse_loss(output2, target2)
        recon_loss = self.alpha * (self.beta * recon_loss1 + (1 - self.beta) * recon_loss2)
        
        # 总损失
        total_loss = recon_loss + self.gamma * vq_loss + self.delta * mask_loss
        
        return total_loss, recon_loss, self.gamma * vq_loss, self.delta * mask_loss
    

class BaseColorMask(nn.Module):
    def __init__(self, init_lower=[100/179, 50/255, 20/255], 
                 init_upper=[130/179, 255/255, 200/255], 
                 temperature=10.0):
        """
        基于颜色的可学习掩码模块
        
        参数:
            init_lower: 初始下界 (H, S, V) 归一化到 [0, 1]
            init_upper: 初始上界 (H, S, V) 归一化到 [0, 1]
            temperature: 控制掩码软硬程度的温度参数
        """
        super().__init__()
        # 初始化可学习参数 (使用逆sigmoid初始化)
        self.lower_param = nn.Parameter(
            torch.logit(torch.tensor(init_lower, dtype=torch.float32)).unsqueeze(0))
        self.upper_param = nn.Parameter(
            torch.logit(torch.tensor(init_upper, dtype=torch.float32)).unsqueeze(0))
        self.temperature = temperature

    def forward(self, x):
        """
        输入: 
            x: RGB图像 [B, 3, H, W], 值范围 [0, 1]
        输出:
            mask: 软掩码 [B, 1, H, W], 值范围 [0, 1] (1表示背景区域)
        """
        # 将RGB转换为HSV (归一化到[0, 1])
        hsv = self.rgb_to_hsv(x)
        
        # 获取可学习的边界 (使用sigmoid确保值在[0, 1]范围内)
        lower_bound = torch.sigmoid(self.lower_param)  # [1, 3]
        upper_bound = torch.sigmoid(self.upper_param)  # [1, 3]
        
        # 扩展边界到与输入相同的维度 [B, 3, H, W]
        lower_bound = lower_bound.view(1, 3, 1, 1).expand_as(hsv)
        upper_bound = upper_bound.view(1, 3, 1, 1).expand_as(hsv)
        
        # 计算每个通道的掩码分数
        # 使用sigmoid创建平滑过渡而不是硬阈值
        lower_score = torch.sigmoid((hsv - lower_bound) * self.temperature)
        upper_score = torch.sigmoid((upper_bound - hsv) * self.temperature)
        
        # 组合三个通道的分数
        channel_scores = lower_score * upper_score
        mask = channel_scores.prod(dim=1, keepdim=True)  # [B, 1, H, W]
        
        return mask

    def rgb_to_hsv(self, rgb):
        """
        将RGB图像转换为HSV (归一化到[0, 1])
        
        参考: https://en.wikipedia.org/wiki/HSL_and_HSV
        输入: RGB图像 [B, 3, H, W] 值范围 [0, 1]
        输出: HSV图像 [B, 3, H, W] 值范围 [0, 1]
        """
        r, g, b = rgb.chunk(3, dim=1)
        
        # 计算值通道 (V)
        v = rgb.max(dim=1, keepdim=True)[0]
        
        # 计算饱和度通道 (S)
        min_val = rgb.min(dim=1, keepdim=True)[0]
        s = (v - min_val) / (v + 1e-8)
        s = torch.where(v < 1e-8, torch.zeros_like(s), s)
        
        # 计算色相通道 (H)
        # 注意: OpenCV的H范围是0-180，这里归一化到0-1
        hue = torch.zeros_like(v)
        delta = v - min_val + 1e-8
        
        # 红色是最大值的情况
        mask_r = (v == r)  # 保持原始维度 [B, 1, H, W]
        h_r = (g - b) / delta
        h_r = torch.where(h_r < 0, h_r + 6, h_r)
        hue = torch.where(mask_r, h_r / 6, hue)  # 使用 torch.where 替代索引
        
        # 绿色是最大值的情况
        mask_g = (v == g)  # 保持原始维度 [B, 1, H, W]
        h_g = 2 + (b - r) / delta
        hue = torch.where(mask_g, h_g / 6, hue)  # 使用 torch.where 替代索引
        
        # 蓝色是最大值的情况
        mask_b = (v == b)  # 保持原始维度 [B, 1, H, W]
        h_b = 4 + (r - g) / delta
        hue = torch.where(mask_b, h_b / 6, hue)  # 使用 torch.where 替代索引
        
        # 当delta为0时，色相设为0
        hue = torch.where(delta < 1e-8, torch.zeros_like(hue), hue)
        
        # 确保色相在[0, 1]范围内
        hue = hue % 1.0
        
        return torch.cat([hue, s, v], dim=1)