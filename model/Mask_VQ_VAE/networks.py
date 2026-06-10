import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, 1)
        )
    
    def forward(self, x):
        return x + self.block(x)

class Encoder(nn.Module):
    def __init__(self, in_channels, hidden_dim, num_residual):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, hidden_dim//2, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim//2, hidden_dim, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
        ]
        
        for _ in range(num_residual):
            layers.append(ResidualBlock(hidden_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

class Decoder(nn.Module):
    def __init__(self, out_channels, hidden_dim, num_residual):
        super().__init__()
        layers = []
        for _ in range(num_residual):
            layers.append(ResidualBlock(hidden_dim))
        
        layers.extend([
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_dim, hidden_dim//2, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_dim//2, out_channels, 4, stride=2, padding=1)
        ])
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        
        self.embeddings = nn.Embedding(num_embeddings, embedding_dim)
        self.embeddings.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
    
    def forward(self, z):
        # 展平空间维度
        z_flat = z.permute(0, 2, 3, 1).contiguous()
        flat_shape = z_flat.shape
        z_flat = z_flat.view(-1, self.embedding_dim)
        
        # 计算与码本的距离
        distances = (torch.sum(z_flat**2, dim=1, keepdim=True) 
                    + torch.sum(self.embeddings.weight**2, dim=1)
                    - 2 * torch.matmul(z_flat, self.embeddings.weight.t()))
        
        # 量化
        encoding_indices = torch.argmin(distances, dim=1)
        quantized_flat = self.embeddings(encoding_indices)
        
        # 计算VQ损失
        e_latent_loss = F.mse_loss(quantized_flat.detach(), z_flat)
        q_latent_loss = F.mse_loss(quantized_flat, z_flat.detach())
        vq_loss = q_latent_loss + self.commitment_cost * e_latent_loss
        
        # 直通估计器
        quantized_flat = z_flat + (quantized_flat - z_flat).detach()
        
        # 恢复形状
        quantized = quantized_flat.view(flat_shape).permute(0, 3, 1, 2).contiguous()
        return quantized, vq_loss

class VQVAE_DualOutput(nn.Module):
    def __init__(self, in_channels=3, hidden_dim=128, num_residual=2, 
                 num_embeddings=512, embedding_dim=32, commitment_cost=0.25,
                 use_color_mask=True):
        super().__init__()
        self.use_color_mask = use_color_mask
        
        if use_color_mask:
            # 添加颜色掩码模块
            self.color_mask = LearnableColorMask()
            # 编码器输入通道增加1个（原始图像+掩码）
            self.encoder = Encoder(in_channels + 1, hidden_dim, num_residual)
        else:
            self.encoder = Encoder(in_channels, hidden_dim, num_residual)
        
        self.pre_quant = nn.Conv2d(hidden_dim, embedding_dim, 1)
        self.vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.post_quant = nn.Conv2d(embedding_dim, hidden_dim, 1)
        self.decoder1 = Decoder(in_channels, hidden_dim, num_residual)
        self.decoder2 = Decoder(in_channels, hidden_dim, num_residual)
    
    def forward(self, x):
        if self.use_color_mask:
            # 生成颜色掩码
            mask = self.color_mask(x)
            # 将掩码与原始图像拼接
            x_masked = torch.cat([x, mask], dim=1)
            z = self.encoder(x_masked)
        else:
            z = self.encoder(x)
            
        quantized, vq_loss = self.vq(self.pre_quant(z))
        x_recon = self.post_quant(quantized)
        output1 = torch.sigmoid(self.decoder1(x_recon))
        output2 = torch.sigmoid(self.decoder2(x_recon))
        return output1, output2, vq_loss

class LearnableColorMask(nn.Module):
    def __init__(self, init_lower=[100/179, 50/255, 20/255], 
                 init_upper=[130/179, 255/255, 200/255], 
                 temperature=10.0, refine_alpha=0.1):
        """
        基于颜色先验 + 轻量 refine 的可学习掩码模块
        
        参数:
            init_lower: 初始下界 (H, S, V) 归一化到 [0, 1]
            init_upper: 初始上界 (H, S, V) 归一化到 [0, 1]
            temperature: 控制 sigmoid 的陡峭程度（未使用，保留接口）
            refine_alpha: refine 模块的影响系数（建议 0.0 ~ 0.2）
        """
        super().__init__()
        # 初始化可学习的HSV边界
        self.lower_param = nn.Parameter(
            torch.logit(torch.tensor(init_lower, dtype=torch.float32)).unsqueeze(0))
        self.upper_param = nn.Parameter(
            torch.logit(torch.tensor(init_upper, dtype=torch.float32)).unsqueeze(0))

        # 极轻量 refine 模块（只做微调）
        self.refine = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        self.refine_alpha = refine_alpha  # 微调系数，影响程度较小

    def forward(self, x):
        """
        输入: 
            x: RGB图像 [B, 3, H, W], 值范围 [0, 1]
        输出:
            mask: refined 的掩码 [B, 1, H, W] (1表示背景区域)
        """
        # Step 1: 生成基于HSV的硬阈值mask
        hsv = self.rgb_to_hsv(x)

        lower_bound = torch.sigmoid(self.lower_param).view(1, 3, 1, 1).expand_as(hsv)
        upper_bound = torch.sigmoid(self.upper_param).view(1, 3, 1, 1).expand_as(hsv)

        lower_mask = (hsv >= lower_bound).to(torch.float32)
        upper_mask = (hsv <= upper_bound).to(torch.float32)

        channel_masks = lower_mask * upper_mask
        hard_mask = channel_masks.min(dim=1, keepdim=True).values  # [B, 1, H, W]
        # 假设 hard_mask 是你生成的 [B, 1, H, W] 的 Tensor
        # Step 2: 极轻量 refine（结合原始图像和初始mask）
        x_with_mask = torch.cat([x, hard_mask], dim=1) 
        refine_signal = self.refine(x_with_mask)
        # Step 3: 将 refine 结果叠加到原始mask，并限制在 [0, 1]
        final_mask = hard_mask + self.refine_alpha * refine_signal
        final_mask = final_mask.clamp(0, 1)

        return final_mask

    def rgb_to_hsv(self, rgb):
        """
        将RGB图像转换为HSV (归一化到[0, 1])
        
        输入: RGB图像 [B, 3, H, W] 值范围 [0, 1]
        输出: HSV图像 [B, 3, H, W] 值范围 [0, 1]
        """
        r, g, b = rgb.chunk(3, dim=1)

        v = rgb.max(dim=1, keepdim=True)[0]
        min_val = rgb.min(dim=1, keepdim=True)[0]
        s = (v - min_val) / (v + 1e-8)
        s = torch.where(v < 1e-8, torch.zeros_like(s), s)

        hue = torch.zeros_like(v)
        delta = v - min_val + 1e-8

        mask_r = (v == r)
        h_r = (g - b) / delta
        h_r = torch.where(h_r < 0, h_r + 6, h_r)
        hue = torch.where(mask_r, h_r / 6, hue)

        mask_g = (v == g)
        h_g = 2 + (b - r) / delta
        hue = torch.where(mask_g, h_g / 6, hue)

        mask_b = (v == b)
        h_b = 4 + (r - g) / delta
        hue = torch.where(mask_b, h_b / 6, hue)

        hue = torch.where(delta < 1e-8, torch.zeros_like(hue), hue)
        hue = hue % 1.0

        return torch.cat([hue, s, v], dim=1)