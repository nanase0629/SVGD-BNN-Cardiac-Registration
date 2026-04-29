import os
from datetime import datetime
from functools import reduce

import torch
import torch.nn as nn
from Modules.Distribution import Gaussian2D
from Modules.Interpolation import RadialBasisLayer
from Modules.Loss import LOSSDICT, RBFBendingEnergyLoss, JacobianDeterminantLoss

from .BaseNetwork import GenerativeRegistrationNetwork
from .ConvBlock import ConvBlock, ConvLayer, ConvLayerBNN, ConvBlockBNN, LearnablePriorBayesConv2d, MambaBlock
import torch.distributions as dist
from einops import rearrange, reduce, repeat

# from torchbnn import BKLLoss
# import datetime
# from datetime import datetime
import torch.nn.functional as F
from torch.nn.utils.stateless import functional_call
class RBFGIInterEncoder(nn.Module):
    def __init__(self,
                 dims=[16, 32, 32, 32, 32],  # 16, 32, 32, 32, 32
                 num_layers=[1, 1, 1, 1, 1],
                 local_dims=[32, 32, 32, 32, 32], # 32, 32, 32, 32, 32
                 local_num_layers=[1, 1, 1, 1, 1]):
        super(RBFGIInterEncoder, self).__init__()
        # self.cb0 = ConvBlockBNN(num_layers[0], dims[0], 2)  # 128
        self.cb0 = ConvBlock(num_layers[0], dims[0], 2)  # 128

        self.do0 = ConvLayer(dims[0], dims[1], 3, 2, 1)  # 64
        self.cb1 = ConvBlock(num_layers[1], dims[1], dims[1])

        self.do1 = ConvLayer(dims[1], dims[2], 3, 2, 1)  # 32
        self.cb2 = ConvBlock(num_layers[2], dims[2], dims[2])

        self.mamba_s1 = MambaBlock(d_model=dims[2], d_state=96, expand=4, d_conv=5)

        self.do2 = ConvLayer(dims[2], dims[3], 3, 2, 1)  # 16
        self.cb3 = ConvBlock(num_layers[3], dims[3], dims[3])

        self.mamba_s2 = MambaBlock(d_model=dims[3], d_state=96, expand=4, d_conv=5)
        
        self.do3 = ConvLayer(dims[3], dims[4], 3, 2, 1)  # 8
        self.cb4 = ConvBlock(num_layers[4], dims[4], dims[4])

        self.mamba_s3 = MambaBlock(d_model=dims[4], d_state=96, expand=4, d_conv=5, use_bnn=True)
        
        # sparse alpha corresponding to control point 
        self.reduce1 = ConvLayer(dims[4], 8, 3, 1, 1)  # 8
        self.qsalpha = Gaussian2D(8, 2, 3, 1, 1)

        # dense branch corresponding to local control point
        self.dconv0 = ConvLayer(2, local_dims[0], 3)  # 64
        # self.dcb0 = ConvBlockBNN(local_num_layers[0], local_dims[0], local_dims[0] + dims[0])
        self.dcb0 = ConvBlock(local_num_layers[0], local_dims[0], local_dims[0] + dims[0])
        
        self.ddo0 = ConvLayer(local_dims[0], local_dims[1], 3, 2, 1)  # 32
        self.dcb1_0 = ConvLayer(local_dims[1] + dims[1], local_dims[1], padding=0)  # 30
        self.dcb1_1 = ConvLayer(local_dims[1], local_dims[1], padding=0)  # 28

        self.ddo1 = ConvLayer(local_dims[1], local_dims[2], 3, 2, 1)  # 14
        self.dcb2 = ConvBlock(local_num_layers[2], local_dims[2], local_dims[2] + dims[2])

        self.mamba_d1 = MambaBlock(d_model=local_dims[2], d_state=96, expand=4, d_conv=5)

        self.ddo2 = ConvLayer(local_dims[2], local_dims[3], 3, padding=0)  # 12
        self.dcb3 = ConvBlock(local_num_layers[3], local_dims[3], local_dims[3] + dims[3])

        self.mamba_d2 = MambaBlock(d_model=local_dims[3], d_state=96, expand=4, d_conv=5)

        self.ddo3 = ConvLayer(local_dims[3], local_dims[4], 3, padding=0)  # 10
        self.dcb4 = ConvBlock(local_num_layers[4], local_dims[4], local_dims[4] + dims[4])

        self.mamba_d3 = MambaBlock(d_model=local_dims[4], d_state=96, expand=4, d_conv=5,use_bnn=True)
        
        # dense alpha
        self.reduce2 = ConvLayer(local_dims[4], 8, 3, 1, 1)  # 10
        self.qdalpha = Gaussian2D(8, 2, 3, 1, 1)

    def forward(self, src, tgt):
        # 输入拼接：将源图像和目标图像在通道维度拼接
        x_in = torch.cat((src, tgt), dim=1)  # shape: [B, 2, H, W]（假设输入为单通道图像）
    
        # --------------------------- 稀疏分支特征提取 ---------------------------
        # 初始卷积块（保持较大分辨率）
        x0 = self.cb0(x_in)  # [B, dims[0], 128, 128]
        
        # 下采样 + 卷积块（逐步降低分辨率）
        x1 = self.cb1(self.do0(x0))  # [B, dims[1], 64, 64]
        x2 = self.cb2(self.do1(x1))  # [B, dims[2], 32, 32]
        
        # Mamba 序列建模（将空间维度展平为序列）
        seq_s2 = rearrange(x2, 'b c h w -> b (h w) c')  # [B, 32*32, dims[2]]
        seq_s2 = self.mamba_s1(seq_s2)  # 使用对应名称的Mamba模块
        x2 = rearrange(seq_s2, 'b (h w) c -> b c h w', h=32, w=32)  # 恢复空间结构
        
        # 继续下采样和特征处理
        x3 = self.cb3(self.do2(x2))  # [B, dims[3], 16, 16]
        seq_s3 = rearrange(x3, 'b c h w -> b (h w) c')  # [B, 16*16, dims[3]]
        seq_s3 = self.mamba_s2(seq_s3)
        x3 = rearrange(seq_s3, 'b (h w) c -> b c h w', h=16, w=16)
        
        x4 = self.cb4(self.do3(x3))  # [B, dims[4], 8, 8]
        seq_s4 = rearrange(x4, 'b c h w -> b (h w) c')  # [B, 8*8, dims[4]]
        seq_s4 = self.mamba_s3(seq_s4)
        x4 = rearrange(seq_s4, 'b (h w) c -> b c h w', h=8, w=8)
        
        # 稀疏alpha参数预测（高斯分布参数）
        re_sparse = self.reduce1(x4)  # [B, 8, 8, 8]
        pqsalpha = self.qsalpha(re_sparse)  # 输出高斯分布的均值和方差
    
        # --------------------------- 密集分支特征提取 ---------------------------
        # 局部区域截取（关注图像中心区域，减少边界干扰）
        # 假设输入图像大小为128x128，截取中心64x64区域
        center_crop = x_in[:, :, 32:96, 32:96]  # [B, 2, 64, 64]
        
        # 初始卷积 + 特征融合（与稀疏分支的x0中心区域融合）
        dx0 = self.dconv0(center_crop)  # [B, local_dims[0], 64, 64]
        dx0 = torch.cat([dx0, x0[:, :, 32:96, 32:96]], dim=1)  # 特征拼接
        dx0 = self.dcb0(dx0)  # [B, local_dims[0], 64, 64]
        
        # 下采样 + 卷积 + 特征融合
        dx1 = self.ddo0(dx0)  # [B, local_dims[1], 32, 32]
        dx1 = torch.cat([dx1, x1[:, :, 16:48, 16:48]], dim=1)  # 与稀疏分支x1中心区域融合
        dx1 = self.dcb1_0(dx1)  # [B, local_dims[1], 30, 30]
        dx1 = self.dcb1_1(dx1)  # [B, local_dims[1], 28, 28]
        
        # 下采样 + Mamba建模 + 特征融合（通过插值统一尺寸）
        dx2_0 = self.ddo1(dx1)  # [B, local_dims[2], 14, 14]
        dx2_1 = torch.nn.functional.interpolate(
            x2[:, :, 8:24, 8:24],  # 稀疏分支x2的中心区域
            size=[14, 14], 
            mode='bilinear', 
            align_corners=False
        )
        dx2 = self.dcb2(torch.cat([dx2_0, dx2_1], dim=1))  # 特征融合
        
        # Mamba序列建模
        seq_d2 = rearrange(dx2, 'b c h w -> b (h w) c')  # [B, 14*14, local_dims[2]]
        seq_d2 = self.mamba_d1(seq_d2)  # 使用对应名称的Mamba模块
        dx2 = rearrange(seq_d2, 'b (h w) c -> b c h w', h=14, w=14)
        
        # 继续下采样和特征融合
        dx3_0 = self.ddo2(dx2)  # [B, local_dims[3], 12, 12]
        dx3_1 = torch.nn.functional.interpolate(
            x3[:, :, 4:12, 4:12],  # 稀疏分支x3的中心区域
            size=[12, 12], 
            mode='bilinear', 
            align_corners=False
        )
        dx3 = self.dcb3(torch.cat([dx3_0, dx3_1], dim=1))  # [B, local_dims[3], 12, 12]
        
        # Mamba建模（新增，与稀疏分支对应）
        seq_d3 = rearrange(dx3, 'b c h w -> b (h w) c')  # [B, 12*12, local_dims[3]]
        seq_d3 = self.mamba_d2(seq_d3)
        dx3 = rearrange(seq_d3, 'b (h w) c -> b c h w', h=12, w=12)
        
        # 最终特征处理
        dx4_0 = self.ddo3(dx3)  # [B, local_dims[4], 10, 10]
        dx4_1 = torch.nn.functional.interpolate(
            x4[:, :, 2:6, 2:6],  # 稀疏分支x4的中心区域
            size=[10, 10], 
            mode='bilinear', 
            align_corners=False
        )
        dx4 = self.dcb4(torch.cat([dx4_0, dx4_1], dim=1))  # [B, local_dims[4], 10, 10]
        
        # Mamba最终建模
        seq_d4 = rearrange(dx4, 'b c h w -> b (h w) c')  # [B, 10*10, local_dims[4]]
        seq_d4 = self.mamba_d3(seq_d4)
        dx4 = rearrange(seq_d4, 'b (h w) c -> b c h w', h=10, w=10)
        
        # 密集alpha参数预测
        re_dense = self.reduce2(dx4)  # [B, 8, 10, 10]
        pqdalpha = self.qdalpha(re_dense)  # 输出高斯分布的均值和方差
    
        return pqsalpha, pqdalpha


class RBFGIGenerativeNetwork(GenerativeRegistrationNetwork):
    def __init__(
            self,
            device,
            encoder_param,
            c=2,
            i_size=[128, 128],
            similarity_factor=60000,
            similarity_loss='LCC',
            similarity_loss_param={},
    ):
        super(RBFGIGenerativeNetwork, self).__init__(i_size)
        # used to ouput flow
        vectors = [torch.arange(0, s) for s in i_size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)[[1, 0]]  # grid: torch.Size([2, 128, 128])
        grid = grid.unsqueeze(0).float()
        self.register_buffer('grid', grid)
        # control point postion
        cp_loc_vectors = [torch.arange(0, s) for s in (8, 8)]
        cp_loc = torch.meshgrid(cp_loc_vectors)
        cp_loc = torch.stack(cp_loc, 2)[:, :, [1, 0]]
        cp_loc = torch.flatten(cp_loc, start_dim=0, end_dim=1).float()  # cp_loc: torch.Size([64, 2])
        # local control point postion
        lcp_loc_vectors = [
            torch.linspace(s, e, 10) for s, e in ((1.5, 5.5), (1.5, 5.5))
        ]
        lcp_loc = torch.meshgrid(lcp_loc_vectors)
        lcp_loc = torch.stack(lcp_loc, 2)[:, :, [1, 0]]
        lcp_loc = torch.flatten(lcp_loc, start_dim=0, end_dim=1).float()  # lcp_loc: torch.Size([100, 2])
        # combine both
        # Ps: chieving the coordinates of all control points.
        cp_loc = torch.cat((cp_loc, lcp_loc), 0)
        self.cp_loc = cp_loc
        self.encoder = RBFGIInterEncoder(**encoder_param)
        self.decoder = RadialBasisLayer(cp_loc, i_size, c)
        # loss
        self.similarity_factor = similarity_factor
        self.similarity_loss = LOSSDICT[similarity_loss](
            **similarity_loss_param)
        self.bending_energy = RBFBendingEnergyLoss(cp_loc, c)
        self.jacobian_loss = JacobianDeterminantLoss()

        # generate a name
        name = str(similarity_loss) + '--'
        for k in similarity_loss_param:
            name += '-' + str(similarity_loss_param[k])
        name += '--' + str(similarity_factor)
        self.name = name

        self.sample_variances = []  # 存储标量值
        self.test_counter = 0

    def forward(self, src, tgt):
        pqsalpha, pqdalpha = self.encoder(src, tgt)
        # uniform alpha
        salpha = self.encoder.qsalpha.sample_z(*pqsalpha)
        salpha = torch.flatten(salpha, start_dim=2)
        salpha = salpha.permute(0, 2, 1)
        # local alpha
        dalpha = self.encoder.qdalpha.sample_z(*pqdalpha)
        dalpha = torch.flatten(dalpha, start_dim=2)
        dalpha = dalpha.permute(0, 2, 1)
        # combine
        alpha = torch.cat((salpha, dalpha), 1)
        phi = self.decoder(alpha)
        w_src = self.transformer(src, phi)
        return phi, w_src, (pqsalpha, pqdalpha)

    # def test(self, src, tgt):
    #     phi_list = []
    #     phi_samples = []
    #     for i in range(10):
    #         pqsalpha, pqdalpha = self.encoder(src, tgt)
    #         # uniform alpha
    #         salpha = pqsalpha[0]
    #         salpha = torch.flatten(salpha, start_dim=2)
    #         salpha = salpha.permute(0, 2, 1)
    #         # local alpha
    #         dalpha = pqdalpha[0]
    #         dalpha = torch.flatten(dalpha, start_dim=2)
    #         dalpha = dalpha.permute(0, 2, 1)
    #         # combine
    #         alpha = torch.cat((salpha, dalpha), 1)
    #         phi = self.decoder(alpha)
    
    #         phi_list.append(phi)
    #         phi_samples.append(phi.detach().clone())
    
    #     # 先计算再平均dice
    #     return phi_samples
    

    def get_average_variance(self):
        """获取所有测试样本的平均方差（标量值）"""
        if not self.sample_variances:
            raise ValueError("No test data has been recorded yet.")
        return sum(self.sample_variances) / len(self.sample_variances)

    def objective(self, src, tgt):
        flow, src_s, (pqsalpha, pqdalpha) = self(src, tgt)
        # sigma terms
        sigmas = torch.flatten(pqsalpha[1], start_dim=2).permute(0, 2, 1)
        sigmad = torch.flatten(pqdalpha[1], start_dim=2).permute(0, 2, 1)
        sigma = torch.cat((sigmas, sigmad), 1)

        mus = torch.flatten(pqsalpha[0], start_dim=2).permute(0, 2, 1)
        mud = torch.flatten(pqdalpha[0], start_dim=2).permute(0, 2, 1)
        mu = torch.cat((mus, mud), 1)

        similarity_loss = self.similarity_loss(src_s, tgt)
        sigma_term = torch.sum(torch.exp(sigma) - sigma, dim=[1, 2])
        smooth_term = self.bending_energy(mu)
        KL_loss = sigma_term * 0.5 + smooth_term
        
        self.similarity_factor = 147000
        weight_klconv = 1e-3
        
        # bkl_loss = CustomKLCalculator(reduction='sum', compensation_mode='ratio') # 采用参数级KL+补偿
        # bkl_loss.set_reference_model(self)
        # kl_conv = bkl_loss(self)

        # jacobian_loss = self.jacobian_loss(flow)
        return {
            'loss': similarity_loss + KL_loss / self.similarity_factor, #+ kl_conv * weight_klconv,  # + jacobian_loss / 10,
            'similarity_loss': similarity_loss,
            'KL_loss': KL_loss
            # 'KL_conv(weight)': kl_conv * weight_klconv
        }


    
    def _plot_deformation_variance_All(self, src, tgt, mean_phi, var_x, var_y, save_path):
        """绘制8张热图（6张原图叠加 + 2张目标图叠加）"""
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        import numpy as np

        plt.figure(figsize=(40, 20))  # 更大的画布
        gs = gridspec.GridSpec(2, 4, width_ratios=[1, 1, 1, 1])  # 2行x4列

        # 统一透明度控制
        def normalize(var):
            var_min = var.min()
            var_max = var.max()
            return (var - var_min) / (var_max - var_min + 1e-8) * 0.8

        alpha_x = normalize(var_x)
        alpha_y = normalize(var_y)

        # 原图和目标图的灰度背景
        bg_src = src if len(src.shape) == 2 else src.mean(axis=0)
        bg_tgt = tgt if len(tgt.shape) == 2 else tgt.mean(axis=0)

        # 计算合并场
        mean_magnitude = np.sqrt(mean_phi[0] ** 2 + mean_phi[1] ** 2)
        var_magnitude = np.sqrt(var_x ** 2 + var_y ** 2)

        # --- 第一行：均值相关 ---
        # 子图1: X方向均值（原图）
        ax0 = plt.subplot(gs[0, 0])
        plt.imshow(bg_src, cmap='gray')
        plt.imshow(np.abs(mean_phi[0]), cmap='Reds', alpha=0.7)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title("X-Mean on Source", fontsize=14)
        plt.axis('off')

        # 子图2: Y方向均值（原图）
        ax1 = plt.subplot(gs[0, 1])
        plt.imshow(bg_src, cmap='gray')
        plt.imshow(np.abs(mean_phi[1]), cmap='Blues', alpha=0.7)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title("Y-Mean on Source", fontsize=14)
        plt.axis('off')

        # 子图3: 合并均值（原图）
        ax2 = plt.subplot(gs[0, 2])
        plt.imshow(bg_src, cmap='gray')
        plt.imshow(mean_magnitude, cmap='Greens', alpha=0.7)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title("Mean Magnitude on Source", fontsize=14)
        plt.axis('off')

        # 子图4: 合并均值（目标图）
        ax3 = plt.subplot(gs[0, 3])
        plt.imshow(bg_tgt, cmap='gray')
        plt.imshow(mean_magnitude, cmap='Greens', alpha=0.7)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title("Mean Magnitude on Target", fontsize=14)
        plt.axis('off')

        # --- 第二行：方差相关 ---
        # 子图5: X方向方差（原图）
        ax4 = plt.subplot(gs[1, 0])
        plt.imshow(bg_src, cmap='gray')
        plt.imshow(var_x, cmap='Oranges', alpha=alpha_x)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title("X-Variance on Source", fontsize=14)
        plt.axis('off')

        # 子图6: Y方向方差（原图）
        ax5 = plt.subplot(gs[1, 1])
        plt.imshow(bg_src, cmap='gray')
        plt.imshow(var_y, cmap='Purples', alpha=alpha_y)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title("Y-Variance on Source", fontsize=14)
        plt.axis('off')

        # 子图7: 合并方差（原图）
        ax6 = plt.subplot(gs[1, 2])
        plt.imshow(bg_src, cmap='gray')
        plt.imshow(var_magnitude, cmap='viridis', alpha=normalize(var_magnitude))
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title("Variance Magnitude on Source", fontsize=14)
        plt.axis('off')

        # 子图8: 合并方差（目标图）
        ax7 = plt.subplot(gs[1, 3])
        plt.imshow(bg_tgt, cmap='gray')
        plt.imshow(var_magnitude, cmap='viridis', alpha=normalize(var_magnitude))
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title("Variance Magnitude on Target", fontsize=14)
        plt.axis('off')

        # 全局标题
        plt.suptitle("Deformation Field Analysis (Source vs Target)", fontsize=18, y=0.95)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved 8-panel overlay plot to {save_path}")


class CustomKLCalculator:
    def __init__(self, reduction='sum', compensation_mode='ratio', reference_model=None):
        """
        通用 KL 计算器，可自动识别多种贝叶斯层（如 LearnablePriorBayesConv2d / BayesConv1dLRT）
        """
        self.reduction = reduction
        self.compensation_mode = compensation_mode
        self._layer_param_cache = {}
        self._total_bnn_params = 0

        if reference_model is not None:
            self._calculate_total_bnn_params(reference_model)

    # ----------------- 通用检测函数 -----------------
    def _is_bnn_layer(self, m):
        """判断一个层是否是贝叶斯层"""
        return hasattr(m, "kl_divergence") and callable(m.kl_divergence)

    # ----------------- 总参数统计 -----------------
    def _calculate_total_bnn_params(self, model):
        self._total_bnn_params = 0
        for name, m in model.named_modules():
            if self._is_bnn_layer(m):
                # 只统计存在均值参数的层
                if hasattr(m, "weight_mu"):
                    num_params = m.weight_mu.numel()
                    if hasattr(m, "bias_mu") and m.bias_mu is not None:
                        num_params += m.bias_mu.numel()
                    self._total_bnn_params += num_params

    def set_reference_model(self, model):
        self._calculate_total_bnn_params(model)

    # ----------------- 缓存层参数 -----------------
    def _update_param_cache(self, model):
        self._layer_param_cache.clear()
        for name, m in model.named_modules():
            if self._is_bnn_layer(m):
                if hasattr(m, "weight_mu"):
                    num_params = m.weight_mu.numel()
                    if hasattr(m, "bias_mu") and m.bias_mu is not None:
                        num_params += m.bias_mu.numel()
                    self._layer_param_cache[name] = num_params

    # ----------------- 主计算逻辑 -----------------
    def __call__(self, model):
        self._update_param_cache(model)

        total_kl = torch.tensor(0.0, device=next(model.parameters()).device)
        sampling_params = 0

        for name, m in model.named_modules():
            if self._is_bnn_layer(m):
                # 若有 use_sampling 控制参数，则只在启用采样时计算KL
                if hasattr(m, "use_sampling") and not m.use_sampling:
                    continue

                kl = m.kl_divergence() if hasattr(m, "kl_divergence") else torch.tensor(0.0)
                num_params = self._layer_param_cache.get(name, 0)

                if num_params > 0:
                    total_kl = total_kl + kl / num_params
                    sampling_params += num_params

        # 补偿机制
        if self.compensation_mode == 'ratio' and sampling_params > 0 and self._total_bnn_params > 0:
            param_ratio = self._total_bnn_params / sampling_params
            total_kl = total_kl * param_ratio

        # reduction 模式
        if self.reduction == 'mean':
            num_layers = sum(1 for _, m in model.named_modules() if self._is_bnn_layer(m))
            if num_layers > 0:
                total_kl = total_kl / num_layers

        return total_kl

    def get_total_params(self):
        return self._total_bnn_params
