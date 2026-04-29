import os
from datetime import datetime
from functools import reduce

import torch
import torch.nn as nn
from Modules.Distribution import Gaussian2D
from Modules.Interpolation import RadialBasisLayer
from Modules.Loss import LOSSDICT, RBFBendingEnergyLoss, JacobianDeterminantLoss

from .BaseNetwork import GenerativeRegistrationNetwork
from .ConvBlock import ConvBlock, ConvLayer, ConvLayerBNN, ConvBlockBNN, LearnablePriorBayesConv2d, MambaBlock, \
    MambaBlockBNN_C, MambaBlockBNN_X, MambaBlockBNN_DT
import torch.distributions as dist
from einops import rearrange, reduce, repeat
import math
# from torchbnn import BKLLoss
# import datetime
# from datetime import datetime
import torch.nn.functional as F
from torch.func import functional_call as func_call
import copy
from torch.nn.utils import stateless
import numpy as np

class RBFGIInterEncoder(nn.Module):
    def __init__(self,
                 dims=[16, 32, 32, 32, 32],  # 16, 32, 32, 32, 32
                 num_layers=[1, 1, 1, 1, 1],
                 local_dims=[32, 32, 32, 32, 32],  # 32, 32, 32, 32, 32
                 local_num_layers=[1, 1, 1, 1, 1]):
        super(RBFGIInterEncoder, self).__init__()
        # self.cb0 = ConvBlockBNN(num_layers[0], dims[0], 2)  # 128
        self.cb0 = ConvBlock(num_layers[0], dims[0], 2)  # 128

        self.do0 = ConvLayer(dims[0], dims[1], 3, 2, 1)  # 64
        self.cb1 = ConvBlock(num_layers[1], dims[1], dims[1])

        self.do1 = ConvLayer(dims[1], dims[2], 3, 2, 1)  # 32
        self.cb2 = ConvBlock(num_layers[2], dims[2], dims[2])

        self.mamba_s1 = MambaBlock(d_model=dims[2], d_state=96, expand=4, d_conv=5) # d_state=96

        self.do2 = ConvLayer(dims[2], dims[3], 3, 2, 1)  # 16
        self.cb3 = ConvBlock(num_layers[3], dims[3], dims[3])

        self.mamba_s2 = MambaBlock(d_model=dims[3], d_state=96, expand=4, d_conv=5)

        self.do3 = ConvLayer(dims[3], dims[4], 3, 2, 1)  # 8
        self.cb4 = ConvBlock(num_layers[4], dims[4], dims[4])

        self.mamba_s3 = MambaBlockBNN_C(d_model=dims[4], d_state=96, expand=4, d_conv=5)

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

        self.mamba_d3 = MambaBlockBNN_C(d_model=local_dims[4], d_state=96, expand=4, d_conv=5)

        # dense alpha
        self.reduce2 = ConvLayer(local_dims[4], 8, 3, 1, 1)  # 10
        self.qdalpha = Gaussian2D(8, 2, 3, 1, 1)

    def forward(self, src, tgt, sample=1):
        # ===================== basic setup =====================
        x_in = torch.cat((src, tgt), dim=1)  # [B, 2, H, W]

        # ===================== sparse branch (deterministic) =====================
        x0 = self.cb0(x_in)                  # [B, dims[0], 128, 128]
        x1 = self.cb1(self.do0(x0))           # [B, dims[1], 64, 64]
        x2 = self.cb2(self.do1(x1))           # [B, dims[2], 32, 32]

        seq_s2 = rearrange(x2, 'b c h w -> b (h w) c')
        seq_s2 = self.mamba_s1(seq_s2)
        x2 = rearrange(seq_s2, 'b (h w) c -> b c h w', h=32, w=32)

        x3 = self.cb3(self.do2(x2))           # [B, dims[3], 16, 16]
        seq_s3 = rearrange(x3, 'b c h w -> b (h w) c')
        seq_s3 = self.mamba_s2(seq_s3)
        x3 = rearrange(seq_s3, 'b (h w) c -> b c h w', h=16, w=16)

        x4 = self.cb4(self.do3(x3))           # [B, dims[4], 8, 8]
        seq_s4 = rearrange(x4, 'b c h w -> b (h w) c')

        # ===================== dense branch (deterministic until last Mamba) =====================
        center_crop = x_in[:, :, 32:96, 32:96]

        dx0 = self.dconv0(center_crop)
        dx0 = self.dcb0(torch.cat([dx0, x0[:, :, 32:96, 32:96]], dim=1))

        dx1 = self.ddo0(dx0)
        dx1 = self.dcb1_1(self.dcb1_0(
            torch.cat([dx1, x1[:, :, 16:48, 16:48]], dim=1)
        ))

        dx2_0 = self.ddo1(dx1)
        dx2_1 = torch.nn.functional.interpolate(
            x2[:, :, 8:24, 8:24], size=[14, 14],
            mode='bilinear', align_corners=False
        )
        dx2 = self.dcb2(torch.cat([dx2_0, dx2_1], dim=1))

        seq_d2 = rearrange(dx2, 'b c h w -> b (h w) c')
        seq_d2 = self.mamba_d1(seq_d2)
        dx2 = rearrange(seq_d2, 'b (h w) c -> b c h w', h=14, w=14)

        dx3_0 = self.ddo2(dx2)
        dx3_1 = torch.nn.functional.interpolate(
            x3[:, :, 4:12, 4:12], size=[12, 12],
            mode='bilinear', align_corners=False
        )
        dx3 = self.dcb3(torch.cat([dx3_0, dx3_1], dim=1))

        seq_d3 = rearrange(dx3, 'b c h w -> b (h w) c')
        seq_d3 = self.mamba_d2(seq_d3)
        dx3 = rearrange(seq_d3, 'b (h w) c -> b c h w', h=12, w=12)

        dx4_0 = self.ddo3(dx3)
        dx4_1 = torch.nn.functional.interpolate(
            x4[:, :, 2:6, 2:6], size=[10, 10],
            mode='bilinear', align_corners=False
        )
        dx4 = self.dcb4(torch.cat([dx4_0, dx4_1], dim=1))
        seq_d4 = rearrange(dx4, 'b c h w -> b (h w) c')

        # ===================== Monte Carlo sampling (ONLY BNN Mamba) =====================
        seq_s4_samples = []
        seq_d4_samples = []

        # ----------- single-pass outputs (keep original behavior) -----------
        seq_s4_1 = self.mamba_s3(seq_s4)
        x4 = rearrange(seq_s4_1, 'b (h w) c -> b c h w', h=8, w=8)
        re_sparse = self.reduce1(x4)
        pqsalpha = self.qsalpha(re_sparse)   # (mu, logvar)

        seq_d4_1 = self.mamba_d3(seq_d4)
        dx4 = rearrange(seq_d4_1, 'b (h w) c -> b c h w', h=10, w=10)
        re_dense = self.reduce2(dx4)
        pqdalpha = self.qdalpha(re_dense)    # (mu, logvar)

        # ----------- MC samples for uncertainty ONLY -----------
        if sample == 1:
            return pqsalpha, pqdalpha
        
        with torch.no_grad():
            for _ in range(sample):
                seq_s4_s = self.mamba_s3(seq_s4)   # stochastic due to BNN-C
                seq_d4_s = self.mamba_d3(seq_d4)

                seq_s4_samples.append(seq_s4_s)
                seq_d4_samples.append(seq_d4_s)

        # ===================== stack =====================
        seq_s4_stack = torch.stack(seq_s4_samples, dim=0)   # [S,B,Ls,C]
        seq_d4_stack = torch.stack(seq_d4_samples, dim=0)   # [S,B,Ld,C]

        # ===================== Mamba mean & variance =====================
        mean_s = seq_s4_stack.mean(dim=0)      # [B,Ls,C]
        var_s  = seq_s4_stack.var(dim=0, unbiased=False)

        mean_d = seq_d4_stack.mean(dim=0)      # [B,Ld,C]
        var_d  = seq_d4_stack.var(dim=0, unbiased=False)

        # ===================== global scalar SNR =====================
        eps = 1e-6

        signal = mean_s.pow(2).mean() + mean_d.pow(2).mean()
        noise  = var_s.mean() + var_d.mean()

        snr_mamba = signal / (noise + eps)

        # ===================== return =====================
        return pqsalpha, pqdalpha, snr_mamba
    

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
        
        self._phi_var_epoch= []
        self._mamba_var_epoch = []
        

    # def forward(self, src, tgt): #无多次采样
    #     pqsalpha, pqdalpha = self.encoder(src, tgt)
    #     # uniform alpha
    #     salpha = self.encoder.qsalpha.sample_z(*pqsalpha)
    #     salpha = torch.flatten(salpha, start_dim=2)
    #     salpha = salpha.permute(0, 2, 1)
    #     # local alpha
    #     dalpha = self.encoder.qdalpha.sample_z(*pqdalpha)
    #     dalpha = torch.flatten(dalpha, start_dim=2)
    #     dalpha = dalpha.permute(0, 2, 1)
    #     # combine
    #     alpha = torch.cat((salpha, dalpha), 1)
    #     phi = self.decoder(alpha)
    #     w_src = self.transformer(src, phi)
    #     return phi, w_src, (pqsalpha, pqdalpha)
    
    def forward(self, src, tgt, sample=1):  # Monte Carlo sampling
        # encoder returns:
        # pqsalpha = (mu_s, logvar_s) with shape [S, B, C, H, W]
        # pqdalpha = (mu_d, logvar_d) with shape [S, B, C, H, W]
        if sample == 1:
            pqsalpha, pqdalpha= self.encoder(src, tgt, sample)
            salpha = self.encoder.qsalpha.sample_z(*pqsalpha)
            #salpha = pqsalpha[0]
            salpha = torch.flatten(salpha, start_dim=2)
            salpha = salpha.permute(0, 2, 1)
            # local alpha
            dalpha = self.encoder.qdalpha.sample_z(*pqdalpha)
            # dalpha = pqdalpha[0]
            dalpha = torch.flatten(dalpha, start_dim=2)
            dalpha = dalpha.permute(0, 2, 1)
            # combine
            alpha = torch.cat((salpha, dalpha), 1)
            phi = self.decoder(alpha)
            w_src = self.transformer(src, phi)
            return phi, w_src, (pqsalpha, pqdalpha)
        
        pqsalpha, pqdalpha, m_SNR = self.encoder(src, tgt, sample)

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
        return phi, w_src, (pqsalpha, pqdalpha), m_SNR

    def test_DVF(self, src, tgt, save_vis=True, case_name="case"):
        """
        Generate deformation field(s) and save DVF magnitude visualizations.
        Compatible shapes:
        - 2D image pair: src/tgt [B, C, H, W], phi [B, C_dvf, H, W]
        - 3D volume:     src/tgt [B, C, D, H, W], phi [B, C_dvf, D, H, W]
        Saves images to ./photo/ as PNGs. Returns phi_samples list (detached).
        """
        import os
        import torch
        import matplotlib
        matplotlib.use("Agg")  # ensure headless-friendly
        import matplotlib.pyplot as plt
        import numpy as np

        os.makedirs("photo", exist_ok=True)

        phi_list = []
        phi_samples = []
        pred_dist_list = []
        alpha_list = []  # 新增
        for i in range(1):
            pqsalpha, pqdalpha = self.encoder(src, tgt)

            # pred_dist_list.append((pqsalpha, pqdalpha))

            # uniform alpha
            # salpha = pqsalpha[0]
            salpha = self.encoder.qsalpha.sample_z(*pqsalpha)
            salpha = torch.flatten(salpha, start_dim=2)
            salpha = salpha.permute(0, 2, 1)
            # local alpha
            # dalpha = pqdalpha[0]
            dalpha = self.encoder.qdalpha.sample_z(*pqdalpha)
            dalpha = torch.flatten(dalpha, start_dim=2)
            dalpha = dalpha.permute(0, 2, 1)
            # combine
            alpha = torch.cat((salpha, dalpha), 1)
            alpha_list.append(alpha.detach().cpu())  # 保存 alpha

            phi = self.decoder(alpha)
            phi_list.append(phi)
            phi_samples.append(phi.detach().clone())

        # 平均DVF再计算
        phi_mean = torch.mean(torch.stack(phi_list, dim=0), dim=0)
        w_src = self.transformer(src, phi_mean)
        
        if not save_vis:
            return phi_mean, w_src

        # ---- Helper: compute magnitude (handles 2D or 3D DVF) ----
        def compute_dvf_magnitude(phi_tensor):
            if phi_tensor.dim() == 3:
                return torch.sqrt(torch.sum(phi_tensor**2, dim=0))
            elif phi_tensor.dim() == 4:
                return torch.sqrt(torch.sum(phi_tensor**2, dim=0))
            else:
                raise ValueError(f"Unsupported phi tensor dim {phi_tensor.dim()}")

        # ---- Normalize & enhancement ----
        def normalize_percentile(tensor2d, pct=98.0, eps=1e-8, gamma=0.5):
            v = tensor2d.flatten()
            pval = torch.quantile(v, pct / 100.0).item()
            clipped = torch.clamp(tensor2d, max=pval)
            mn = clipped.min()
            mx = clipped.max()
            norm = (clipped - mn) / (mx - mn + eps)
            return norm ** gamma

        # ---- Compute + Visualize ----
        phi_detached = phi_mean.detach().cpu()
        B = phi_detached.shape[0]

        for b in range(B):
            phi_b = phi_detached[b]

            try:
                dvf_mag = compute_dvf_magnitude(phi_b)
            except:
                continue

            vis = normalize_percentile(dvf_mag)
            vis_np = vis.numpy()

            overlay_name = f"dvf_overlay_{case_name}_b{b}.png"
            try:
                if tgt is not None and tgt.dim() == 4:
                    tgt_img = tgt[b, 0].detach().cpu().numpy()
                else:
                    tgt_img = None
            except:
                tgt_img = None

            plt.figure(figsize=(6,6))
            if tgt_img is not None:
                plt.imshow(tgt_img, cmap="gray")
                plt.imshow(vis_np, cmap="jet", alpha=0.32, vmin=0.0, vmax=1.0)
            else:
                plt.imshow(vis_np, cmap="jet", vmin=0.0, vmax=1.0)

            plt.axis("off")
            plt.title(f"DVF magnitude (2D) b{b}")
            plt.colorbar(label="DVF magnitude")
            plt.savefig(os.path.join("photo", overlay_name), dpi=300, bbox_inches="tight")
            plt.close()
            print(f"[INFO] Saved {overlay_name}")

        return phi_mean, w_src
    
    def test_jac(self, src, tgt, save_vis=True, case_name="case"):
        import os
        import torch
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        import torch.nn.functional as F

        os.makedirs("photo_jac", exist_ok=True)

        phi_list = []
        phi_samples = []
        for i in range(5):
            pqsalpha, pqdalpha = self.encoder(src, tgt)

            salpha = self.encoder.qsalpha.sample_z(*pqsalpha)
            salpha = torch.flatten(salpha, start_dim=2).permute(0,2,1)

            dalpha = self.encoder.qdalpha.sample_z(*pqdalpha)
            dalpha = torch.flatten(dalpha, start_dim=2).permute(0,2,1)

            alpha = torch.cat((salpha, dalpha), dim=1)

            phi = self.decoder(alpha)
            phi_list.append(phi)
            phi_samples.append(phi.detach().clone())

        phi_mean = torch.mean(torch.stack(phi_list, dim=0), dim=0)
        w_src = self.transformer(src, phi_mean)
        
        phi_tensor = torch.stack(phi_samples)
        phi_variance = torch.var(phi_tensor, dim=0)
        for i in range(phi_variance.shape[0]):
            sample_var_mean = torch.mean(phi_variance[i])  # 计算单样本方差的均值
            self.sample_variances.append(sample_var_mean.item())  # 存储标量值
        self.test_counter += phi_variance.shape[0]
        
        if not save_vis:
            return phi_mean, w_src

        # =====================================================
        # --------- 计算 Jacobian determinant --------------- 
        # =====================================================
        def compute_jacobian_det(phi):
            """
            phi: [2,H,W] → displacement field (dx,dy)
            """
            dx = phi[0]
            dy = phi[1]

            # spatial gradient
            dx_x = F.pad(dx[:, 1:] - dx[:, :-1], (1,0))  
            dx_y = F.pad(dx[1:, :] - dx[:-1, :], (0,0,1,0))

            dy_x = F.pad(dy[:, 1:] - dy[:, :-1], (1,0))
            dy_y = F.pad(dy[1:, :] - dy[:-1, :], (0,0,1,0))

            # Jacobian determinant (2D case)
            J = (1 + dx_x) * (1 + dy_y) - dx_y * dy_x
            return J


        # -----------------------------------------------------
        # ---------- Normalize Jacobian for visualization ------
        # -----------------------------------------------------
        def normalize_jacobian(J, vmin=0.2, vmax=1.8):
            """
            映射范围：
            - <=0 变黑（不可逆）
            - <1 蓝色 → 收缩
            - ≈1 绿色/黄色 → 稳定
            - >1 红色 → 膨胀
            """
            J = torch.clamp(J, vmin, vmax)
            J_norm = (J - vmin) / (vmax - vmin)
            return J_norm

        # -----------------------------------------------------
        # ---------- 可视化并保存 --------------------------------
        # -----------------------------------------------------
        phi_cpu = phi_mean.detach().cpu()
        B = phi_cpu.shape[0]

        for b in range(B):
            phi_b = phi_cpu[b]

            J = compute_jacobian_det(phi_b)
            J_norm = normalize_jacobian(J).numpy()

            # Target overlay
            try:
                img = tgt[b, 0].detach().cpu().numpy()
            except:
                img = None

            save_name = f"jacobian_overlay_{case_name}_b{b}.png"

            plt.figure(figsize=(6,6))
            if img is not None:
                plt.imshow(img, cmap="gray")
                plt.imshow(J_norm, cmap="jet", alpha=0.35)
            else:
                plt.imshow(J_norm, cmap="jet")

            plt.colorbar(label="Jacobian determinant")
            plt.title(f"Jacobian Field (b={b})")
            plt.axis("off")
            plt.savefig(os.path.join("photo_jac", save_name), dpi=300, bbox_inches="tight")
            plt.close()

            print(f"[INFO] Saved {save_name}")

        return phi_mean, w_src
    
    def get_all_C_layers(self):
            """
            自动收集模型中所有带 get/set_C_params() 的 C 层
            """
            C_layers = []
            for module in self.modules():
                if hasattr(module, "get_C_params") and hasattr(module, "set_C_params"):
                    C_layers.append(module)
            return C_layers
        
    def test_BNN(self, src, tgt, N=5, sampling_std_scale=0.05, device=None, verbose=True,visualize_uncertainty=False, uncertainty_alpha=0.3, save_uncertainty_dir='uncertainty_BNN',case_no=None):
        """
        Bayesian inference version (no SVGD updates).
        Produces prediction by averaging multiple sampled particles.
        Matching logic with test_with_svgd baseline.

        Returns:
            phi_mean: 平均形变场 (Bayesian ensemble estimate)
            results: uncertainty metrics (ECE, MCE, NLPD, variance, distance)
            stats: parameter/embedding diversity
        """
        from torch.func import functional_call as func_call
        import numpy as np
        import gc

        if device is None:
            device = src.device

        if verbose:
            print("\n" + "="*80)
            print("🎲 test_BNN: Pure Bayesian Sampling + Calibration")
            print("="*80)

        # ------------------- 1) Locate C weight parameters -------------------
        dt_mu_names, dt_sigma_names = [], []
        for name, param in self.encoder.named_parameters():
            if ".ssm.C.weight_mu" in name:
                dt_mu_names.append(name)
                dt_sigma_names.append(name.replace("weight_mu", "weight_log_sigma"))
            
            # ---- dt-BNN ----
            if ".ssm.dt_proj.weight_mu" in name:
                dt_mu_names.append(name)
                dt_sigma_names.append(name.replace("weight_mu", "weight_log_sigma"))

            if ".ssm.dt_proj.bias_mu" in name:
                dt_mu_names.append(name)
                dt_sigma_names.append(name.replace("bias_mu", "bias_log_sigma"))

        dt_mu_names.sort()
        dt_sigma_names.sort()
        params = dict(self.encoder.named_parameters())

        # ------------------- 2) Sample N Bayesian particles -------------------
        particles = []
        for _ in range(N):
            p = {}
            for mu_name, sigma_name in zip(dt_mu_names, dt_sigma_names):
                mu = params[mu_name].detach()
                sigma = torch.exp(params[sigma_name].detach())

                eps = torch.randn_like(mu)
                w = mu + sampling_std_scale * sigma * eps
                p[mu_name] = torch.clamp(w, -5, 5).to(device)
            particles.append(p)

        def flatten(p): return torch.cat([p[n].reshape(-1) for n in dt_mu_names])

        # ------------------- 3) Forward prediction for each particle -------------------
        # mamba_s1_feats = []
        # mamba_d1_feats = []

        # def hook_mamba_s1(module, input, output):
        #     # output: [B, T, C]
        #     mamba_s1_feats.append(output.detach().cpu())

        # def hook_mamba_d1(module, input, output):
        #     mamba_d1_feats.append(output.detach().cpu())

        # h_s1 = self.encoder.mamba_s1.register_forward_hook(hook_mamba_s1)
        # h_d1 = self.encoder.mamba_d1.register_forward_hook(hook_mamba_d1)
            
        phi_samples = []
        warped_samples = []
        mse_list = []
        alpha_list = []  # 新增
        coverage_levels =  [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99] #[0.5, 0.682, 0.90, 0.95, 0.99]
        all_z_scores = []

        self.encoder.eval()

        with torch.no_grad():
            for i, p in enumerate(particles):
                mapping = {n: p[n] for n in dt_mu_names}

                # encoder forward
                pqs, pqd = func_call(self.encoder, mapping, (src, tgt))

                # sample latent variables
                # salpha = self.encoder.qsalpha.sample_z(*pqs)
                # dalpha = self.encoder.qdalpha.sample_z(*pqd)
                salpha = pqs[0]
                dalpha = pqd[0]

                salpha = torch.flatten(salpha, start_dim=2).permute(0,2,1)
                dalpha = torch.flatten(dalpha, start_dim=2).permute(0,2,1)
                alpha = torch.cat((salpha, dalpha), dim=1)
                alpha_list.append(alpha.detach().cpu())
                
                phi = self.decoder(alpha)
                warped = self.transformer(src, phi)

                phi_samples.append(phi.cpu())
                warped_samples.append(warped.cpu())

                mse = ((warped - tgt)**2).mean().item()
                mse_list.append(mse)

                if verbose:
                    print(f"   Sample {i+1}/{N} MSE={mse:.6f}")

        # remove hooks
        # h_s1.remove()
        # h_d1.remove()
        
        # mamba_s1_stack = torch.stack(mamba_s1_feats, dim=0)
        # mamba_d1_stack = torch.stack(mamba_d1_feats, dim=0)

        # # ensemble mean over particles
        # mamba_s1_mean = mamba_s1_stack.mean(dim=0)  # [B,T1,C1]
        # mamba_d1_mean = mamba_d1_stack.mean(dim=0)  # [B,T2,C2]

        # # token pooling
        # mamba_s1_feat = mamba_s1_mean.mean(dim=1)  # [B,C1]
        # mamba_d1_feat = mamba_d1_mean.mean(dim=1)  # [B,C2]

        # feature_vectors = torch.cat(
        #     [mamba_s1_feat, mamba_d1_feat], dim=1
        # ).numpy()  
            
        warped_stack = torch.stack(warped_samples, dim=0).to(device) # [N,B,C,H,W]

        # ------------------- 4) Bayesian averaging -------------------
        phi_mean = torch.mean(torch.stack(phi_samples, dim=0), dim=0).to(device)
        pred_mean = warped_stack.mean(dim=0).to(device)

        # ------------------- 5) Uncertainty decomposition -------------------
        epistemic_var = warped_stack.var(dim=0).to(device)

        sigma_est = np.sqrt(np.mean(mse_list))
        total_var = epistemic_var + sigma_est**2
        total_std = torch.sqrt(torch.clamp(total_var, min=1e-6))

        # ------------------- 6) NLPD -------------------
        nlpd_list = []
        for mse in mse_list:
            log_p = -mse/(2*sigma_est**2) - 0.5*np.log(2*np.pi*sigma_est**2)
            nlpd_list.append(-log_p)

        nlpd_mean = float(np.mean(nlpd_list))

        # ------------------- 7) ECE Calibration (same as SVGD) -------------------
        z = ((tgt - pred_mean) / total_std).flatten().cpu().numpy()
        observed = []
        errors = []

        for c in coverage_levels:
            z_critical = float(torch.erfinv(torch.tensor(c)) * np.sqrt(2))
            obs = np.mean(np.abs(z) <= z_critical)
            observed.append(obs)
            errors.append(abs(obs - c))

        ece = float(np.mean(errors))
        mce = float(np.max(errors))

        pred_var_map = warped_stack.var(dim=0)                 # [B, C, H, W]
        sample_uncertainty = pred_var_map.mean(dim=(1,2,3))    # [B]
        sample_error = []
        B = pred_mean.shape[0]

        for b in range(B):
            err_b = self.similarity_loss(
                pred_mean[b:b+1],
                tgt[b:b+1]
            ).mean()
            sample_error.append(err_b.item())

        sample_error = np.array(sample_error)  # (B,)
        calibration_results = {
            "uncertainty": sample_uncertainty.detach().cpu().numpy(),  # (B,)
            "error": sample_error,                                     # (B,)
        }
        # ------------------- 8) Diversity metrics -------------------
        theta = torch.stack([flatten(p) for p in particles])   # [N, D]
        theta_cpu = theta.detach().cpu()

        # 两两欧氏距离
        pairwise_distances = []
        for i in range(N):
            for j in range(i + 1, N):
                pairwise_distances.append(
                    torch.norm(theta_cpu[i] - theta_cpu[j], p=2).item()
                )

        if len(pairwise_distances) > 0:
            pw = np.array(pairwise_distances)

            # print("\n[SVGD] Pairwise particle distance statistics (Five-number summary):")
            # print(f"  Min      : {pw.min():.6e}")
            # print(f"  Q1 (25%) : {np.percentile(pw, 25):.6e}")
            # print(f"  Median   : {np.percentile(pw, 50):.6e}")
            # print(f"  Q3 (75%) : {np.percentile(pw, 75):.6e}")
            # print(f"  Max      : {pw.max():.6e}")

            pairwise_mean = float(pw.mean())
        else:
            pairwise_mean = 0.0

        # 为了保持 results 不变，这里 particle_variance 仍然给一个标量（可保留或置 0）
        particle_variance = 0.0

        # ------------------- 9) Return -------------------
        results = {
            "nlpd_mean": nlpd_mean,
            "ece": ece,
            "particle_variance": particle_variance,
            "pairwise_distance": pairwise_mean,
            **calibration_results
        }

        alpha_all = torch.stack(alpha_list, dim=0)  # 对采样维度（dim=0）求平均 → [B, N, D]
        alpha_mean = alpha_all.mean(dim=0)
        alpha_vectors = alpha_mean.flatten(start_dim=1)  # 展平每个样本 → [B, N*D]
        
        
        def flatten_particle(p_dict):
            return torch.cat([p_dict[name].reshape(-1) for name in dt_mu_names])
      
        # T-sne
        first_particle = particles[0]
        embedding = flatten_particle(first_particle)
        p_BNN = embedding.unsqueeze(0).repeat(src.shape[0], 1)
        # print("p_BNN:",p_BNN.shape)

        cb_BNN = {
            "confidence": coverage_levels,     # [0.5, 0.682, 0.90, ...]
            "observed": observed,              # 模型实际覆盖比例
            "ece": ece,                        # 标记文本
        }
        
        phi_tensor = torch.stack(phi_samples)
        phi_variance = torch.var(phi_tensor, dim=0)
        for i in range(phi_variance.shape[0]):
            sample_var_mean = torch.mean(phi_variance[i])  # 计算单样本方差的均值
            self.sample_variances.append(sample_var_mean.item())  # 存储标量值
        self.test_counter += phi_variance.shape[0]
        
        # =================== Uncertainty Visualization ===================
        if visualize_uncertainty:
            import matplotlib.pyplot as plt
            import os

            # phi_variance: [B, C, H, W]
            uncertainty_map = phi_variance.mean(dim=1)  # [B, H, W]

            src_cpu = src.detach().cpu()
            unc_cpu = uncertainty_map.detach().cpu()

            if save_uncertainty_dir is not None:
                os.makedirs(save_uncertainty_dir, exist_ok=True)

            B = src_cpu.shape[0]

            for b in range(B):
                img = src_cpu[b, 0]      # 假设单通道图像 [H,W]
                unc = unc_cpu[b]

                # 归一化，避免极端值毁图
                unc_norm = (unc - unc.min()) / (unc.max() - unc.min() + 1e-8)

                plt.figure(figsize=(6, 6))
                plt.imshow(img, cmap="gray")
                plt.imshow(
                    unc_norm,
                    cmap="jet",
                    alpha=uncertainty_alpha
                )
                plt.colorbar(fraction=0.046, pad=0.04, label="Deformation uncertainty")

                plt.title(f"BNN Deformation Uncertainty (sample {b})")
                plt.axis("off")

                if save_uncertainty_dir is not None:
                    fname = os.path.join(
                        save_uncertainty_dir,
                        f"uncertainty_bnn_sample{case_no}_{b}.png"
                    )
                    plt.savefig(fname, dpi=300, bbox_inches="tight")
                    plt.close()
                else:
                    plt.show()
        
        return phi_mean#, results, p_BNN, cb_BNN, alpha_vectors

    def reset_var(self):
        """获取所有测试样本的平均方差（标量值）"""
        self.sample_variances = []
        self.test_counter = 0
    
    def get_average_variance(self):
        """获取所有测试样本的平均方差（标量值）"""
        if not self.sample_variances:
            raise ValueError("No test data has been recorded yet.")
        return sum(self.sample_variances) / len(self.sample_variances)

    
    def objective(self, src, tgt, sample=1):
        # ----------------------------------
        # Monte Carlo forward
        # ----------------------------------
        # flow: [S, B, ...]
        # src_s: [S, B, C, H, W]
        # pqsalpha, pqdalpha: [S, B, C, H, W, param]
        
        # print("pqsalpha形状：", [item.cpu().shape if isinstance(item, torch.Tensor) else type(item) for item in pqsalpha])
        if sample ==1:
            flow, src_s, (pqsalpha, pqdalpha)= self(src, tgt, sample)
            # ---------------- alpha KL ----------------
            sigmas = torch.flatten(pqsalpha[1], start_dim=2).permute(0, 2, 1)
            sigmad = torch.flatten(pqdalpha[1], start_dim=2).permute(0, 2, 1)
            sigma = torch.cat((sigmas, sigmad), dim=1)

            mus = torch.flatten(pqsalpha[0], start_dim=2).permute(0, 2, 1)
            mud = torch.flatten(pqdalpha[0], start_dim=2).permute(0, 2, 1)
            mu = torch.cat((mus, mud), dim=1)

            similarity_loss = self.similarity_loss(src_s, tgt)

            sigma_term = torch.sum(torch.exp(sigma) - sigma, dim=[1, 2])
            smooth_term = self.bending_energy(mu)
            KL_loss = sigma_term * 0.5 + smooth_term

            # ---------------- Bayesian conv KL ----------------
            self.similarity_factor = 147000
            weight_klconv = 5e-3 # 5e-4 1e-2

            bkl_loss = CustomKLCalculator(
                reduction='sum',
                compensation_mode='ratio'
            )
            bkl_loss.set_reference_model(self)
            kl_conv = bkl_loss(self)

            # ---------------- total loss ----------------
            total_loss = (
                similarity_loss
                + KL_loss / self.similarity_factor
                # + kl_conv * weight_klconv
            )

            return {
                'loss': total_loss,
                'similarity_loss': similarity_loss,
                'KL_loss': KL_loss,
                'KL_conv(weight)': kl_conv * weight_klconv,
            } 
            
        flow, src_s, (pqsalpha, pqdalpha), mamba_snr = self(src, tgt, sample)

        # ---------------- alpha KL ----------------
        sigmas = torch.flatten(pqsalpha[1], start_dim=2).permute(0, 2, 1)
        sigmad = torch.flatten(pqdalpha[1], start_dim=2).permute(0, 2, 1)
        sigma = torch.cat((sigmas, sigmad), dim=1)

        mus = torch.flatten(pqsalpha[0], start_dim=2).permute(0, 2, 1)
        mud = torch.flatten(pqdalpha[0], start_dim=2).permute(0, 2, 1)
        mu = torch.cat((mus, mud), dim=1)

        similarity_loss = self.similarity_loss(src_s, tgt)

        sigma_term = torch.sum(torch.exp(sigma) - sigma, dim=[1, 2])
        smooth_term = self.bending_energy(mu)
        KL_loss = sigma_term * 0.5 + smooth_term

        # ---------------- Bayesian conv KL ----------------
        self.similarity_factor = 147000
        weight_klconv = 5e-4 # 5e-3

        bkl_loss = CustomKLCalculator(
            reduction='sum',
            compensation_mode='ratio'
        )
        bkl_loss.set_reference_model(self)
        kl_conv = bkl_loss(self)

        # ---------------- Mamba SNR loss ----------------
        mamba_snr_loss = -torch.log(mamba_snr)
        weight_mamba_snr = 1e-1   # 1e-2

        # ---------------- total loss ----------------
        total_loss = (
            similarity_loss
            + KL_loss / self.similarity_factor
            + kl_conv * weight_klconv
            + mamba_snr_loss * weight_mamba_snr
        )

        return {
            'loss': total_loss,
            'similarity_loss': similarity_loss,
            'KL_loss': KL_loss,
            'KL_conv(weight)': kl_conv * weight_klconv,
            'mamba_snr_loss': mamba_snr_loss * weight_mamba_snr,
        }
        # ==========================================训练过程多次采样=============================================
        # flow, src_s, (pqsalpha, pqdalpha), m_Var = self(src, tgt, sample)
        # # ----------------------------------
        # # 1. similarity loss (MC expectation)
        # # ----------------------------------
        # # E_s [ L_sim( T(x, φ_s), y ) ]
        # similarity_loss = 0.0
        # for s in range(sample):
        #     similarity_loss = similarity_loss + self.similarity_loss(src_s[s], tgt)
        # similarity_loss = similarity_loss / sample

        # # ----------------------------------
        # # 2. alpha distribution KL (MC mean)
        # # ----------------------------------
        # pqs_mu, pqs_logvar = pqsalpha
        # pqd_mu, pqd_logvar = pqdalpha
        # KL_loss = 0.0
        # for s in range(sample):
        #     # ---------------- sparse ----------------
        #     sigmas = torch.flatten(pqs_logvar[s], start_dim=2).permute(0, 2, 1)
        #     mus    = torch.flatten(pqs_mu[s],     start_dim=2).permute(0, 2, 1)

        #     # ---------------- dense -----------------
        #     sigmad = torch.flatten(pqd_logvar[s], start_dim=2).permute(0, 2, 1)
        #     mud    = torch.flatten(pqd_mu[s],     start_dim=2).permute(0, 2, 1)

        #     # ---------------- combine ----------------
        #     sigma = torch.cat((sigmas, sigmad), dim=1)  # [B, N, 2]
        #     mu    = torch.cat((mus, mud), dim=1)        # [B, N, 2]

        #     # ---------------- KL terms ----------------
        #     sigma_term = torch.sum(torch.exp(sigma) - sigma, dim=[1, 2])
        #     smooth_term = self.bending_energy(mu)

        #     KL_loss = KL_loss + (0.5 * sigma_term + smooth_term)

        # # Monte Carlo expectation
        # KL_loss = KL_loss / sample

        # # ----------------------------------
        # # 3. deformation SNR loss
        # # ----------------------------------
        # # SNR(phi) = mean(phi)^2 / var(phi)
        # phi_mean = torch.mean(flow, dim=0)                 # [B, C, H, W]
        # phi_var  = torch.var(flow, dim=0, unbiased=False)  # [B, C, H, W]

        # # ||E[phi]||
        # mean_norm = torch.sqrt(torch.sum(phi_mean ** 2, dim=1, keepdim=True))  # [B,1,H,W]

        # # sum Var
        # var_sum = torch.sum(phi_var, dim=1, keepdim=True)  # [B,1,H,W]

        # snr = mean_norm / (var_sum + 1.5)
        # log_snr = torch.log(snr + 1e-6)
        
        # snr_loss = -torch.mean(log_snr)
        
        # # U_phi = phi_var.mean(dim=[1,2,3]).mean() 
        # # self._phi_var_buffer.append(m_Var)
        # # self._mamba_var_buffer.append(U_phi)
        # # self._phi_var_epoch.append(U_phi.detach())
        # # self._mamba_var_epoch.append(m_Var.detach())
        
        # # ----------------------------------
        # # 4. Bayesian conv KL (model-level)
        # # ----------------------------------
        # weight_klconv = 1e-4
        # weight_snr = 5e-2
        # bkl_loss = CustomKLCalculator(
        #     reduction='sum',
        #     compensation_mode='ratio'
        # )
        # bkl_loss.set_reference_model(self)
        # kl_conv = bkl_loss(self)

        # # ----------------------------------
        # # 5. total loss
        # # ----------------------------------
        # self.similarity_factor = 147000

        # total_loss = (
        #     similarity_loss
        #     + KL_loss / self.similarity_factor
        #     + kl_conv * weight_klconv
        #     + snr_loss * weight_snr
        # )

        # return {
        #     'loss': total_loss,
        #     'similarity_loss': similarity_loss,
        #     'KL_loss': KL_loss / self.similarity_factor,
        #     'KL_conv(weight)': kl_conv * weight_klconv,
        #     'snr_loss': snr_loss * weight_snr
        # }
    
    def compute_mamba_phi_variance_correlation(self, clear_buffer=True):
        """
        Compute Pearson correlation between deformation variance
        and Mamba epistemic variance.
        """
        if len(self._phi_var_buffer) == 0:
            return None

        # concat over iterations
        phi_var_all = torch.cat(self._phi_var_buffer, dim=0)    # [N, HW]
        mamba_var_all = torch.cat(self._mamba_var_buffer, dim=0)  # [N, HW]

        # flatten all pixels
        phi_flat = phi_var_all.reshape(-1)
        mamba_flat = mamba_var_all.reshape(-1)

        # remove invalid
        mask = torch.isfinite(phi_flat) & torch.isfinite(mamba_flat)
        phi_flat = phi_flat[mask]
        mamba_flat = mamba_flat[mask]

        # Pearson correlation
        phi_mean = phi_flat.mean()
        mamba_mean = mamba_flat.mean()

        cov = torch.mean((phi_flat - phi_mean) * (mamba_flat - mamba_mean))
        std_phi = torch.std(phi_flat)
        std_mamba = torch.std(mamba_flat)

        corr = cov / (std_phi * std_mamba + 1e-8)

        if clear_buffer:
            self._phi_var_buffer.clear()
            self._mamba_var_buffer.clear()

        return corr.item()
     
    def test_with_svgd(self, src, tgt, N=5, steps=20, lr=0.1, 
                    sampling_std_scale=0.05, device=None, verbose=True, 
                    visualize_uncertainty=False, uncertainty_alpha=0.3, save_uncertainty_dir='uncertainty_SVGD', case_no=None):
        """
        Args:
            src, tgt: 测试图像对 [B, C, H, W]
            N: 粒子数量
            steps: SVGD迭代步数
            lr: 学习率
            sampling_std_scale: BNN采样缩放因子
            device: 计算设备
            verbose: 是否打印调试信息 (默认True)
        
        Returns:
            phi_best: 最优变形场（不是平均）
        """
        from torch.func import functional_call as func_call
        import math
        import numpy as np
        import gc
        
        if device is None:
            device = src.device
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"🔬 SVGD (Adaptive Bandwidth, No Jacobian Constraint)")
            print(f"{'='*80}")
            print(f"📋 Configuration:")
            print(f"   Particles (N): {N}")
            print(f"   SVGD steps: {steps}")
            print(f"   Learning rate: {lr}")
            print(f"   Sampling std scale: {sampling_std_scale}")
        
        # ==================== 1️⃣ 收集C层BNN参数 ====================
        dt_mu_names = []
        dt_sigma_names = []
        for name, param in self.encoder.named_parameters():
            if '.ssm.C.weight_mu' in name:
                dt_mu_names.append(name)
                sigma_name = name.replace('weight_mu', 'weight_log_sigma')
                dt_sigma_names.append(sigma_name)
        
        if len(dt_mu_names) == 0:
            raise RuntimeError("❌ No C parameters found!")
        
        dt_mu_names.sort()
        dt_sigma_names.sort()
        all_params = dict(self.encoder.named_parameters())
        
        if verbose:
            print(f"\n📊 Found {len(dt_mu_names)} C-matrix BNN parameters")
        
        # ==================== 2️⃣ 从BNN采样初始化粒子 ====================
        if verbose:
            print(f"\n🎲 Sampling {N} particles from BNN posterior...")
        
        particles = []
        for i in range(N):
            particle = {}
            for mu_name, sigma_name in zip(dt_mu_names, dt_sigma_names):
                mu = all_params[mu_name].detach()
                log_sigma = all_params[sigma_name].detach()
                sigma = torch.exp(log_sigma)
                
                # BNN采样：W = μ + α·σ·ε
                scaled_sigma = sigma * sampling_std_scale
                epsilon = torch.randn_like(mu)
                sampled_weight = mu + scaled_sigma * epsilon
                
                # 裁剪防止极端值
                sampled_weight = torch.clamp(sampled_weight, -5.0, 5.0)
                particle[mu_name] = sampled_weight.to(device).requires_grad_(True)
            particles.append(particle)

        particles_init = []
        for p in particles:
            p_copy = {}
            for name in dt_mu_names:
                p_copy[name] = p[name].detach().clone()
            particles_init.append(p_copy)
        
        # 辅助函数
        def flatten_particle(p_dict):
            return torch.cat([p_dict[name].reshape(-1) for name in dt_mu_names])
        
        pr_SVGD = torch.stack(
            [flatten_particle(p).detach().cpu() for p in particles_init],
            dim=0
        ) # 初始粒子

        # 检查初始分布
        if verbose:
            theta_init = torch.stack([flatten_particle(p) for p in particles])
            diversity_init = theta_init.std(dim=0).mean().item()
            print(f"\n📊 Initial particle statistics:")
            print(f"   Diversity: {diversity_init:.6e}")
            if diversity_init > 0.5:
                print(f"   ⚠️  High diversity! May be unstable.")
            elif diversity_init < 1e-4:
                print(f"   ⚠️  Very low diversity!")
            else:
                print(f"   ✅ Diversity in reasonable range")
            del theta_init
        
        torch.cuda.empty_cache()
        gc.collect()
        
        # ==================== Baseline评估 ====================
        if verbose:
            print(f"\n{'='*80}")
            print(f"📊 Baseline Evaluation (Before SVGD)")
            print(f"{'='*80}")
        
            baseline_scores = []
            self.encoder.eval()
            with torch.no_grad():
                for i, particle in enumerate(particles):
                    param_mapping = {name: particle[name] for name in dt_mu_names}
                    pqsalpha, pqdalpha = func_call(self.encoder, param_mapping, (src, tgt))
                    
                    salpha = pqsalpha[0]
                    dalpha = pqdalpha[0]
                    salpha = torch.flatten(salpha, start_dim=2).permute(0, 2, 1)
                    dalpha = torch.flatten(dalpha, start_dim=2).permute(0, 2, 1)
                    alpha = torch.cat((salpha, dalpha), 1)
                    phi = self.decoder(alpha)
                    warped = self.transformer(src, phi)
                    score = self.similarity_loss(warped, tgt).mean().item()
                    baseline_scores.append(score)
                    del pqsalpha, pqdalpha, salpha, dalpha, alpha, phi, warped
            
            self.encoder.train()
            baseline_best = min(baseline_scores)
            
            print(f"\nBaseline (no SVGD) sample scores:")
            for i, s in enumerate(baseline_scores):
                marker = "🏆" if s == baseline_best else "  "
                print(f"{marker} Sample {i}: {s:.6f}")
            print(f"\nBaseline best: {baseline_best:.6f}")
            print(f"{'='*80}\n")
        
        # ==================== 3️⃣ SVGD主循环 ====================
        if verbose:
            print(f"\n{'='*80}")
            print(f"🔄 SVGD Optimization")
            print(f"{'='*80}")
        
        log_likelihoods_init = None
        
        for step in range(steps):
            log_joints = []
            log_likelihoods = []
            log_priors = []
            gradients = []
            
            # 对每个粒子计算梯度
            for idx, particle in enumerate(particles):
                param_list = [particle[name] for name in dt_mu_names]
                param_mapping = {name: particle[name] for name in dt_mu_names}
                
                if idx > 0 and idx % 3 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
                
                try:
                    with torch.enable_grad():
                        # Forward pass
                        pqsalpha, pqdalpha = func_call(
                            self.encoder, param_mapping, (src, tgt)
                        )

                        # ---- 采样 alpha ----
                        salpha = self.encoder.qsalpha.sample_z(*pqsalpha)
                        salpha = torch.flatten(salpha, start_dim=2).permute(0, 2, 1)
                        dalpha = self.encoder.qdalpha.sample_z(*pqdalpha)
                        dalpha = torch.flatten(dalpha, start_dim=2).permute(0, 2, 1)
                        alpha = torch.cat((salpha, dalpha), 1)

                        # ---- 解码形变场 ----
                        phi = self.decoder(alpha)
                        warped_src = self.transformer(src, phi)

                        # ======================================================
                        #                Jacobian-based Weighting
                        # ======================================================

                        # phi: deformation field [B,2,H,W]
                        dx = phi[:, 0:1, :, :]
                        dy = phi[:, 1:2, :, :]

                        # ---- 1) Compute finite difference Jacobian ----
                        dx_dx = F.pad(dx[:, :, :, 1:] - dx[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
                        dy_dx = F.pad(dy[:, :, :, 1:] - dy[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
                        dx_dy = F.pad(dx[:, :, 1:, :] - dx[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")
                        dy_dy = F.pad(dy[:, :, 1:, :] - dy[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")

                        J = (1 + dx_dx) * (1 + dy_dy) - dx_dy * dy_dx   # [B,1,H,W]

                        # ---- 2) Compute non-linear Jacobian sensitivity weighting ----
                        J_min = J.amin(dim=[2,3], keepdim=True)
                        J_max = J.amax(dim=[2,3], keepdim=True)
                        J_norm = (J - J_min) / (J_max - J_min + 1e-6)

                        # nonlinear boosting
                        gamma = 2.2      # 小批次下能立即拉开差异
                        weight_map = torch.exp( (J_norm - 0.5) * gamma )
                        weight_map = torch.clamp(weight_map, 0.5, 6.0)

                        # keep loss scale stable
                        # weight_map = weight_map / (weight_map.mean(dim=[2,3], keepdim=True) + 1e-6)

                        # optional clamp to avoid extreme explosion
                        # weight_map = torch.clamp(weight_map, 1e-3, 5.0)
                                                
                        # ======================= 🔍 调试: 保存 weight map =======================
                        draw = False
                        if draw:
                            import os
                            import matplotlib.pyplot as plt
                            os.makedirs("debug_weights", exist_ok=True)

                            # 只看batch第一张
                            w = weight_map[0,0].detach().cpu().numpy()

                            # ---- 保存heatmap ----
                            plt.figure(figsize=(6,6))
                            plt.imshow(w, cmap="jet")
                            plt.colorbar()
                            plt.title(f"Weight Map step={step if 'step' in locals() else 'X'}")
                            plt.savefig(f"./debug_weights/weightmap_step{step if 'step' in locals() else 'X'}.png",
                                        dpi=300, bbox_inches="tight")
                            plt.close()

                            # ---- 保存直方图 ----
                            flat = w.flatten()
                            plt.figure(figsize=(6,4))
                            plt.hist(flat, bins=60)
                            plt.title(f"Weight Histogram step={step if 'step' in locals() else 'X'}")
                            plt.savefig(f"./debug_weights/hist_step{step if 'step' in locals() else 'X'}.png",
                                        dpi=300, bbox_inches="tight")
                            plt.close()

                            # ---- 保存统计指标 ----
                            # Gini计算
                            def gini_tensor(x):
                                x = torch.sort(torch.tensor(x))[0]
                                n = x.numel()
                                idx = torch.arange(1, n+1)
                                return (2 * torch.sum(idx * x) / (n * torch.sum(x))) - (n + 1) / n

                            stats = {
                                "mean": float(flat.mean()),
                                "std": float(flat.std()),
                                "min": float(flat.min()),
                                "max": float(flat.max()),
                                "gini": float(gini_tensor(flat)),
                            }

                            with open(f"./debug_weights/stats_step{step if 'step' in locals() else 'X'}.txt","w") as f:
                                for k,v in stats.items():
                                    f.write(f"{k}: {v:.6f}\n")

                            print(f"[DEBUG] Saved weight debug → debug_weights/ (step={step if 'step' in locals() else 'X'})")
                        # =====================================================================
                        
                        # ======================================================
                        #                Similarity + Weighting
                        # ======================================================

                        # similarity: pixelwise L2
                        sim_map = ((warped_src - tgt) ** 2).mean(dim=1, keepdim=True)  # [B,1,H,W]
                        weighted_sim = (sim_map * weight_map).mean(dim=[1,2,3])        # [B]

                        # ======================================================
                        #                   Bending regularization
                        # ======================================================
                        mus = torch.flatten(pqsalpha[0], start_dim=2).permute(0,2,1)
                        mud = torch.flatten(pqdalpha[0], start_dim=2).permute(0,2,1)
                        mu = torch.cat((mus, mud), 1)

                        bend = self.bending_energy(mu) / getattr(self, "similarity_factor", 1.0)
                        bend_vals = bend.mean(dim=list(range(1, bend.dim()))) if bend.dim()>1 else bend

                        # ======================================================
                        #                       Total Loss
                        # ======================================================
                        
                        loss = (weighted_sim + bend_vals).mean() * 1000
                        log_likelihood = -loss
                        
                        # Log-prior（Log-q）
                        log_prior = 0.0
                        for mu_name in dt_mu_names:
                            mu = all_params[mu_name]
                            log_sigma = all_params[mu_name.replace('weight_mu','weight_log_sigma')]
                            sigma = torch.exp(log_sigma).to(device)
                            sigma = torch.clamp(sigma, min=1e-6)
                            w = particle[mu_name]
                            log_prior += -0.5 * (((w - mu) / sigma) ** 2).sum()
                            log_prior += -torch.log(sigma).sum()
                        
                        # Log-posterior
                        weight_log_prior = 0.00001
                        log_joint = log_likelihood + log_prior * weight_log_prior
                        
                        # 计算梯度
                        grads = torch.autograd.grad(
                            log_joint, param_list, 
                            retain_graph=False, create_graph=False
                        )
                        grads = [g if g is not None else torch.zeros_like(p) 
                                for g, p in zip(grads, param_list)]
                        grad_flat = torch.cat([g.reshape(-1) for g in grads])
                        
                        # 梯度裁剪
                        grad_norm = grad_flat.norm()
                        if grad_norm > 100.0:
                            grad_flat = grad_flat * (100.0 / grad_norm)
                        
                        gradients.append(grad_flat.detach().clone())
                        log_joints.append(log_joint.detach().item())
                        log_likelihoods.append(log_likelihood.detach().item())
                        log_priors.append(log_prior.detach().item())

                        del pqsalpha, pqdalpha, salpha, dalpha, alpha
                        del phi, warped_src, mus, mud, mu, bend
                        del loss, log_likelihood, log_prior, log_joint, grads, grad_flat
                        
                except Exception as e:
                    if verbose:
                        print(f"   ⚠️  Particle {idx} failed: {e}")
                    gradients.append(torch.zeros(flatten_particle(particle).shape, device=device))
                    log_joints.append(float('-inf'))
                    log_likelihoods.append(float('-inf'))
                    log_priors.append(0.0)
            
            torch.cuda.empty_cache()
            gc.collect()
            
            # 检查是否所有粒子都失败
            if all(lj == float('-inf') for lj in log_joints):
                if verbose:
                    print(f"\n❌ All particles failed at step {step+1}!")
                break
            
            # ==================== 4️⃣ SVGD更新（自适应带宽）====================
            grads_stack = torch.stack(gradients)  # [N, D]
            theta = torch.stack([flatten_particle(p) for p in particles])  # [N, D]
            
            del gradients
            # # 🔥 自适应带宽（median heuristic）
                        
            # ------------------ pSVGD: 投影到低维 -----------------
            proj_dim = 5   # 低维投影维度，可调：64 / 128 / 256 均可
            # Stack particles into matrix [N, D]
            theta_matrix = torch.stack([flatten_particle(p) for p in particles]).detach()  # [N, D]

            # Center the data
            theta_centered = theta_matrix - theta_matrix.mean(dim=0, keepdim=True)

            # Perform PCA via SVD (efficient since N << D)
            U, S, Vh = torch.linalg.svd(theta_centered, full_matrices=False)
    
            # Select top proj_dim principal directions
            proj_k = min(proj_dim, Vh.size(0))

            A = Vh[:proj_k, :].clone().to(device)

            # Normalize each row (optional but improves numerical conditioning)
            A = A / (A.norm(dim=1, keepdim=True) + 1e-12)
            
            # z = A θ    (A 是 [M, D], M<<D)
            z = theta @ A.t()     # [N, M]

            # ---------- 计算低维空间的距离 ----------
            sq_dists = torch.cdist(z, z, p=2) ** 2          # [N, N]

            # ---------- 自适应带宽 ----------
            if (sq_dists > 0).any():
                median_sq = torch.median(sq_dists[sq_dists > 0])
                h = median_sq #/ (2.0 * math.log(N + 1.0) + 1e-8)
                h = max(h.item(), 1e-6)
            else:
                h = 1.0

            K = torch.exp(-sq_dists / (2.0 * h + 1e-8))   # [N, N]
            # print("K:",K)
            # ---------- 低维核梯度 grad_Kz ----------
            # diff_z[i,j,:] = z_i - z_j  in R^M
            diff_z = z.unsqueeze(1) - z.unsqueeze(0)                  # [N, N, M]
            grad_K_z = -(diff_z * K.unsqueeze(-1)) / (h + 1e-8)       # [N, N, M]

            # ---------- 把低维梯度拉回高维 ----------
            # ∂k/∂θ = A^T ∂k/∂z
            # high-dim repulsive term:  (N,N,M) @ (M,D) → (N,N,D)
            grad_K = grad_K_z @ A                                    # [N, N, D]
                        
            # ================================================================================
            
            # SVGD更新方向
            attract_term = K @ grads_stack  # [N, D]
            repulse_term = grad_K.sum(dim=0)  # [N, D]
            phi_svgd = (attract_term + repulse_term) / float(N)  # [N, D]

            # ================================================================================
            
            # 应用更新
            for i in range(N):
                update_flat = phi_svgd[i]
                offset = 0
                for name in dt_mu_names:
                    param_tensor = particles[i][name]
                    numel = param_tensor.numel()
                    update_chunk = update_flat[offset:offset + numel].view_as(param_tensor)
                    
                    # 梯度上升
                    param_tensor.data.add_(update_chunk, alpha=lr)
                    
                    # 更新后裁剪
                    param_tensor.data.clamp_(-5.0, 5.0)
                    offset += numel
            
            del grads_stack, theta, K, grad_K #sq_dists, diff
            #del phi_svgd
            del attract_term, repulse_term, phi_svgd
            torch.cuda.empty_cache()
            gc.collect()
            
            # ==================== 5️⃣ 监控 ====================
            if verbose and ((step + 1) % max(1, steps // 5) == 0 or step == 0 or step == steps - 1):
                theta_current = torch.stack([flatten_particle(p) for p in particles])
                diversity = theta_current.std(dim=0).mean().item()
                del theta_current
                
                mean_log_joint = np.mean(log_joints) 
                mean_log_likelihood = np.mean(log_likelihoods)
                mean_log_prior = np.mean(log_priors) * weight_log_prior
                
                print(f"\n📈 Step {step+1}/{steps}")
                print(f"   Log p(D,θ): {mean_log_joint:.6f}")
                print(f"   ├─ Likelihood: {mean_log_likelihood:.6f}")
                print(f"   └─ Prior: {mean_log_prior:.6f}")
                print(f"   Diversity: {diversity:.6e}")
                # print(f"   Bandwidth h: {h:.6e}")
                
                if step > 0 and log_likelihoods_init is not None:
                    likelihood_improvement = mean_log_likelihood - log_likelihoods_init
                    print(f"   Likelihood Δ: {likelihood_improvement:+.6f}")
            
            # 保存初始likelihood用于对比
            if step == 0:
                log_likelihoods_init = np.mean(log_likelihoods)
            
            del log_joints, log_likelihoods, log_priors
        
        # ==================== 6️⃣ 生成样本并选择最优 ====================
        if verbose:
            print(f"\n{'='*80}")
            print(f"🎯 Generating Deformation Fields")
            print(f"{'='*80}")

        phi_samples = []
        sample_scores = []
        was_training = self.encoder.training
        self.encoder.eval()

        n_alpha_samples = 5 
        all_mse_values = []
        nlpd_per_sample = []

        # ==================== Calibration 相关 ====================
        all_z_scores = []
        coverage_levels =  [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99] #[0.5, 0.682, 0.90, 0.95, 0.99]
        alpha_list = [[] for _ in range(N)]
        best_idx_list = []
        all_uncertainties = []
        all_errors = []
        
        
        if visualize_uncertainty:
            # 每个 particle 对应一个 list，最终是 [N][B,C,H,W]
            svgd_phi_by_particle = [[] for _ in range(len(particles))]
            
        with torch.no_grad():
            for b in range(src.shape[0]):
                src_b = src[b:b+1]
                tgt_b = tgt[b:b+1]
                local_phi_samples = []
                local_scores = []
                batch_mse = []
                batch_warped_samples = []
                particle_warped_for_calib = []
                for i, particle in enumerate(particles):
                    param_mapping = {name: particle[name] for name in dt_mu_names}
                    
                    pqsalpha, pqdalpha = func_call(
                        self.encoder, param_mapping, (src_b, tgt_b)
                    )
                    
                    salpha = pqsalpha[0]
                    dalpha = pqdalpha[0]
                    # salpha = self.encoder.qsalpha.sample_z(*pqsalpha)
                    # dalpha = self.encoder.qdalpha.sample_z(*pqdalpha)
                    
                    salpha = torch.flatten(salpha, start_dim=2).permute(0, 2, 1)
                    dalpha = torch.flatten(dalpha, start_dim=2).permute(0, 2, 1)
                    alpha = torch.cat((salpha, dalpha), 1)
                    alpha_list[i].append(alpha.detach().cpu())
                    
                    phi = self.decoder(alpha)
                    warped = self.transformer(src_b, phi)
                    score = self.similarity_loss(warped, tgt_b).mean().item()
                    particle_warped_for_calib.append(warped.detach().clone())
                    
                    local_phi_samples.append(phi.detach().clone())
                    local_scores.append(score)
                    
                    if visualize_uncertainty:
                        svgd_phi_by_particle[i].append(phi.detach().clone())

                                        
                # ================= 选最优 φ =================
                best_idx = np.argmin(local_scores)
                best_idx_list.append(best_idx)
                phi_best_b = local_phi_samples[best_idx]
                phi_samples.append(phi_best_b)

                if verbose:
                    print(f"   ✅ Case {b}: best sample {best_idx} (score={local_scores[best_idx]:.6f})")

        if visualize_uncertainty:
            # 每个 particle: list[B] → tensor[B,C,H,W]
            svgd_phi_by_particle = [
                torch.cat(phi_list, dim=0)   # dim=0 是 batch
                for phi_list in svgd_phi_by_particle
            ]

            # stack over particle dimension → [N,B,C,H,W]
            svgd_phi_stack = torch.stack(svgd_phi_by_particle, dim=0).to(device)

        # ================ 画方差热图 ================
        if visualize_uncertainty:
            import matplotlib.pyplot as plt
            import os

            # 对 particle 维度求方差
            phi_variance = svgd_phi_stack.var(dim=0)   # [B,C,H,W]

            # 通道均值用于可视化
            uncertainty_map = phi_variance.mean(dim=1)  # [B,H,W]

            src_cpu = src.detach().cpu()
            unc_cpu = uncertainty_map.detach().cpu()

            if save_uncertainty_dir is not None:
                os.makedirs(save_uncertainty_dir, exist_ok=True)

            B = src_cpu.shape[0]

            for b in range(B):
                img = src_cpu[b, 0]
                unc = unc_cpu[b]

                unc_norm = (unc - unc.min()) / (unc.max() - unc.min() + 1e-8)

                plt.figure(figsize=(6, 6))
                plt.imshow(img, cmap="gray")
                plt.imshow(
                    unc_norm,
                    cmap="jet",
                    alpha=uncertainty_alpha
                )
                plt.colorbar(
                    fraction=0.046,
                    pad=0.04,
                    label="SVGD Deformation Uncertainty"
                )

                plt.title(f"SVGD Deformation Uncertainty (sample {b})")
                plt.axis("off")

                if save_uncertainty_dir is not None:
                    plt.savefig(
                        os.path.join(
                            save_uncertainty_dir,
                            f"uncertainty_svgd_sample{case_no}_{b}.png"
                        ),
                        dpi=300,
                        bbox_inches="tight"
                    )
                    plt.close()
                else:
                    plt.show()
                
        
        if was_training:
            self.encoder.train()

        phi_batch = torch.cat(phi_samples, dim=0) # 返回的形变场
        
        # 返回值：形变场，统计结果，粒子统计，T-SNE，calibration plot
        return phi_batch
    
    
    def test_with_svgd_dt(self, src, tgt, N=5, steps=20, lr=0.1, 
                    sampling_std_scale=0.05, device=None, verbose=True):
        """
        Args:
            src, tgt: 测试图像对 [B, C, H, W]
            N: 粒子数量
            steps: SVGD迭代步数
            lr: 学习率
            sampling_std_scale: BNN采样缩放因子
            device: 计算设备
            verbose: 是否打印调试信息 (默认True)
        
        Returns:
            phi_best: 最优变形场（不是平均）
        """
        from torch.func import functional_call as func_call
        import math
        import numpy as np
        import gc
        
        if device is None:
            device = src.device
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"🔬 SVGD (Adaptive Bandwidth, No Jacobian Constraint)")
            print(f"{'='*80}")
            print(f"📋 Configuration:")
            print(f"   Particles (N): {N}")
            print(f"   SVGD steps: {steps}")
            print(f"   Learning rate: {lr}")
            print(f"   Sampling std scale: {sampling_std_scale}")
        
        # ==================== 1️⃣ 收集C层BNN参数 ====================
        dt_mu_names = []
        dt_sigma_names = []
        for name, param in self.encoder.named_parameters():
            if '.ssm.dt_proj.weight_mu' in name:
                dt_mu_names.append(name)
                sigma_name = name.replace('weight_mu', 'weight_log_sigma')
                dt_sigma_names.append(sigma_name)
        
        if len(dt_mu_names) == 0:
            raise RuntimeError("❌ No dt_proj  parameters found!")
        
        dt_mu_names.sort()
        dt_sigma_names.sort()
        all_params = dict(self.encoder.named_parameters())
        
        if verbose:
            print(f"\n📊 Found {len(dt_mu_names)} dt_proj parameters")
        
        # ==================== 2️⃣ 从BNN采样初始化粒子 ====================
        if verbose:
            print(f"\n🎲 Sampling {N} particles from BNN posterior...")
        
        particles = []
        for i in range(N):
            particle = {}
            for mu_name, sigma_name in zip(dt_mu_names, dt_sigma_names):
                mu = all_params[mu_name].detach()
                log_sigma = all_params[sigma_name].detach()
                sigma = torch.exp(log_sigma)
                # print("mu:",mu.mean())
                # print("sigma:",sigma.mean())
                # BNN采样：W = μ + α·σ·ε
                scaled_sigma = sigma * sampling_std_scale
                epsilon = torch.randn_like(mu)
                sampled_weight = mu + scaled_sigma * epsilon
                
                # 裁剪防止极端值
                sampled_weight = torch.clamp(sampled_weight, -5.0, 5.0)
                particle[mu_name] = sampled_weight.to(device).requires_grad_(True)
            particles.append(particle)
        
        # 辅助函数
        def flatten_particle(p_dict):
            return torch.cat([p_dict[name].reshape(-1) for name in dt_mu_names])
        
        # 检查初始分布
        if verbose:
            theta_init = torch.stack([flatten_particle(p) for p in particles])
            diversity_init = theta_init.std(dim=0).mean().item()
            print(f"\n📊 Initial particle statistics:")
            print(f"   Diversity: {diversity_init:.6e}")
            if diversity_init > 0.5:
                print(f"   ⚠️  High diversity! May be unstable.")
            elif diversity_init < 1e-4:
                print(f"   ⚠️  Very low diversity!")
            else:
                print(f"   ✅ Diversity in reasonable range")
            del theta_init
        
        torch.cuda.empty_cache()
        gc.collect()
        
        # ==================== Baseline评估 ====================
        if verbose:
            print(f"\n{'='*80}")
            print(f"📊 Baseline Evaluation (Before SVGD)")
            print(f"{'='*80}")
        
        baseline_scores = []
        self.encoder.eval()
        with torch.no_grad():
            for i, particle in enumerate(particles):
                param_mapping = {name: particle[name] for name in dt_mu_names}
                pqsalpha, pqdalpha = func_call(self.encoder, param_mapping, (src, tgt))
                
                salpha = pqsalpha[0]
                dalpha = pqdalpha[0]
                salpha = torch.flatten(salpha, start_dim=2).permute(0, 2, 1)
                dalpha = torch.flatten(dalpha, start_dim=2).permute(0, 2, 1)
                alpha = torch.cat((salpha, dalpha), 1)
                phi = self.decoder(alpha)
                warped = self.transformer(src, phi)
                score = self.similarity_loss(warped, tgt).mean().item()
                baseline_scores.append(score)
                del pqsalpha, pqdalpha, salpha, dalpha, alpha, phi, warped
        
        self.encoder.train()
        baseline_best = min(baseline_scores)
        
        if verbose:
            print(f"\nBaseline (no SVGD) sample scores:")
            for i, s in enumerate(baseline_scores):
                marker = "🏆" if s == baseline_best else "  "
                print(f"{marker} Sample {i}: {s:.6f}")
            print(f"\nBaseline best: {baseline_best:.6f}")
            print(f"{'='*80}\n")
        
        # ==================== 3️⃣ SVGD主循环 ====================
        if verbose:
            print(f"\n{'='*80}")
            print(f"🔄 SVGD Optimization")
            print(f"{'='*80}")
        
        log_likelihoods_init = None
        
        for step in range(steps):
            log_joints = []
            log_likelihoods = []
            log_priors = []
            gradients = []
            
            # 对每个粒子计算梯度
            for idx, particle in enumerate(particles):
                param_list = [particle[name] for name in dt_mu_names]
                param_mapping = {name: particle[name] for name in dt_mu_names}
                
                if idx > 0 and idx % 3 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
                
                try:
                    with torch.enable_grad():
                        # Forward pass
                        
                        pqsalpha, pqdalpha = func_call(
                            self.encoder, param_mapping, (src, tgt)
                        )

                        # ---- 采样 alpha ----
                        salpha = self.encoder.qsalpha.sample_z(*pqsalpha)
                        salpha = torch.flatten(salpha, start_dim=2).permute(0, 2, 1)
                        dalpha = self.encoder.qdalpha.sample_z(*pqdalpha)
                        dalpha = torch.flatten(dalpha, start_dim=2).permute(0, 2, 1)
                        alpha = torch.cat((salpha, dalpha), 1)

                        # ---- 解码形变场 ----
                        phi = self.decoder(alpha)
                        warped_src = self.transformer(src, phi)

                        # ======================================================
                        #                Jacobian-based Weighting
                        # ======================================================

                        # phi: deformation field [B,2,H,W]
                        dx = phi[:, 0:1, :, :]
                        dy = phi[:, 1:2, :, :]

                        # ---- 1) Compute finite difference Jacobian ----
                        dx_dx = F.pad(dx[:, :, :, 1:] - dx[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
                        dy_dx = F.pad(dy[:, :, :, 1:] - dy[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
                        dx_dy = F.pad(dx[:, :, 1:, :] - dx[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")
                        dy_dy = F.pad(dy[:, :, 1:, :] - dy[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")

                        J = (1 + dx_dx) * (1 + dy_dy) - dx_dy * dy_dx   # [B,1,H,W]

                        # ---- 2) Compute non-linear Jacobian sensitivity weighting ----
                        J_min = J.amin(dim=[2,3], keepdim=True)
                        J_max = J.amax(dim=[2,3], keepdim=True)
                        J_norm = (J - J_min) / (J_max - J_min + 1e-6)

                        # nonlinear boosting （用于C）
                        gamma = 2.2  #C:2.2    # 小批次下能立即拉开差异
                        weight_map = torch.exp( (J_norm - 0.5) * gamma )
                        weight_map = torch.clamp(weight_map, 0.5, 6) # 原始：0.5-6
                        
                        # keep loss scale stable
                        # weight_map = weight_map / (weight_map.mean(dim=[2,3], keepdim=True) + 1e-6)

                        # optional clamp to avoid extreme explosion
                        # weight_map = torch.clamp(weight_map, 1e-3, 5.0)
                                                
                        # ======================= 🔍 调试: 保存 weight map =======================
                        draw = False
                        if draw:
                            import os
                            import matplotlib.pyplot as plt
                            os.makedirs("debug_weights", exist_ok=True)

                            # 只看batch第一张
                            w = weight_map[0,0].detach().cpu().numpy()

                            # ---- 保存heatmap ----
                            plt.figure(figsize=(6,6))
                            plt.imshow(w, cmap="jet")
                            plt.colorbar()
                            plt.title(f"Weight Map step={step if 'step' in locals() else 'X'}")
                            plt.savefig(f"./debug_weights/weightmap_step{step if 'step' in locals() else 'X'}.png",
                                        dpi=300, bbox_inches="tight")
                            plt.close()

                            # ---- 保存直方图 ----
                            flat = w.flatten()
                            plt.figure(figsize=(6,4))
                            plt.hist(flat, bins=60)
                            plt.title(f"Weight Histogram step={step if 'step' in locals() else 'X'}")
                            plt.savefig(f"./debug_weights/hist_step{step if 'step' in locals() else 'X'}.png",
                                        dpi=300, bbox_inches="tight")
                            plt.close()

                            # ---- 保存统计指标 ----
                            # Gini计算
                            def gini_tensor(x):
                                x = torch.sort(torch.tensor(x))[0]
                                n = x.numel()
                                idx = torch.arange(1, n+1)
                                return (2 * torch.sum(idx * x) / (n * torch.sum(x))) - (n + 1) / n

                            stats = {
                                "mean": float(flat.mean()),
                                "std": float(flat.std()),
                                "min": float(flat.min()),
                                "max": float(flat.max()),
                                "gini": float(gini_tensor(flat)),
                            }

                            with open(f"./debug_weights/stats_step{step if 'step' in locals() else 'X'}.txt","w") as f:
                                for k,v in stats.items():
                                    f.write(f"{k}: {v:.6f}\n")

                            print(f"[DEBUG] Saved weight debug → debug_weights/ (step={step if 'step' in locals() else 'X'})")
                        # =====================================================================
                        
                        
                        # ======================================================
                        #                Similarity + Weighting
                        # ======================================================

                        # similarity: pixelwise L2
                        sim_map = ((warped_src - tgt) ** 2).mean(dim=1, keepdim=True)  # [B,1,H,W]
                        weighted_sim = (sim_map * weight_map).mean(dim=[1,2,3])        # [B]
                        
                        # ======================================================
                        #                   Bending regularization
                        # ======================================================
                        mus = torch.flatten(pqsalpha[0], start_dim=2).permute(0,2,1)
                        mud = torch.flatten(pqdalpha[0], start_dim=2).permute(0,2,1)
                        mu = torch.cat((mus, mud), 1)

                        bend = self.bending_energy(mu) / getattr(self, "similarity_factor", 1.0)
                        bend_vals = bend.mean(dim=list(range(1, bend.dim()))) if bend.dim()>1 else bend

                        # ======================================================
                        #                       Total Loss
                        # ======================================================
                        
                        loss = (weighted_sim + bend_vals*10).mean() * 1000
                        log_likelihood = -loss
                        
                        # Log-prior（Log-q）
                        log_prior = 0.0
                        for mu_name in dt_mu_names:
                            mu = all_params[mu_name]
                            log_sigma = all_params[mu_name.replace('weight_mu','weight_log_sigma')]
                            sigma = torch.exp(log_sigma).to(device)
                            sigma = torch.clamp(sigma, min=1e-6)
                            w = particle[mu_name]
                            log_prior += -0.5 * (((w - mu) / sigma) ** 2).sum()
                            log_prior += -torch.log(sigma).sum()
                        
                        # Log-posterior
                        weight_log_prior = 0.00001
                        log_joint = log_likelihood + log_prior * weight_log_prior
                        
                        # 计算梯度
                        grads = torch.autograd.grad(
                            log_joint, param_list, 
                            retain_graph=False, create_graph=False
                        )
                        grads = [g if g is not None else torch.zeros_like(p) 
                                for g, p in zip(grads, param_list)]
                        grad_flat = torch.cat([g.reshape(-1) for g in grads])
                        
                        # 梯度裁剪
                        grad_norm = grad_flat.norm()
                        if grad_norm > 100.0:
                            grad_flat = grad_flat * (100.0 / grad_norm)
                        
                        gradients.append(grad_flat.detach().clone())
                        log_joints.append(log_joint.detach().item())
                        log_likelihoods.append(log_likelihood.detach().item())
                        log_priors.append(log_prior.detach().item())
                        
                        if verbose and step % max(1, steps // 5) == 0:
                            import matplotlib.pyplot as plt
                            import os
                            import numpy as np

                            grad_cpu = grad_flat.detach().cpu().numpy()

                            save_dir = "svgd_gradients_dt"
                            os.makedirs(save_dir, exist_ok=True)

                            # ===================== 核心修改 =====================
                            x_range = (-0.25, 0.25)

                            # 可选：裁剪极端梯度，避免 log-scale 下视觉失真
                            grad_vis = np.clip(grad_cpu, x_range[0], x_range[1])
                            # ====================================================

                            plt.figure(figsize=(6, 4))
                            plt.hist(
                                grad_vis,
                                bins=500,
                                range=x_range,      # ← 横坐标强制统一
                                density=True
                            )
                            plt.yscale("log")
                            plt.xlim(x_range)      # ← 视觉上也锁死

                            plt.title(
                                f"SVGD Gradient Histogram\n"
                                f"step={step}, particle={idx}, "
                                f"|g|_mean={abs(grad_cpu).mean():.2e}"
                            )
                            plt.xlabel("Gradient value")
                            plt.ylabel("Density (log scale)")
                            plt.grid(True, alpha=0.3)

                            plt.savefig(
                                os.path.join(save_dir, f"grad_hist_step{step}_p{idx}.png"),
                                dpi=300,
                                bbox_inches="tight"
                            )
                            plt.close()
                        
                        del pqsalpha, pqdalpha, salpha, dalpha, alpha
                        del phi, warped_src, mus, mud, mu, bend
                        del loss, log_likelihood, log_prior, log_joint, grads, grad_flat
                        
                except Exception as e:
                    if verbose:
                        print(f"   ⚠️  Particle {idx} failed: {e}")
                    gradients.append(torch.zeros(flatten_particle(particle).shape, device=device))
                    log_joints.append(float('-inf'))
                    log_likelihoods.append(float('-inf'))
                    log_priors.append(0.0)
            
            torch.cuda.empty_cache()
            gc.collect()
            
            # 检查是否所有粒子都失败
            if all(lj == float('-inf') for lj in log_joints):
                if verbose:
                    print(f"\n❌ All particles failed at step {step+1}!")
                break
            
            # ==================== 4️⃣ SVGD更新（自适应带宽）====================
            grads_stack = torch.stack(gradients)  # [N, D]
            theta = torch.stack([flatten_particle(p) for p in particles])  # [N, D]
            
            del gradients

            # ------------------ pSVGD: 投影到低维 -----------------
            proj_dim = 5   # 低维投影维度，可调：64 / 128 / 256 均可
            # Stack particles into matrix [N, D]
            theta_matrix = torch.stack([flatten_particle(p) for p in particles]).detach()  # [N, D]

            # Center the data
            theta_centered = theta_matrix - theta_matrix.mean(dim=0, keepdim=True)

            # Perform PCA via SVD (efficient since N << D)
            U, S, Vh = torch.linalg.svd(theta_centered, full_matrices=False)
    
            # Select top proj_dim principal directions
            proj_k = min(proj_dim, Vh.size(0))

            A = Vh[:proj_k, :].clone().to(device)

            # Normalize each row (optional but improves numerical conditioning)
            A = A / (A.norm(dim=1, keepdim=True) + 1e-12)
            
            # z = A θ    (A 是 [M, D], M<<D)
            z = theta @ A.t()     # [N, M]

            # ---------- 计算低维空间的距离 ----------
            sq_dists = torch.cdist(z, z, p=2) ** 2          # [N, N]
            
            # ---------- 自适应带宽 ----------
            if (sq_dists > 0).any():
                # median_sq = torch.median(sq_dists[sq_dists > 0])
                # h = median_sq #/ (2.0 * math.log(N + 1.0) + 1e-8)
                # h = max(h.item(), 1e-6)
                
                median_sq = torch.median(sq_dists[sq_dists > 0])
                h = median_sq * 0.3
                h = max(h.item(), 1e-3)
            else:
                h = 1.0

            K = torch.exp(-sq_dists / (2.0 * h + 1e-8))   # [N, N]
            
            # ---------- 低维核梯度 grad_Kz ----------
            # diff_z[i,j,:] = z_i - z_j  in R^M
            diff_z = z.unsqueeze(1) - z.unsqueeze(0)                  # [N, N, M]
            grad_K_z = -(diff_z * K.unsqueeze(-1)) / (h + 1e-8)       # [N, N, M]

            # ---------- 把低维梯度拉回高维 ----------
            # ∂k/∂θ = A^T ∂k/∂z
            # high-dim repulsive term:  (N,N,M) @ (M,D) → (N,N,D)
            grad_K = grad_K_z @ A                                    # [N, N, D]
                        
            # ================================================================================
            
            # SVGD更新方向（适配上面三种核）
            attract_term = K @ grads_stack  # [N, D]
            repulse_term = grad_K.sum(dim=0)  # [N, D]
            phi_svgd = (attract_term + repulse_term) / float(N)  # [N, D]
            
            # 应用更新
            for i in range(N):
                update_flat = phi_svgd[i]
                offset = 0
                for name in dt_mu_names:
                    param_tensor = particles[i][name]
                    numel = param_tensor.numel()
                    update_chunk = update_flat[offset:offset + numel].view_as(param_tensor)
                    
                    # 梯度上升
                    param_tensor.data.add_(update_chunk, alpha=lr)
                    
                    # 更新后裁剪
                    param_tensor.data.clamp_(-5.0, 5.0)
                    offset += numel
            
            del grads_stack, theta, K, grad_K #sq_dists, diff
            #del phi_svgd
            del attract_term, repulse_term, phi_svgd
            torch.cuda.empty_cache()
            gc.collect()
            
            # ==================== 5️⃣ 监控 ====================
            if verbose and ((step + 1) % max(1, steps // 5) == 0 or step == 0 or step == steps - 1):
                theta_current = torch.stack([flatten_particle(p) for p in particles])
                diversity = theta_current.std(dim=0).mean().item()
                del theta_current
                
                mean_log_joint = np.mean(log_joints)
                mean_log_likelihood = np.mean(log_likelihoods)
                mean_log_prior = np.mean(log_priors) * weight_log_prior
                
                print(f"\n📈 Step {step+1}/{steps}")
                print(f"   Log p(D,θ): {mean_log_joint:.6f}")
                print(f"   ├─ Likelihood: {mean_log_likelihood:.6f}")
                print(f"   └─ Prior: {mean_log_prior:.6f}")
                print(f"   Diversity: {diversity:.6e}")
                # print(f"   Bandwidth h: {h:.6e}")
                
                if step > 0 and log_likelihoods_init is not None:
                    likelihood_improvement = mean_log_likelihood - log_likelihoods_init
                    print(f"   Likelihood Δ: {likelihood_improvement:+.6f}")
            
            # 保存初始likelihood用于对比
            if step == 0:
                log_likelihoods_init = np.mean(log_likelihoods)
            
            del log_joints, log_likelihoods, log_priors
        
        # ==================== 6️⃣ 生成样本并选择最优 ====================
        if verbose:
            print(f"\n{'='*80}")
            print(f"🎯 Generating Deformation Fields")
            print(f"{'='*80}")

        phi_samples = []
        sample_scores = []
        was_training = self.encoder.training
        self.encoder.eval()

        n_alpha_samples = 5 
        all_mse_values = []
        nlpd_per_sample = []

        # ==================== Calibration 相关 ====================
        all_z_scores = []
        coverage_levels =  [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99] #[0.5, 0.682, 0.90, 0.95, 0.99]
        # alpha_list = [[] for _ in range(N)]
        best_idx_list = []
        with torch.no_grad():
            for b in range(src.shape[0]):
                src_b = src[b:b+1]
                tgt_b = tgt[b:b+1]
                local_phi_samples = []
                local_scores = []
                batch_mse = []
                batch_warped_samples = []

                for i, particle in enumerate(particles):
                    param_mapping = {name: particle[name] for name in dt_mu_names}
                    
                    pqsalpha, pqdalpha = func_call(
                        self.encoder, param_mapping, (src_b, tgt_b)
                    )
                    
                    salpha = pqsalpha[0]
                    dalpha = pqdalpha[0]
                    salpha = torch.flatten(salpha, start_dim=2).permute(0, 2, 1)
                    dalpha = torch.flatten(dalpha, start_dim=2).permute(0, 2, 1)
                    alpha = torch.cat((salpha, dalpha), 1)
                    # alpha_list[i].append(alpha.detach().cpu())
                    
                    phi = self.decoder(alpha)
                    warped = self.transformer(src_b, phi)
                    score = self.similarity_loss(warped, tgt_b).mean().item()
                    
                    local_phi_samples.append(phi.detach().clone())
                    local_scores.append(score)
                    
                    for _ in range(n_alpha_samples):
                        salpha_sample = self.encoder.qsalpha.sample_z(*pqsalpha)
                        dalpha_sample = self.encoder.qdalpha.sample_z(*pqdalpha)

                        salpha_s = torch.flatten(salpha_sample, start_dim=2).permute(0, 2, 1)
                        dalpha_s = torch.flatten(dalpha_sample, start_dim=2).permute(0, 2, 1)
                        alpha_s = torch.cat((salpha_s, dalpha_s), dim=1)

                        phi_s = self.decoder(alpha_s)
                        warped_s = self.transformer(src_b, phi_s)

                        mse = ((warped_s - tgt_b) ** 2).mean().item()
                        batch_mse.append(mse)
                        all_mse_values.append(mse)
                        
                        batch_warped_samples.append(warped_s.clone())
                    
                    del pqsalpha, pqdalpha, salpha, dalpha, alpha, phi, warped
                        
                # ================= 选最优 φ =================
                best_idx = np.argmin(local_scores)
                best_idx_list.append(best_idx)
                phi_best_b = local_phi_samples[best_idx]
                phi_samples.append(phi_best_b)
                
                # ================= NLPD 计算 =================
                if len(batch_mse) > 0:
                    sigma = np.sqrt(np.mean(batch_mse))
                    sigma = max(sigma, 1e-6)

                    log_probs_per_pixel = torch.tensor([
                        -mse / (2 * sigma**2) - 0.5 * np.log(2 * np.pi * sigma**2)
                        for mse in batch_mse
                    ])

                    M = len(batch_mse)
                    log_pred_per_pixel = torch.logsumexp(log_probs_per_pixel, dim=0) - np.log(M)
                    nlpd = -log_pred_per_pixel.item()
                    nlpd_per_sample.append(nlpd)
                
                # ================= Calibration 计算（修正版）=================
                if len(batch_warped_samples) > 1:
                    warped_stack = torch.stack(batch_warped_samples, dim=0)
                    
                    # 预测分布的均值和方差
                    pred_mean = warped_stack.mean(dim=0)
                    pred_var = warped_stack.var(dim=0)
                    
                    # Aleatoric 从 MSE 估计
                    sigma_batch = np.sqrt(np.mean(batch_mse))
                    aleatoric_var = sigma_batch ** 2
                    
                    # Total = Epistemic + Aleatoric（标准公式，不调整）
                    total_var = pred_var + aleatoric_var
                    total_std = torch.sqrt(torch.clamp(total_var, min=1e-6))
                    
                    # Z-score（标准公式）
                    z_score = (tgt_b - pred_mean) / total_std
                    
                    all_z_scores.append(z_score.flatten().cpu())
                                    
                    del warped_stack, pred_mean, pred_var, total_var, total_std, z_score
                
                for ws in batch_warped_samples:
                    del ws
                del batch_warped_samples
                    
                if verbose:
                    print(f"   ✅ Case {b}: best sample {best_idx} (score={local_scores[best_idx]:.6f})")

        if was_training:
            self.encoder.train()

        phi_batch = torch.cat(phi_samples, dim=0) # 返回的形变场

        # ==================== 粒子方差 & Pairwise Distance ====================
        particle_variance = None
        pairwise_distance = None

        # ===== 粒子参数空间多样性（核心指标）=====
        if len(particles) > 1:
            # 将所有粒子参数 flatten 成 vector
            def flatten_particle(p_dict):
                return torch.cat([p_dict[name].reshape(-1) for name in dt_mu_names])
            
            theta = torch.stack([flatten_particle(p) for p in particles])  # [N, D_param]
            
            # ---- 粒子参数方差（Epistemic Uncertainty in Parameter Space）----
            particle_variance = float(theta.var(dim=0).mean().item())
            
            # ---- 粒子参数 Pairwise Distance ----
            N_particles = theta.shape[0]
            dists = []
            for i in range(N_particles):
                for j in range(i + 1, N_particles):
                    d = torch.norm(theta[i] - theta[j], p=2).item()
                    dists.append(d)
            
            pairwise_distance = float(np.mean(dists)) if dists else 0.0
            pairwise_distance_std = float(np.std(dists)) if dists else 0.0
            
            del theta

        # T-SNE
        embedding_list = []

        for b in range(len(best_idx_list)):
            best_particle_idx = best_idx_list[b]
            particle = particles[best_particle_idx]

            flat = []
            for name in dt_mu_names:  # 顺序一致
                flat.append(particle[name].detach().cpu().flatten())

            # concat inside torch, NOT numpy
            embedding_list.append(torch.cat(flat, dim=0))

        # stack to shape [B, dim], still tensor
        p_SVGD = torch.stack(embedding_list, dim=0)
        # print("p_SVGD:", p_SVGD.size())

        # ==================== 计算 Calibration 指标 ====================
        calibration_results = {}
        if len(all_z_scores) > 0:
            all_z = torch.cat(all_z_scores, dim=0).numpy()

            # Filter invalid values
            all_z = all_z[np.isfinite(all_z)]

            observed = []
            error_list = []

            for level in coverage_levels:
                z_critical = float(torch.erfinv(torch.tensor(level)) * np.sqrt(2))
                obs = np.mean(np.abs(all_z) <= z_critical)
                observed.append(float(obs))
                error_list.append(abs(level - obs))

            ece = float(np.mean(error_list))
            mce = float(np.max(error_list))

            
            # 判断状态
            avg_observed = np.mean(observed)
            avg_expected = np.mean(coverage_levels)
            if avg_observed < avg_expected - 0.05:
                confidence_status = "overconfident"
            elif avg_observed > avg_expected + 0.05:
                confidence_status = "underconfident"
            else:
                confidence_status = "well-calibrated"
            
            calibration_results = {
                "ece": float(ece),

            }

        nlpd_results = {
            "nlpd_mean": float(np.mean(nlpd_per_sample)) if nlpd_per_sample else float('nan'),
            "sigma_estimated": float(np.mean(all_mse_values)**0.5) if all_mse_values else float('nan'),
        }

        results = {
            **nlpd_results,
            **calibration_results,
            "particle_variance": particle_variance,
            "pairwise_distance": pairwise_distance,  
        }
        
        cb_SVGD = {
            "confidence": coverage_levels,     # [0.5, 0.682, 0.90, ...]
            "observed": observed,     # 模型实际覆盖比例
            "ece": ece,                        # 标记文本
        }

        stats = self.compute_diversity_both_spaces(particles, dt_mu_names, device, proj_dim=5)
        
        
        # 返回值：形变场，统计结果，粒子统计，T-SNE，calibration plot
        return phi_batch, results, stats, p_SVGD, cb_SVGD
    
    def compute_diversity_both_spaces(self, particles, dt_mu_names, device, proj_dim=5):
        """同时在原空间和投影空间计算多样性"""
        
        # ===== 1. 原空间 =====
        theta = torch.stack([
            torch.cat([p[name].reshape(-1) for name in dt_mu_names]) 
            for p in particles
        ]).to(device)  # [N, D]
        
        N, D = theta.shape
        
        # 原空间 pairwise
        dist_matrix_orig = torch.cdist(theta, theta, p=2)
        triu_idx = torch.triu_indices(N, N, offset=1)
        dists_orig = dist_matrix_orig[triu_idx[0], triu_idx[1]]
        
        orig_pairwise_mean = dists_orig.mean().item()
        orig_pairwise_std = dists_orig.std().item()
        orig_pairwise_cv = orig_pairwise_std / (orig_pairwise_mean + 1e-8)
        orig_variance = theta.var(dim=0).mean().item()
        
        # ===== 2. 投影空间（与 SVGD 一致）=====
        theta_centered = theta - theta.mean(dim=0, keepdim=True)
        U, S, Vh = torch.linalg.svd(theta_centered, full_matrices=False)
        proj_k = min(proj_dim, Vh.size(0))
        A = Vh[:proj_k, :]
        A = A / (A.norm(dim=1, keepdim=True) + 1e-12)
        
        z = theta @ A.t()  # [N, proj_dim]
        
        # 投影空间 pairwise
        dist_matrix_proj = torch.cdist(z, z, p=2)
        dists_proj = dist_matrix_proj[triu_idx[0], triu_idx[1]]
        
        proj_pairwise_mean = dists_proj.mean().item()
        proj_pairwise_std = dists_proj.std().item()
        proj_pairwise_cv = proj_pairwise_std / (proj_pairwise_mean + 1e-8)
        proj_variance = z.var(dim=0).mean().item()
        
        # ===== 3. 壳化指标 =====
        centroid = theta.mean(dim=0)
        dist_to_center = (theta - centroid).norm(dim=1)
        shell_cv = (dist_to_center.std() / (dist_to_center.mean() + 1e-8)).item()
        
        centroid_z = z.mean(dim=0)
        dist_to_center_z = (z - centroid_z).norm(dim=1)
        shell_cv_proj = (dist_to_center_z.std() / (dist_to_center_z.mean() + 1e-8)).item()
        
        return {
            # 原空间
            "orig_pairwise_mean": orig_pairwise_mean,
            "orig_pairwise_std": orig_pairwise_std,
            "orig_pairwise_cv": orig_pairwise_cv,
            "orig_variance": orig_variance,
            "orig_shell_cv": shell_cv,
            
            # 投影空间
            "proj_pairwise_mean": proj_pairwise_mean,
            "proj_pairwise_std": proj_pairwise_std,
            "proj_pairwise_cv": proj_pairwise_cv,
            "proj_variance": proj_variance,
            "proj_shell_cv": shell_cv_proj,
            
            # 维度信息
            "orig_dim": D,
            "proj_dim": proj_k,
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

    def test(self, src, tgt, Draw=False, case_name="case"):
        import os
        import torch
        import matplotlib
        matplotlib.use("Agg")  # ensure headless-friendly
        import matplotlib.pyplot as plt
        import numpy as np

        phi_list = []
        phi_samples = []
        pred_dist_list = []
        alpha_list = []  # 新增
        for i in range(1):
            pqsalpha, pqdalpha = self.encoder(src, tgt)

            # pred_dist_list.append((pqsalpha, pqdalpha))

            # uniform alpha
            # salpha = pqsalpha[0]
            salpha = self.encoder.qsalpha.sample_z(*pqsalpha)
            salpha = torch.flatten(salpha, start_dim=2)
            salpha = salpha.permute(0, 2, 1)
            # local alpha
            # dalpha = pqdalpha[0]
            dalpha = self.encoder.qdalpha.sample_z(*pqdalpha)
            dalpha = torch.flatten(dalpha, start_dim=2)
            dalpha = dalpha.permute(0, 2, 1)
            # combine
            alpha = torch.cat((salpha, dalpha), 1)
            alpha_list.append(alpha.detach().cpu())  # 保存 alpha

            phi = self.decoder(alpha)
            phi_list.append(phi)
            phi_samples.append(phi.detach().clone())

        # 平均DVF再计算
        phi_mean = torch.mean(torch.stack(phi_list, dim=0), dim=0)
        w_src = self.transformer(src, phi_mean)

        alpha_all = torch.stack(alpha_list, dim=0)

        # 对采样维度（dim=0）求平均 → [B, N, D]
        alpha_mean = alpha_all.mean(dim=0)

        # 展平每个样本 → [B, N*D]
        alpha_vectors = alpha_mean.flatten(start_dim=1)
        
        return phi_mean, w_src, alpha_vectors
        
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
