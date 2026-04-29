import os
from datetime import datetime
from functools import reduce

import torch
import torch.nn as nn
from Modules.Distribution import Gaussian2D
from Modules.Interpolation import RadialBasisLayer
from Modules.Loss import LOSSDICT, RBFBendingEnergyLoss, JacobianDeterminantLoss
import torchbnn as bnn
from .BaseNetwork import GenerativeRegistrationNetwork
from .ConvBlock import ConvBlock, ConvLayer, ConvLayerBNN, ConvBlockBNN, LearnablePriorBayesConv2d, ConvBlockBNN_fix
import torch.distributions as dist


class RBFGIInterEncoder(nn.Module):
    def __init__(self,
                 dims=[16, 32, 32, 32, 32],
                 num_layers=[1, 1, 1, 1, 1],
                 local_dims=[32, 32, 32, 32, 32],
                 local_num_layers=[1, 1, 1, 1, 1]):
        super(RBFGIInterEncoder, self).__init__()
        self.selection_logger = BNNLayerSelectionLogger()
        self.selected_layer_name = None
        self.selected_layer_average_variance = 0.0

        self.cb0 = ConvBlock(num_layers[0], dims[0], 2)  # 128
        # self.cb0 = ConvBlock(num_layers[0], dims[0], 2)  # 128

        self.do0 = ConvLayer(dims[0], dims[1], 3, 2, 1)  # 64
        self.cb1 = ConvBlock(num_layers[1], dims[1], dims[1])

        self.do1 = ConvLayer(dims[1], dims[2], 3, 2, 1)  # 32
        self.cb2 = ConvBlock(num_layers[2], dims[2], dims[2])

        self.do2 = ConvLayer(dims[2], dims[3], 3, 2, 1)  # 16
        self.cb3 = ConvBlock(num_layers[3], dims[3], dims[3])

        self.do3 = ConvLayer(dims[3], dims[4], 3, 2, 1)  # 8
        self.cb4 = ConvBlockBNN(num_layers[4], dims[4], dims[4])

        # sparse alpha corresponding to control point BNN
        self.reduce1 = ConvLayer(dims[4], 8, 3, 1, 1)  # 8
        self.qsalpha = Gaussian2D(8, 2, 3, 1, 1)

        # dense branch corresponding to local control point
        self.dconv0 = ConvLayer(2, local_dims[0], 3)  # 64
        self.dcb0 = ConvBlock(local_num_layers[0], local_dims[0], local_dims[0] + dims[0])

        self.ddo0 = ConvLayer(local_dims[0], local_dims[1], 3, 2, 1)  # 32
        self.dcb1_0 = ConvLayer(local_dims[1] + dims[1], local_dims[1], padding=0)  # 30
        self.dcb1_1 = ConvLayer(local_dims[1], local_dims[1], padding=0)  # 28

        self.ddo1 = ConvLayer(local_dims[1], local_dims[2], 3, 2, 1)  # 14
        self.dcb2 = ConvBlock(local_num_layers[2], local_dims[2], local_dims[2] + dims[2])

        self.ddo2 = ConvLayer(local_dims[2], local_dims[3], 3, padding=0)  # 12
        self.dcb3 = ConvBlock(local_num_layers[3], local_dims[3], local_dims[3] + dims[3])

        self.ddo3 = ConvLayer(local_dims[3], local_dims[4], 3, padding=0)  # 10
        self.dcb4 = ConvBlockBNN(local_num_layers[4], local_dims[4], local_dims[4] + dims[4])

        # dense alpha
        self.reduce2 = ConvLayer(local_dims[4], 8, 3, 1, 1)  # 10
        self.qdalpha = Gaussian2D(8, 2, 3, 1, 1)

    def forward(self, src, tgt):
        x_in = torch.cat((src, tgt), 1)
        x0 = self.cb0(x_in)
        x1 = self.cb1(self.do0(x0))
        x2 = self.cb2(self.do1(x1))
        x3 = self.cb3(self.do2(x2))
        x4 = self.cb4(self.do3(x3))
        # sparse alpha
        re = self.reduce1(x4)
        pqsalpha = self.qsalpha(re)
        # dense branch
        # 64
        # Ps: The input of self.dconv0 is the center of image 
        # and this size of image is 64*64. 
        dx0 = self.dconv0(x_in[:, :, 32:96, 32:96])
        # The feature cascade between x0(e.g. 128*128 image) and 
        # dx0(e.g. 64*64 image).
        dx0 = torch.cat([dx0, x0[:, :, 32:96, 32:96]], 1)
        dx0 = self.dcb0(dx0)
        # 32
        dx1 = self.ddo0(dx0)
        dx1 = torch.cat([dx1, x1[:, :, 16:48, 16:48]], 1)
        dx1 = self.dcb1_0(dx1)  # 30
        dx1 = self.dcb1_1(dx1)  # 28
        # 14
        dx2_0 = self.ddo1(dx1)
        # Ps: The size of feature map decreases with the times of down
        # sampling, so the center size of original image decrease. If we 
        # use the center of x2, that is not well because this center of x2
        # has included many features of border of original image. Therefor, 
        # we use bilinear to interpolate the center of x2.   
        dx2_1 = torch.nn.functional.interpolate(x2[:, :, 8:24, 8:24], [14, 14], mode='bilinear')
        dx2 = self.dcb2(torch.cat([dx2_0, dx2_1], 1))
        # 12
        dx3_0 = self.ddo2(dx2)
        dx3_1 = torch.nn.functional.interpolate(x3[:, :, 4:12, 4:12], [12, 12], mode='bilinear')
        dx3 = self.dcb3(torch.cat([dx3_0, dx3_1], 1))
        # 10
        dx4_0 = self.ddo3(dx3)
        dx4_1 = torch.nn.functional.interpolate(x4[:, :, 2:6, 2:6], [10, 10], mode='bilinear')
        dx4 = self.dcb4(torch.cat([dx4_0, dx4_1], 1))
        # dense alpha
        dre = self.reduce2(dx4)
        pqdalpha = self.qdalpha(dre)
        return pqsalpha, pqdalpha

    def calculate_average_posterior_variance(self):
        """计算每个BNN层的平均后验方差"""
        layer_variance = {}

        # 遍历所有模块，找到包含LearnablePriorBayesConv2d的层
        for name, module in self.named_modules():
            # 检查是否是ConvLayerBNN或ConvBlockBNN
            if isinstance(module, (ConvLayerBNN, ConvBlockBNN)):
                # 收集该模块下所有LearnablePriorBayesConv2d的后验方差
                variances = []

                for submodule in module.modules():
                    if isinstance(submodule, LearnablePriorBayesConv2d):
                        # 计算后验方差（exp(2 * log_sigma)）
                        posterior_variance = torch.exp(2 * submodule.weight_log_sigma)
                        avg_variance = posterior_variance.mean().item()
                        variances.append(avg_variance)

                        # 如果有偏置，也计算偏置的后验方差
                        if submodule.bias_log_sigma is not None:
                            bias_variance = torch.exp(2 * submodule.bias_log_sigma)
                            avg_bias_variance = bias_variance.mean().item()
                            variances.append(avg_bias_variance)

                # 如果找到了LearnablePriorBayesConv2d，计算平均值
                if variances:
                    layer_variance[name] = sum(variances) / len(variances)

        return layer_variance

    def freeze_variance_except_max(self):
        """冻结除了后验方差最大的层以外的所有BNN层的方差参数，并设置为确定性模式"""
        layer_variance = self.calculate_average_posterior_variance()

        if not layer_variance:
            print("No BNN layers found!")
            return

        # 找到后验方差最大的层
        max_layer_name = max(layer_variance, key=layer_variance.get)
        # print(f"Layer with max posterior variance: {max_layer_name} (value: {layer_variance[max_layer_name]:.6f})")

        # 设置所有BNN层的模式和参数训练状态
        for name, module in self.named_modules():
            if isinstance(module, (ConvLayerBNN, ConvBlockBNN)):
                # 遍历该模块下的所有LearnablePriorBayesConv2d
                for submodule in module.modules():
                    if isinstance(submodule, LearnablePriorBayesConv2d):
                        if name != max_layer_name:
                            # 非选中层：设置为确定性模式，冻结方差参数
                            submodule.set_sampling_mode(False)
                            submodule.weight_log_sigma.requires_grad = False
                            if submodule.bias_log_sigma is not None:
                                submodule.bias_log_sigma.requires_grad = False

                            # 确保均值参数可训练
                            submodule.weight_mu.requires_grad = True
                            if submodule.bias_mu is not None:
                                submodule.bias_mu.requires_grad = True
                        else:
                            # 选中层：设置为采样模式，所有参数都可训练
                            submodule.set_sampling_mode(True)
                            submodule.weight_log_sigma.requires_grad = True
                            submodule.weight_mu.requires_grad = True
                            if submodule.bias_log_sigma is not None:
                                submodule.bias_log_sigma.requires_grad = True
                            if submodule.bias_mu is not None:
                                submodule.bias_mu.requires_grad = True

    def select_layer_for_bnn(self):
        """选择用于计算KL散度的BNN层（后验方差最大的层）"""
        layer_variance = self.calculate_average_posterior_variance()

        # 只考虑ConvBlockBNN类型的层
        bnn_block_variance = {name: var for name, var in layer_variance.items()
                              if any(isinstance(m, ConvBlockBNN) for n, m in self.named_modules() if n == name)}

        if not bnn_block_variance:
            # 如果没有ConvBlockBNN，考虑所有BNN层
            bnn_block_variance = layer_variance

        if not bnn_block_variance:
            raise ValueError("No BNN layers found for selection.")

        # 找到后验方差最大的层名
        selected_layer_name = max(bnn_block_variance, key=bnn_block_variance.get)

        # 获取对应的模块
        selected_module = None
        for name, module in self.named_modules():
            if name == selected_layer_name:
                selected_module = module
                break

        # print(f"Selected BNN layer: {selected_layer_name}")
        # print(f"Average posterior variance: {bnn_block_variance[selected_layer_name]:.6f}")

        # 打印该层的详细信息
        # if isinstance(selected_module, ConvBlockBNN):
        #     num_sublayers = len([m for m in selected_module.modules() if isinstance(m, ConvLayerBNN)])
        #     print(f"Number of ConvLayerBNN in this block: {num_sublayers}")

        self.selected_layer_name = selected_layer_name
        self.selected_layer_average_variance = bnn_block_variance[selected_layer_name]

        return selected_module

    def print_bnn_training_status(self):
        """打印BNN层的训练状态（用于调试）"""
        print("\n=== BNN Layers Training Status ===")
        layer_variance = self.calculate_average_posterior_variance()

        for name, variance in sorted(layer_variance.items()):
            module_type = None
            for n, m in self.named_modules():
                if n == name:
                    module_type = type(m).__name__
                    break

            # 检查该层的参数训练状态
            mu_trainable = False
            sigma_trainable = False

            for n, m in self.named_modules():
                if n == name:
                    for submodule in m.modules():
                        if isinstance(submodule, LearnablePriorBayesConv2d):
                            if submodule.weight_mu.requires_grad:
                                mu_trainable = True
                            if submodule.weight_log_sigma.requires_grad:
                                sigma_trainable = True
                            break
                    break

            mu_status = "Trainable" if mu_trainable else "Frozen"
            sigma_status = "Trainable" if sigma_trainable else "Frozen"

            # print(f"{name} ({module_type}): variance={variance:.6f}, μ={mu_status}, σ={sigma_status}")

    def record_bnn_layer_selection(self, epoch):
        self.selection_logger.log_selection(epoch, self.selected_layer_name, self.selected_layer_average_variance)

    def set_all_bnn_sampling_mode(self, use_sampling=True):
        """设置所有BNN层的采样模式"""
        for module in self.modules():
            if isinstance(module, LearnablePriorBayesConv2d):
                module.set_sampling_mode(use_sampling)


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

        self.batch_counter = 0

        # generate a name
        name = str(similarity_loss) + '--'
        for k in similarity_loss_param:
            name += '-' + str(similarity_loss_param[k])
        name += '--' + str(similarity_factor)
        self.name = name

        self.sample_variances = []  # 累积的总方差 [batch, 2, H, W]
        self.test_counter = 0  # 测试次数计数器
        self.select_layer = None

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

    def test(self, src, tgt, Draw=False, save_vis=False, case_name="case"):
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

        # # ------------------------------------------------
        # phi_tensor = torch.stack(phi_samples)
        # phi_mean = torch.mean(phi_tensor, dim=0)
        # phi_variance = torch.var(phi_tensor, dim=0)

        # combined_mean = torch.sqrt(torch.sum(phi_mean ** 2, dim=1, keepdim=True))  # [B,1,H,W]
        # combined_var = torch.sum(phi_variance, dim=1, keepdim=True)
        # snr = combined_mean / (combined_var + 1e-8)

        # # 计算每个样本的平均SNR
        # # for i in range(snr.shape[0]):
        # #     sample_snr_mean = torch.mean(snr[i])  # 向量幅度SNR的均值
        # #     self.sample_variances.append(sample_snr_mean.item())  # 存储标量值
        # # self.test_counter += snr.shape[0]

        # # phi_var
        # # for i in range(phi_variance.shape[0]):
        # #     sample_var_mean = torch.mean(phi_variance[i])  # 计算单样本方差的均值
        # #     self.sample_variances.append(sample_var_mean.item())  # 存储标量值
        # # self.test_counter += phi_variance.shape[0]
        
        # # 画方差热图
        # # if len(phi_samples) > 0 and Draw:
        # #     print("")
        # #     # 将采样结果转为张量 [n_samples, batch, 2 , H, W]
        # #     phi_tensor = torch.stack(phi_samples)
        # #
        # #     # 计算方差 [batch, 2, H, W]
        # #     phi_variance = torch.var(phi_tensor, dim=0)
        # #
        # #     save_dir1 = "./photo"
        # #     if save_dir1:
        # #         os.makedirs(save_dir1, exist_ok=True)
        # #     current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        # #
        # #     self._plot_deformation_variance(
        # #         src=src[0].cpu().numpy().squeeze(),
        # #         var_x=phi_variance[0, 0].cpu().numpy(),
        # #         var_y=phi_variance[0, 1].cpu().numpy(),
        # #         save_path=os.path.join(save_dir1, f"deformation_variance_{current_time}.png")
        # #     )
        # #     # # 生成可视化结果（以第一个样本为例，画均值、方差、x y方向）
        # #     # self._plot_deformation_variance_All(
        # #     #     src=src[0].cpu().numpy().squeeze(),  # 原图
        # #     #     tgt=tgt[0].cpu().numpy().squeeze(),  # 目标图
        # #     #     mean_phi=phi_mean[0].cpu().numpy(),  # 形变场均值
        # #     #     var_x=phi_variance[0, 0].cpu().numpy(),  # x方向方差
        # #     #     var_y=phi_variance[0, 1].cpu().numpy(),  # y方向方差
        # #     #     save_path=os.path.join(save_dir1, f"deformation_variance_{current_time}.png")
        # #     # )
        # # ------------------------------------------------

        # alpha_all = torch.stack(alpha_list, dim=0)

        # # 对采样维度（dim=0）求平均 → [B, N, D]
        # alpha_mean = alpha_all.mean(dim=0)

        # # 展平每个样本 → [B, N*D]
        # alpha_vectors = alpha_mean.flatten(start_dim=1)

        # if not save_vis:
        #     return phi_mean, w_src, alpha_vectors

        # ---- Helper: compute magnitude (handles 2D or 3D DVF) ----
        def compute_dvf_magnitude(phi_tensor):
            if phi_tensor.dim() == 3:
                return torch.sqrt(torch.sum(phi_tensor ** 2, dim=0))
            elif phi_tensor.dim() == 4:
                return torch.sqrt(torch.sum(phi_tensor ** 2, dim=0))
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
        # phi_detached = phi.detach().cpu()
        # B = phi_detached.shape[0]

        # for b in range(B):
        #     phi_b = phi_detached[b]

        #     try:
        #         dvf_mag = compute_dvf_magnitude(phi_b)
        #     except:
        #         continue

        #     if dvf_mag.dim() == 2:
        #         vis = normalize_percentile(dvf_mag)
        #         vis_np = vis.numpy()

        #         overlay_name = f"dvf_overlay_{case_name}_b{b}.png"
        #         try:
        #             if tgt is not None and tgt.dim() == 4:
        #                 tgt_img = tgt[b, 0].detach().cpu().numpy()
        #             else:
        #                 tgt_img = None
        #         except:
        #             tgt_img = None

        #         plt.figure(figsize=(6, 6))
        #         if tgt_img is not None:
        #             plt.imshow(tgt_img, cmap="gray")
        #             plt.imshow(vis_np, cmap="jet", alpha=0.32, vmin=0.0, vmax=1.0)
        #         else:
        #             plt.imshow(vis_np, cmap="jet", vmin=0.0, vmax=1.0)

        #         plt.axis("off")
        #         plt.title(f"DVF magnitude (2D) b{b}")
        #         plt.colorbar(label="DVF magnitude")
        #         plt.savefig(os.path.join("photo", overlay_name), dpi=300, bbox_inches="tight")
        #         plt.close()
        #         print(f"[INFO] Saved {overlay_name}")

        #     elif dvf_mag.dim() == 3:
        #         D = dvf_mag.shape[0]
        #         slices = sorted(list({D // 4, D // 2, 3 * D // 4}))

        #         for idx in slices:
        #             slice2d = dvf_mag[idx]
        #             vis = normalize_percentile(slice2d)
        #             vis_np = vis.numpy()

        #             slice_name = f"dvf_b{b}_slice{idx}_{case_name}.png"

        #             try:
        #                 if tgt is not None and tgt.dim() == 5:
        #                     tgt_img = tgt[b, 0, idx].detach().cpu().numpy()
        #                 else:
        #                     tgt_img = None
        #             except:
        #                 tgt_img = None

        #             plt.figure(figsize=(6, 6))
        #             if tgt_img is not None:
        #                 plt.imshow(tgt_img, cmap="gray")
        #                 plt.imshow(vis_np, cmap="jet", alpha=0.32, vmin=0.0, vmax=1.0)
        #             else:
        #                 plt.imshow(vis_np, cmap="jet", vmin=0.0, vmax=1.0)

        #             plt.axis("off")
        #             plt.title(f"DVF slice {idx} (3D)")
        #             plt.colorbar(label="DVF magnitude")
        #             plt.savefig(os.path.join("photo", slice_name), dpi=300, bbox_inches="tight")
        #             plt.close()
        #             print(f"[INFO] Saved {slice_name}")

        return phi_mean, w_src#, alpha_vectors
    
    def reset_var(self):
        """获取所有测试样本的平均方差（标量值）"""
        self.sample_variances = []
        self.test_counter = 0
       
    def get_average_variance(self):
        """获取所有测试样本的平均方差（标量值）"""
        if not self.sample_variances:
            raise ValueError("No test data has been recorded yet.")
        return sum(self.sample_variances) / len(self.sample_variances)

    def get_average_snr(self):
        """获取所有测试样本的平均SNR（向量幅度信噪比）"""
        if not self.sample_variances:
            raise ValueError("No test data has been recorded yet.")
        return sum(self.sample_variances) / len(self.sample_variances)

    def objective(self, src, tgt, use_variance=False, e=0):
        sampling_size = 1
        phi_list = []
        phi_samples = []
        KL_loss_list = []
        for i in range(sampling_size):
            flow, src_s, (pqsalpha, pqdalpha) = self(src, tgt)  # call forward
            # sigma terms
            sigmas = torch.flatten(pqsalpha[1], start_dim=2).permute(0, 2, 1)
            sigmad = torch.flatten(pqdalpha[1], start_dim=2).permute(0, 2, 1)
            sigma = torch.cat((sigmas, sigmad), 1)

            mus = torch.flatten(pqsalpha[0], start_dim=2).permute(0, 2, 1)
            mud = torch.flatten(pqdalpha[0], start_dim=2).permute(0, 2, 1)
            mu = torch.cat((mus, mud), 1)

            phi_list.append(flow)
            phi_samples.append(flow.detach().clone())

            # similarity_loss = self.similarity_loss(src_s, tgt)
            sigma_term = torch.sum(torch.exp(sigma) - sigma, dim=[1, 2])
            smooth_term = self.bending_energy(mu)
            KL_loss = sigma_term * 0.5 + smooth_term
            KL_loss_list.append(KL_loss)

        phi_tensor = torch.stack(phi_samples)
        phi_mean = torch.mean(phi_tensor, dim=0)
        phi_variance = torch.var(phi_tensor, dim=0)
        use_variance = False
        similarity_loss_list = []

        for i in range(sampling_size):
            src_s = self.transformer(src, phi_list[i])
            if use_variance:  # 使用方差控制
                # filename = f"{self.batch_counter}_{i}.png"
                similarity_loss = self.similarity_loss(src_s, tgt, phi_mean, phi_variance, None)

            else:
                # filename = f"{self.batch_counter}_{i}.png"
                similarity_loss = self.similarity_loss(src_s, tgt, k=None)

            similarity_loss_list.append(similarity_loss)
        # self.batch_counter += 1
        similarity_loss_mean = torch.mean(torch.stack(similarity_loss_list, dim=0), dim=0)
        KL_loss_mean = torch.mean(torch.stack(KL_loss_list, dim=0), dim=0)

        # log_var = torch.log(phi_variance)  # [B,2,H,W]
        # log_var_mean = torch.mean(log_var, dim=[1, 2, 3])  # 对整个 batch 取平均

        # snr
        # combined_mean = torch.sqrt(torch.sum(phi_mean ** 2, dim=1, keepdim=True))  # [B,1,H,W]
        # combined_var = torch.sum(phi_variance, dim=1, keepdim=True)
        # snr = combined_mean / (combined_var + 1.5)
        # log_snr = torch.log(snr)
        # log_snr = torch.mean(log_snr, dim=[1, 2, 3])

        # 静态先验
        # bkl_loss = bnn.BKLLoss(reduction='sum', last_layer_only=False)
        # kl_conv = bkl_loss(self)

        # # 动态先验
        # ===== BNN KL =====
        bkl_loss = CustomKLCalculator(reduction='sum', compensation_mode='ratio')
        bkl_loss.set_reference_model(self)
        kl_conv = bkl_loss(self)

        self.similarity_factor = 165000 #147000
        weight_klconv = 1e-8  # 1e-7 # 学习先验:5e-4
        weight_snr = 1 # 1e-2

        # if e >= 50 and (e-50)%50==0:# and (e-2000)%10==0 : # 2000个epoch之后每10次更换一层
        #     self.select_layer = self.encoder.select_layer_for_bnn()
        # if e >= 50:
        #     kl_conv = bkl_loss(self.select_layer)

        # if use_variance:
        #     loss = (similarity_loss_mean + KL_loss_mean / self.similarity_factor + log_var_mean * weight_snr) \
        #            - kl_conv * weight_klconv
        # else:
        #     loss = (similarity_loss_mean + KL_loss_mean / self.similarity_factor) - kl_conv * weight_klconv

        loss = (similarity_loss_mean + KL_loss_mean / self.similarity_factor)# + kl_conv * weight_klconv
        # loss = (similarity_loss_mean + KL_loss_mean / self.similarity_factor - log_snr * weight_snr) + kl_conv * weight_klconv

        return {
            'loss': loss,
            'similarity_loss': similarity_loss_mean,
            'KL_loss': KL_loss_mean / self.similarity_factor,
            'KL_conv': kl_conv,
            #'log_snr': log_snr * weight_snr,
            'loss_VAE': similarity_loss_mean + KL_loss_mean / self.similarity_factor,
            'loss_BNN': kl_conv * weight_klconv
        }

    def test_BNN(self, src, tgt, N=5, sampling_std_scale=0.05, device=None, verbose=True):
        """
        Bayesian inference version.
        For each sample in batch:
            - sample N parameter particles
            - average predictions
        Final outputs keep batch dimension.
        """
        from torch.func import functional_call as func_call
        import numpy as np
        import torch

        if device is None:
            device = src.device

        B = src.shape[0]

        # ------------------------------------------------------------
        # 1) Locate Bayesian parameters (module-based)
        # ------------------------------------------------------------
        dt_mu_names, dt_sigma_names = [], []

        for module_name, module in self.encoder.named_modules():
            if isinstance(module, LearnablePriorBayesConv2d):
                dt_mu_names.append(f"{module_name}.weight_mu")
                dt_sigma_names.append(f"{module_name}.weight_log_sigma")

                if hasattr(module, "bias_mu") and module.bias_mu is not None:
                    dt_mu_names.append(f"{module_name}.bias_mu")
                    dt_sigma_names.append(f"{module_name}.bias_log_sigma")

        dt_mu_names.sort()
        dt_sigma_names.sort()
        params = dict(self.encoder.named_parameters())

        def sample_particle():
            particle = {}
            for mu_name, sigma_name in zip(dt_mu_names, dt_sigma_names):
                mu = params[mu_name].detach()
                log_sigma = params[sigma_name].detach()
                sigma = torch.exp(log_sigma)
                
                # BNN采样：W = μ + α·σ·ε
                scaled_sigma = sigma * sampling_std_scale
                epsilon = torch.randn_like(mu)
                sampled_weight = mu + scaled_sigma * epsilon
                
                # 裁剪防止极端值
                sampled_weight = torch.clamp(sampled_weight, -5.0, 5.0)
                particle[mu_name] = sampled_weight.to(device).requires_grad_(True)
            return particle

        def flatten_particle(p):
            return torch.cat([p[n].reshape(-1) for n in dt_mu_names])

        # ------------------------------------------------------------
        # 2) Per-sample Monte Carlo inference
        # ------------------------------------------------------------
        phi_mean_list = []
        warped_mean_list = []
        mse_list = []
        phi_samples_all = []

        # === FIX: per-sample parameter embedding ===
        p_BNN_list = []

        self.encoder.eval()

        with torch.no_grad():
            for b in range(B):
                src_b = src[b:b+1]
                tgt_b = tgt[b:b+1]

                phi_samples = []
                warped_samples = []
                theta_b = []   # <-- per-sample θ list

                for _ in range(N):
                    p = sample_particle()
                    mapping = {n: p[n] for n in dt_mu_names}

                    pqs, pqd = func_call(self.encoder, mapping, (src_b, tgt_b))

                    salpha = self.encoder.qsalpha.sample_z(*pqs)
                    dalpha = self.encoder.qdalpha.sample_z(*pqd)

                    salpha = torch.flatten(salpha, start_dim=2).permute(0, 2, 1)
                    dalpha = torch.flatten(dalpha, start_dim=2).permute(0, 2, 1)
                    alpha = torch.cat((salpha, dalpha), dim=1)

                    phi = self.decoder(alpha)
                    warped = self.transformer(src_b, phi)

                    phi_samples.append(phi)
                    warped_samples.append(warped)
                    theta_b.append(flatten_particle(p))  # <-- collect θ

                phi_stack = torch.stack(phi_samples, dim=0)      # [N,1,...]
                warped_stack = torch.stack(warped_samples, dim=0)

                phi_mean_b = phi_stack.mean(dim=0)
                warped_mean_b = warped_stack.mean(dim=0)

                phi_mean_list.append(phi_mean_b)
                warped_mean_list.append(warped_mean_b)

                phi_samples_all.append(phi_stack)

                mse = ((warped_mean_b - tgt_b) ** 2).mean().item()
                mse_list.append(mse)

                # === FIX: per-sample θ mean ===
                theta_b = torch.stack(theta_b, dim=0)     # [N, D]
                p_BNN_list.append(theta_b.mean(dim=0))    # [D]

        # ------------------------------------------------------------
        # 3) Stack batch results
        # ------------------------------------------------------------
        phi_mean = torch.cat(phi_mean_list, dim=0).to(device)
        # pred_mean = torch.cat(warped_mean_list, dim=0).to(device)

        # # ------------------------------------------------------------
        # # 4) Uncertainty
        # # ------------------------------------------------------------
        # phi_tensor = torch.cat(phi_samples_all, dim=1)  # [N,B,...]
        # epistemic_var = phi_tensor.var(dim=0)

        # sigma_est = np.sqrt(np.mean(mse_list))
        # total_var = epistemic_var + sigma_est ** 2
        # total_std = torch.sqrt(torch.clamp(total_var, min=1e-6)).to(device)

        # # ------------------------------------------------------------
        # # 5) NLPD
        # # ------------------------------------------------------------
        # nlpd_list = []
        # for mse in mse_list:
        #     log_p = -mse / (2 * sigma_est ** 2) - 0.5 * np.log(2 * np.pi * sigma_est ** 2)
        #     nlpd_list.append(-log_p)

        # nlpd_mean = float(np.mean(nlpd_list))

        # # ------------------------------------------------------------
        # # 6) ECE
        # # ------------------------------------------------------------
        # coverage_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
        #                 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]

        # z = ((tgt - pred_mean) / total_std).flatten().cpu().numpy()
        # observed, errors = [], []

        # for c in coverage_levels:
        #     z_critical = float(torch.erfinv(torch.tensor(c)) * np.sqrt(2))
        #     obs = np.mean(np.abs(z) <= z_critical)
        #     observed.append(obs)
        #     errors.append(abs(obs - c))

        # ece = float(np.mean(errors))
        # mce = float(np.max(errors))

        # # ------------------------------------------------------------
        # # 7) Diversity (parameter space) — 保留原逻辑
        # # ------------------------------------------------------------
        # particles = [sample_particle() for _ in range(N)]
        # theta = torch.stack([flatten_particle(p) for p in particles])

        # particle_variance = float(theta.var(dim=0).mean().item())
        # pairwise = [
        #     torch.norm(theta[i] - theta[j]).item()
        #     for i in range(N) for j in range(i + 1, N)
        # ]
        # pairwise_mean = float(np.mean(pairwise)) if pairwise else 0.0

        # results = {
        #     "nlpd_mean": nlpd_mean,
        #     "ece": ece,
        #     "particle_variance": particle_variance,
        #     "pairwise_distance": pairwise_mean,
        # }

        # # ------------------------------------------------------------
        # # 8) t-SNE embedding (per-sample, batch-sized)  ✅ FIXED
        # # ------------------------------------------------------------
        # p_BNN = torch.stack(p_BNN_list, dim=0)  # [B, D]

        # cb_BNN = {
        #     "confidence": coverage_levels,
        #     "observed": observed,
        #     "ece": ece,
        # }

        # # ------------------------------------------------------------
        # # 9) bookkeeping
        # # ------------------------------------------------------------
        # eps = torch.tensor(1e-8, device=phi_mean.device)
        # # 向量模长 ||E[φ]||
        # combined_mean = torch.sqrt(
        #     torch.sum(phi_mean ** 2, dim=1) + eps
        # )  # [B, H, W]

        # # 标准差 sqrt(Σ Var)
        # combined_std = torch.sqrt(
        #     torch.sum(epistemic_var, dim=1) + eps
        # )  # [B, H, W]

        # snr_map = combined_mean / (combined_std + eps)  # [B, H, W]

        # for b in range(B):
        #     sample_snr_mean = snr_map[b].mean()
        #     self.sample_variances.append(sample_snr_mean.item())

        # self.test_counter += B

        return phi_mean#, results, p_BNN, cb_BNN

    def test_with_svgd(self, src, tgt, N=5, steps=20, lr=0.1, 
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
        import torch.nn.functional as F
        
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
        for module_name, module in self.encoder.named_modules():
            if isinstance(module, LearnablePriorBayesConv2d):
                # weight
                dt_mu_names.append(f"{module_name}.weight_mu")
                dt_sigma_names.append(f"{module_name}.weight_log_sigma")

                # bias（如果有）
                if hasattr(module, "bias_mu"):
                    dt_mu_names.append(f"{module_name}.bias_mu")
                    dt_sigma_names.append(f"{module_name}.bias_log_sigma")
        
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
        
        # 粒子维度信息
        # flat_particles = torch.stack(
        #     [flatten_particle(p) for p in particles], dim=0
        # )
        # print("shape:",flat_particles.shape)
                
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
                        
                        loss = (weighted_sim + bend_vals).mean() * 1000 # 1000
                        log_likelihood = -loss
                        
                        # # scalarize
                        # sim_term = weighted_sim.mean()
                        # bend_term = bend_vals.mean()

                        # params = [particle[name] for name in dt_mu_names]

                        # # sim gradient
                        # grad_sim = torch.autograd.grad(
                        #     sim_term,
                        #     params,
                        #     retain_graph=True,
                        #     create_graph=False,
                        #     allow_unused=True
                        # )

                        # # bend gradient
                        # grad_bend = torch.autograd.grad(
                        #     bend_term,
                        #     params,
                        #     retain_graph=True,
                        #     create_graph=False,
                        #     allow_unused=True
                        # )

                        # def grad_norm(grads):
                        #     return torch.sqrt(
                        #         sum((g.detach() ** 2).sum() for g in grads if g is not None)
                        #     ).item()

                        # sim_norm = grad_norm(grad_sim)
                        # bend_norm = grad_norm(grad_bend)
                        # ratio = bend_norm / (sim_norm + 1e-12)

                        # print(
                        #     f"[LIKELIHOOD GRAD DEBUG] "
                        #     f"sim_grad_norm={sim_norm:.6f}, "
                        #     f"bend_grad_norm={bend_norm:.6f}, "
                        #     f"ratio(bend/sim)={ratio:.6f}"
                        # )
    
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
                        weight_log_prior =1e-7 # 1e-5
                        log_joint = log_likelihood + log_prior * weight_log_prior
                        
                        # params = [particle[name] for name in dt_mu_names]

                        # # log_likelihood 梯度
                        # grad_ll = torch.autograd.grad(
                        #     log_likelihood,
                        #     params,
                        #     retain_graph=True,
                        #     create_graph=False,
                        #     allow_unused=True
                        # )

                        # # log_prior 梯度
                        # grad_lp = torch.autograd.grad(
                        #     log_prior,
                        #     params,
                        #     retain_graph=True,
                        #     create_graph=False,
                        #     allow_unused=True
                        # )

                        # def grad_mean(grads):
                        #     valid = [g.abs().mean() for g in grads if g is not None]
                        #     if len(valid) == 0:
                        #         return 0.0
                        #     return torch.stack(valid).mean().item()

                        # ll_mean = grad_mean(grad_ll)
                        # lp_mean = grad_mean(grad_lp)

                        # print(
                        #     f"[LOG-JOINT GRAD DEBUG] "
                        #     f"log_likelihood_grad_mean={ll_mean:.6f}, "
                        #     f"log_prior_grad_mean={lp_mean:.6f}, "
                        #     f"ratio(prior/like)={lp_mean / (ll_mean + 1e-12):.6f}"
                        # )
                        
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
                        
                        # if verbose and step % max(1, steps // 5) == 0:
                        #     import matplotlib.pyplot as plt
                        #     import os
                        #     import numpy as np

                        #     grad_cpu = grad_flat.detach().cpu().numpy()

                        #     save_dir = "svgd_gradients_last"
                        #     os.makedirs(save_dir, exist_ok=True)

                        #     # ===================== 核心修改 =====================
                        #     x_range = (-0.25, 0.25)

                        #     # 可选：裁剪极端梯度，避免 log-scale 下视觉失真
                        #     grad_vis = np.clip(grad_cpu, x_range[0], x_range[1])
                        #     # ====================================================

                        #     plt.figure(figsize=(6, 4))
                        #     plt.hist(
                        #         grad_vis,
                        #         bins=500,
                        #         range=x_range,      # ← 横坐标强制统一
                        #         density=True
                        #     )
                        #     plt.yscale("log")
                        #     plt.xlim(x_range)      # ← 视觉上也锁死

                        #     plt.title(
                        #         f"SVGD Gradient Histogram\n"
                        #         f"step={step}, particle={idx}, "
                        #         f"|g|_mean={abs(grad_cpu).mean():.2e}"
                        #     )
                        #     plt.xlabel("Gradient value")
                        #     plt.ylabel("Density (log scale)")
                        #     plt.grid(True, alpha=0.3)

                        #     plt.savefig(
                        #         os.path.join(save_dir, f"grad_hist_step{step}_p{idx}.png"),
                        #         dpi=300,
                        #         bbox_inches="tight"
                        #     )
                        #     plt.close()
                        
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

            # ================================================================================
            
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

            # # === 计算能量占比 (explained variance) ===
            # explained_variance = (S ** 2) / torch.sum(S ** 2)
            # cumulative_energy = torch.cumsum(explained_variance, dim=0)

            # print("\n📌 PCA能量贡献情况：")
            # for i in range(min(20, len(S))):   # 只打印前20维，太多没必要
            #     print(f"Component {i+1:02d}:  Explained={explained_variance[i]:.4f},  Cumulative={cumulative_energy[i]:.4f}")

            # # Optional: 直接输出选择 proj_dim 后的能量覆盖率
            # proj_energy = cumulative_energy[proj_k-1].item()
            # print(f"\n🔥 选取前 {proj_k} 个主成分后保留能量比例: {proj_energy:.4f}\n")
            
            # ---------- 自适应带宽 ----------
            if (sq_dists > 0).any():
                median_sq = torch.median(sq_dists[sq_dists > 0])
                h = median_sq #/ (2.0 * math.log(N + 1.0) + 1e-8)
                h = max(h.item(), 1e-6)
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
            
            
            # def print_stats(name, tensor):
            #     vals = tensor.detach().cpu().flatten()
            #     print(
            #         f"{name}: "
            #         f"mean={vals.mean().item():.6f}, "
            #         f"min={vals.min().item():.6f}, "
            #         f"max={vals.max().item():.6f}"
            #     )
            
            # with torch.no_grad():
            #     # L2 norm per particle
            #     attract_norm = attract_term.norm(dim=1)      # [N]
            #     repulse_norm = repulse_term.norm(dim=1)      # [N]
            #     phi_norm     = phi_svgd.norm(dim=1)           # [N]

            #     print(f"\n[SVGD DEBUG] Step {step}")
            #     print_stats("Attract term norm", attract_norm)
            #     print_stats("Repulse term norm", repulse_norm)
            #     print_stats("Phi (total) norm", phi_norm)

            #     ratio = repulse_norm / (attract_norm + 1e-12)
            #     print_stats("Repulse / Attract ratio", ratio)
                
            # ============================(4) Neural Learnable Kernel ===========================
            # if not hasattr(self, "neural_kernel_net"):
            #     self.neural_kernel_net = nn.Sequential(
            #         nn.Linear(theta.shape[-1], theta.shape[-1] // 2),
            #         nn.ReLU(),
            #         nn.Linear(theta.shape[-1] // 2, theta.shape[-1] // 2),
            #         nn.ReLU(),
            #         nn.Linear(theta.shape[-1] // 2, theta.shape[-1])
            #     ).to(device)

            # # ---- Create optimizer only once ----
            # if not hasattr(self, "kernel_optimizer"):
            #     self.kernel_optimizer = torch.optim.Adam(self.neural_kernel_net.parameters(), lr=1e-4)

            # # ---- Clone → enable gradient ----
            # theta_for_kernel = theta.clone().detach().requires_grad_(True)

            # # ---- Forward Feature ----
            # phi = self.neural_kernel_net(theta_for_kernel)          # shape: [N, D]
            # phi = F.normalize(phi, p=2, dim=-1)                    # cosine kernel trick

            # # ---- Compute Kernel ----
            # K = phi @ phi.T                                        # cosine similarity matrix
            # K = K + torch.eye(N, device=device) * 1e-6             # numerical stability

            # # ---- Compute Full SVGD Gradient Same as Your Structure ----
            # grad_kernel_term = torch.zeros_like(theta)

            # for i in range(N):

            #     # First term: attraction (kernel-weighted gradient)
            #     attraction_term = (K[i].unsqueeze(-1) * grads_stack).sum(dim=0)

            #     # Gradient of kernel wrt particles
            #     grad_phi_i = torch.autograd.grad(
            #         outputs=phi[i],
            #         inputs=theta_for_kernel,
            #         grad_outputs=torch.ones_like(phi[i]),
            #         retain_graph=True,
            #         create_graph=False
            #     )[0]

            #     repulsion_term = grad_phi_i.sum(dim=0)  # repulsive term

            #     grad_kernel_term[i] = attraction_term + repulsion_term


            # # ---- Final SVGD update direction ----
            # phi_svgd = grad_kernel_term / N

            # # ---- Kernel training objective (detach particle gradient so only kernel learns) ----
            # kernel_loss = -(phi_svgd.detach() * phi).mean()

            # self.kernel_optimizer.zero_grad()
            # kernel_loss.backward()
            # self.kernel_optimizer.step()

            
            # # ---- Release autograd graph ----
            # phi_svgd = phi_svgd.detach()
            # phi = phi.detach()
            # theta_for_kernel = theta_for_kernel.detach()
            # grads_stack = grads_stack.detach()

            # for p in particles:
            #     for k in p:
            #         p[k] = p[k].detach().requires_grad_(True)

            # # 2. 清空中间变量引用
            # del grads_stack, theta_for_kernel,theta,K,kernel_loss,grad_kernel_term
            # torch.cuda.empty_cache()
            # gc.collect()
 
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
                    # salpha = self.encoder.qsalpha.sample_z(*pqsalpha)
                    # dalpha = self.encoder.qdalpha.sample_z(*pqdalpha)
                    
                    salpha = torch.flatten(salpha, start_dim=2).permute(0, 2, 1)
                    dalpha = torch.flatten(dalpha, start_dim=2).permute(0, 2, 1)
                    alpha = torch.cat((salpha, dalpha), 1)
                    # alpha_list[i].append(alpha.detach().cpu())
                    
                    phi = self.decoder(alpha)
                    warped = self.transformer(src_b, phi)
                    score = self.similarity_loss(warped, tgt_b).mean().item()
                    
                    local_phi_samples.append(phi.detach().clone())
                    local_scores.append(score)
                    
                    # for _ in range(n_alpha_samples):
                    #     salpha_sample = self.encoder.qsalpha.sample_z(*pqsalpha)
                    #     dalpha_sample = self.encoder.qdalpha.sample_z(*pqdalpha)

                    #     salpha_s = torch.flatten(salpha_sample, start_dim=2).permute(0, 2, 1)
                    #     dalpha_s = torch.flatten(dalpha_sample, start_dim=2).permute(0, 2, 1)
                    #     alpha_s = torch.cat((salpha_s, dalpha_s), dim=1)

                    #     phi_s = self.decoder(alpha_s)
                    #     warped_s = self.transformer(src_b, phi_s)

                    #     mse = ((warped_s - tgt_b) ** 2).mean().item()
                    #     batch_mse.append(mse)
                    #     all_mse_values.append(mse)
                        
                    #     batch_warped_samples.append(warped_s.clone())
                    
                    del pqsalpha, pqdalpha, salpha, dalpha, alpha, phi, warped
                        
                # ================= 选最优 φ =================
                best_idx = np.argmin(local_scores)
                best_idx_list.append(best_idx)
                phi_best_b = local_phi_samples[best_idx]
                phi_samples.append(phi_best_b)
                
                # ================= NLPD 计算 =================
                # if len(batch_mse) > 0:
                #     sigma = np.sqrt(np.mean(batch_mse))
                #     sigma = max(sigma, 1e-6)

                #     log_probs_per_pixel = torch.tensor([
                #         -mse / (2 * sigma**2) - 0.5 * np.log(2 * np.pi * sigma**2)
                #         for mse in batch_mse
                #     ])

                #     M = len(batch_mse)
                #     log_pred_per_pixel = torch.logsumexp(log_probs_per_pixel, dim=0) - np.log(M)
                #     nlpd = -log_pred_per_pixel.item()
                #     nlpd_per_sample.append(nlpd)
                
                # ================= Calibration 计算（修正版）=================
                # if len(batch_warped_samples) > 1:
                #     warped_stack = torch.stack(batch_warped_samples, dim=0)
                    
                #     # 预测分布的均值和方差
                #     pred_mean = warped_stack.mean(dim=0).to(device)
                #     pred_var = warped_stack.var(dim=0)
                    
                #     # Aleatoric 从 MSE 估计
                #     sigma_batch = np.sqrt(np.mean(batch_mse))
                #     aleatoric_var = sigma_batch ** 2
                    
                #     # Total = Epistemic + Aleatoric（标准公式，不调整）
                #     total_var = pred_var + aleatoric_var
                #     total_std = torch.sqrt(torch.clamp(total_var, min=1e-6)).to(device)
                    
                #     # Z-score（标准公式）
                #     z_score = (tgt_b - pred_mean) / total_std
                    
                #     all_z_scores.append(z_score.flatten().cpu())
                                    
                #     del warped_stack, pred_mean, pred_var, total_var, total_std, z_score
                
                # for ws in batch_warped_samples:
                #     del ws
                # del batch_warped_samples
                    
                # if verbose:
                #     print(f"   ✅ Case {b}: best sample {best_idx} (score={local_scores[best_idx]:.6f})")

        if was_training:
            self.encoder.train()

        phi_batch = torch.cat(phi_samples, dim=0) # 返回的形变场
        
        # 收集T- SNE
        # alpha_tensor = torch.stack([torch.stack(x, dim=0) for x in alpha_list], dim=0)
        # alpha_tensor = alpha_tensor.squeeze(2)  # [N,B,164,2]

        # alpha_best_per_sample = torch.stack([
        #     alpha_tensor[best_idx_list[b], b]
        #     for b in range(len(best_idx_list))
        # ], dim=0)  # -> [B,164,2]

        # alpha_vectors = alpha_best_per_sample.flatten(start_dim=1)  # -> [B,328]
        # print("alpha_vectors:", alpha_vectors.shape)

        # ==================== 粒子方差 & Pairwise Distance ====================
        # particle_variance = None
        # pairwise_distance = None

        # # ===== 粒子参数空间多样性（核心指标）=====
        # if len(particles) > 1:
        #     # 将所有粒子参数 flatten 成 vector
        #     def flatten_particle(p_dict):
        #         return torch.cat([p_dict[name].reshape(-1) for name in dt_mu_names])
            
        #     theta = torch.stack([flatten_particle(p) for p in particles])  # [N, D_param]
            
        #     # ---- 粒子参数方差（Epistemic Uncertainty in Parameter Space）----
        #     particle_variance = float(theta.var(dim=0).mean().item())
            
        #     # ---- 粒子参数 Pairwise Distance ----
        #     N_particles = theta.shape[0]
        #     dists = []
        #     for i in range(N_particles):
        #         for j in range(i + 1, N_particles):
        #             d = torch.norm(theta[i] - theta[j], p=2).item()
        #             dists.append(d)
            
        #     pairwise_distance = float(np.mean(dists)) if dists else 0.0
        #     pairwise_distance_std = float(np.std(dists)) if dists else 0.0
            
        #     del theta

        # # T-SNE
        # p_SVGD = torch.stack(
        #     [flatten_particle(p).detach().cpu() for p in particles],
        #     dim=0
        # )  
        
        # # ==================== 计算 Calibration 指标 ====================
        # calibration_results = {}
        # if len(all_z_scores) > 0:
        #     all_z = torch.cat(all_z_scores, dim=0).numpy()

        #     # Filter invalid values
        #     all_z = all_z[np.isfinite(all_z)]

        #     observed = []
        #     error_list = []

        #     for level in coverage_levels:
        #         z_critical = float(torch.erfinv(torch.tensor(level)) * np.sqrt(2))
        #         obs = np.mean(np.abs(all_z) <= z_critical)
        #         observed.append(float(obs))
        #         error_list.append(abs(level - obs))

        #     ece = float(np.mean(error_list))
        #     mce = float(np.max(error_list))

            
        #     # 判断状态
        #     avg_observed = np.mean(observed)
        #     avg_expected = np.mean(coverage_levels)
        #     if avg_observed < avg_expected - 0.05:
        #         confidence_status = "overconfident"
        #     elif avg_observed > avg_expected + 0.05:
        #         confidence_status = "underconfident"
        #     else:
        #         confidence_status = "well-calibrated"
            
        #     calibration_results = {
        #         "ece": float(ece),

        #     }

        # nlpd_results = {
        #     "nlpd_mean": float(np.mean(nlpd_per_sample)) if nlpd_per_sample else float('nan'),
        #     "sigma_estimated": float(np.mean(all_mse_values)**0.5) if all_mse_values else float('nan'),
        # }

        # results = {
        #     **nlpd_results,
        #     **calibration_results,
        #     "particle_variance": particle_variance,
        #     "pairwise_distance": pairwise_distance,  
        # }
        
        # cb_SVGD = {
        #     "confidence": coverage_levels,     # [0.5, 0.682, 0.90, ...]
        #     "observed": observed,     # 模型实际覆盖比例
        #     "ece": ece,                        # 标记文本
        # }

        # stats = self.compute_diversity_both_spaces(particles, dt_mu_names, device, proj_dim=5)
        
        
        # 返回值：形变场，统计结果，粒子统计，T-SNE，calibration plot
        return phi_batch#, results, p_SVGD, pr_SVGD, cb_SVGD
    
    
    def _plot_deformation_variance(self, src, var_x, var_y, save_path, global_max=None):
        """绘制合并方差热图叠加在原图上，含colorbar，使用全局最大值统一归一化所有图像"""
        import matplotlib.pyplot as plt
        import numpy as np

        # 原图背景（转为灰度）
        bg_src = src if len(src.shape) == 2 else src.mean(axis=0)

        # 合并方差幅度
        var_magnitude = np.sqrt(var_x ** 2 + var_y ** 2)

        # 如果没有提供全局最大值，则使用当前数据的最大值
        if global_max is None:
            global_max = var_magnitude.max()

        # 使用全局最大值归一化方差幅度到 [0, 1]
        normalized_var = var_magnitude / global_max

        # 使用归一化后的方差值作为透明度（0~0.8范围）
        alpha = np.clip(normalized_var * 0.8, 0, 0.8)

        # 绘图，colorbar范围固定为0~1
        plt.figure(figsize=(7, 6))
        plt.imshow(bg_src, cmap='gray')
        im = plt.imshow(normalized_var, cmap='viridis', alpha=alpha, vmin=0, vmax=1)
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved normalized heatmap to {save_path} (global_max={global_max:.4f})")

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
        Args:
            reduction: 'sum' 或 'mean'
            compensation_mode: 'ratio' (参数比例补偿) 或 'none' (不补偿)
            reference_model: 用于计算总参数量的参考模型（整个网络）
        """
        self.reduction = reduction
        self.compensation_mode = compensation_mode
        self._layer_param_cache = {}  # 缓存每层的参数数量
        self._total_bnn_params = 0  # 固定的总BNN参数量

        if reference_model is not None:
            self._calculate_total_bnn_params(reference_model)

    def _calculate_total_bnn_params(self, model):
        """计算并缓存总的BNN参数量（只计算一次）"""
        self._total_bnn_params = 0
        for name, m in model.named_modules():
            if isinstance(m, LearnablePriorBayesConv2d):
                num_params = m.weight_mu.numel()
                if m.bias_mu is not None:
                    num_params += m.bias_mu.numel()
                self._total_bnn_params += num_params

        # print(f"Total BNN parameters calculated: {self._total_bnn_params:,}")

    def set_reference_model(self, model):
        """设置参考模型（用于计算总参数量）"""
        self._calculate_total_bnn_params(model)

    def _update_param_cache(self, model):
        """更新参数缓存"""
        self._layer_param_cache.clear()

        for name, m in model.named_modules():
            if isinstance(m, LearnablePriorBayesConv2d):
                num_params = m.weight_mu.numel()
                if m.bias_mu is not None:
                    num_params += m.bias_mu.numel()
                self._layer_param_cache[name] = num_params

    def __call__(self, model):
        # 更新参数缓存
        self._update_param_cache(model)

        total_kl = torch.tensor(0.0)
        sampling_params = 0

        # 计算采样层的KL散度
        for name, m in model.named_modules():
            if isinstance(m, LearnablePriorBayesConv2d) and m.use_sampling:
                kl = m.kl_divergence()
                num_params = self._layer_param_cache[name]

                if num_params > 0:
                    normalized_kl = kl / num_params
                    total_kl = total_kl + normalized_kl
                    sampling_params += num_params

        # 应用补偿机制
        if self.compensation_mode == 'ratio' and sampling_params > 0 and self._total_bnn_params > 0:
            param_ratio = self._total_bnn_params / sampling_params

            # print(f"Original KL:{total_kl:.10f}, KL Compensation: {sampling_params}/{self._total_bnn_params} params active, ratio={param_ratio:.2f}")

            total_kl = total_kl * param_ratio

            # 打印补偿信息（可选）

        # 应用reduction
        if self.reduction == 'mean':
            num_sampling_layers = sum(1 for name, m in model.named_modules()
                                      if isinstance(m, LearnablePriorBayesConv2d) and m.use_sampling)
            if num_sampling_layers > 0:
                total_kl = total_kl / num_sampling_layers

        return total_kl

    def get_total_params(self):
        """获取总BNN参数量"""
        return self._total_bnn_params

class BNNLayerSelectionLogger:
    def __init__(self, log_dir='./logs'):
        """
        BNN层选择记录器
        
        Args:
            log_dir: 日志保存目录
        """
        self.log_dir = log_dir
        self.selected_layers = []  # 记录选择的层名称
        self.prior_precisions = []  # 记录对应的先验精度
        self.epochs = []  # 记录对应的epoch

        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)

        # 生成日志文件名（包含时间戳）
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f'bnn_layer_selection_{timestamp}.txt')

    def log_selection(self, epoch, layer_name, prior_precision):
        """
        记录一次层选择
        
        Args:
            epoch: 当前epoch
            layer_name: 选择的层名称
            prior_precision: 该层的平均先验精度
        """
        self.epochs.append(epoch)
        self.selected_layers.append(layer_name)
        self.prior_precisions.append(prior_precision)

        # 同时打印到控制台
        print(f"Epoch {epoch} - Selected BNN layer: {layer_name}")
        print(f"Average prior precision: {prior_precision:.12f}")

    def save_to_file(self):
        """保存记录到文件"""
        with open(self.log_file, 'w') as f:
            # 写入标题
            f.write("BNN Layer Selection Log\n")
            f.write("=" * 60 + "\n")
            f.write(f"Total selections: {len(self.selected_layers)}\n")
            f.write(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")

            # 写入详细记录
            f.write(f"{'Epoch':<10} {'Layer Name':<30} {'Prior Precision':<20}\n")
            f.write("-" * 60 + "\n")

            for epoch, layer, precision in zip(self.epochs, self.selected_layers, self.prior_precisions):
                f.write(f"{epoch:<10} {layer:<30} {precision:<20.6f}\n")

            # 写入统计信息
            f.write("\n" + "=" * 60 + "\n")
            f.write("Statistics:\n")
            f.write("-" * 60 + "\n")

            # 统计每个层被选择的次数
            layer_counts = {}
            for layer in self.selected_layers:
                layer_counts[layer] = layer_counts.get(layer, 0) + 1

            f.write("\nLayer selection frequency:\n")
            for layer, count in sorted(layer_counts.items(), key=lambda x: x[1], reverse=True):
                percentage = (count / len(self.selected_layers)) * 100
                f.write(f"  {layer}: {count} times ({percentage:.1f}%)\n")

            # 计算平均精度
            if self.prior_precisions:
                avg_precision = sum(self.prior_precisions) / len(self.prior_precisions)
                max_precision = max(self.prior_precisions)
                min_precision = min(self.prior_precisions)

                f.write(f"\nPrior precision statistics:\n")
                f.write(f"  Average: {avg_precision:.6f}\n")
                f.write(f"  Maximum: {max_precision:.6f}\n")
                f.write(f"  Minimum: {min_precision:.6f}\n")

        print(f"\nLog saved to: {self.log_file}")

    def get_summary(self):
        """获取当前记录的摘要"""
        if not self.selected_layers:
            return "No selections recorded yet."

        summary = {
            'total_selections': len(self.selected_layers),
            'unique_layers': len(set(self.selected_layers)),
            'avg_precision': sum(self.prior_precisions) / len(self.prior_precisions),
            'most_selected': max(set(self.selected_layers), key=self.selected_layers.count)
        }
        return summary
