import datetime
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
from torch.distributions import Normal





class LocalCrossCorrelation2D(nn.Module):
    def __init__(self, win=[9, 9]):
        """Initialize the Local Cross Correlation (LCC) model for 2D images

        Args:
            win (list, optional): the size of the local windows. Defaults to [9, 9].
        """
        super(LocalCrossCorrelation2D, self).__init__()
        self.win = win

    def set(self, win):
        self.win = win

    def forward(self, I: torch.Tensor, J: torch.Tensor, phi_mean=None, phi_variance=None, k=None) -> torch.Tensor:
        """Push two images I and J through LCC2D block

        Args:
            I (torch.Tensor): A batch of 2D images with the shape of [BxCxHxW]
            J (torch.Tensor): Another batch of 2D images with the shape of [BxCxHxW]

        Returns:
            torch.Tensor: The results of LCC with the shape of [Bx1]
        """
        I2 = I * I
        J2 = J * J
        IJ = I * J

        sum_filter = torch.ones([1, 1, self.win[0], self.win[1]],
                                device=I.device)

        I_sum = F.conv2d(I, sum_filter, padding=self.win[0] // 2)
        J_sum = F.conv2d(J, sum_filter, padding=self.win[0] // 2)
        I2_sum = F.conv2d(I2, sum_filter, padding=self.win[0] // 2)
        J2_sum = F.conv2d(J2, sum_filter, padding=self.win[0] // 2)
        IJ_sum = F.conv2d(IJ, sum_filter, padding=self.win[0] // 2)

        win_size = self.win[0] * self.win[1]
        # Average image intensity.
        u_I = I_sum / win_size
        u_J = J_sum / win_size

        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size

        # Here we filter the zero-value background to avoid NaN
        non_zero = I_var * J_var > np.power(np.e, -15)
        zero = I_var * J_var <= np.power(np.e, -15)
        cross = non_zero * cross + zero
        I_var = non_zero * I_var + zero
        J_var = non_zero * J_var + zero

        cc = cross * cross / (I_var * J_var + np.power(np.e, -15))

        # Pay attention on this term, this term is not traditional LCC
        # and this term is new LCC based on traditional LCC, which is
        # 1 - LCC.

        if phi_variance is not None and phi_mean is not None:
            combined_mean = torch.sqrt(torch.sum(phi_mean ** 2, dim=1, keepdim=True))  # [B,1,H,W]
            combined_var = torch.sum(phi_variance, dim=1, keepdim=True)  # [B,1,H,W]
            # # print("mean:", combined_mean.mean())
            # # print("var:", combined_var.mean())
            snr = combined_mean / (combined_var + 1.5)  # [B,1,H,W]
            # # snr_min = snr.amin(dim=[2, 3], keepdim=True).squeeze()
            # # snr_max = snr.amax(dim=[2, 3], keepdim=True).squeeze()
            # # print(snr_min)
            # # print(snr_max)

            # # 画热图
            # snr_single = snr[0, 0].detach().cpu().numpy()  # Shape: [H, W]
            #
            # # 创建保存目录
            # os.makedirs('photo', exist_ok=True)
            #
            # # 生成带时间戳的文件名
            # # timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            # # filename = f"photo/snr_heatmap_{timestamp}.png"
            # filename = f"photo/{k}.png"
            #
            # # 创建并保存热图
            # plt.figure(figsize=(10, 8))
            # plt.imshow(snr_single, cmap='hot', interpolation='nearest')
            # plt.colorbar(label='SNR Value')
            # plt.title('SNR Heatmap')
            # plt.axis('off')
            #
            # # 保存图像
            # plt.savefig(filename, bbox_inches='tight', dpi=300)
            # plt.close()  # 关闭图形，避免内存泄漏

            one_minus_cc = 1 - cc
            # # 将 SNR 作用在 (1 - LCC) 上
            weighted_one_minus_cc = one_minus_cc * snr
            return torch.mean(weighted_one_minus_cc, dim=[1, 2, 3])

        # if k is not None:
        #     os.makedirs('photo', exist_ok=True)
        #
        #     img = I[0].detach().cpu()
        #     cc_map = cc[0, 0].detach().cpu().numpy()
        #
        #     # 归一化与格式转换
        #     if img.max() > 1:
        #         img = img / 255.0
        #     img = img.permute(1, 2, 0).numpy()
        #
        #     # 创建红色热图（更醒目的颜色）
        #     heatmap = np.zeros((*cc_map.shape, 4))
        #     heatmap[..., 0] = np.clip(cc_map * 1.2, 0, 1)  # 增强红色通道（1.2倍增益）
        #     heatmap[..., 3] = cc_map * 0.7  # 透明度与CC值相关
        #
        #     plt.figure(figsize=(10, 8))
        #     plt.imshow(img, cmap='gray' if img.shape[-1] == 1 else None)
        #     plt.imshow(heatmap, alpha=0.8)  # 高透明度叠加
        #     plt.title('Red-Overlay CC Heatmap' if heatmap[..., 0].any() else 'Green-Overlay CC Heatmap')
        #     plt.axis('off')
        #
        #     filename = f"photo/{k}.png"
        #     plt.savefig(filename, bbox_inches='tight', dpi=300)
        #     plt.close()

        return -1.0 * torch.mean(cc, dim=[1, 2, 3]) + 1


class WeightedLocalCrossCorrelation2D(nn.Module):
    def __init__(self, alpha=0.02, win=[9, 9]):
        """Initialize the WeightedL Local Cross Correlation (WLCC) model for 2D images

        Args:
            alpha (float, optional): The factor of the WLCC. Defaults to 0.02.
            win (list, optional): the size of the local windows. Defaults to [9, 9].
        """
        super(WeightedLocalCrossCorrelation2D, self).__init__()
        self.win = win
        self.normal = Normal(0, alpha, validate_args=None)

    def set(self, alpha, win):
        self.win = win
        self.normal = Normal(0, alpha, validate_args=None)

    def forward(self, I: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        """Push two images I and J through WLCC2D block

        Args:
            I (torch.Tensor): A batch of 2D images with the shape of [BxCxHxW]
            J (torch.Tensor): Another batch of 2D images with the shape of [BxCxHxW]

        Returns:
            torch.Tensor: The results of LCC with the shape of [Bx1]
        """
        I2 = I * I
        J2 = J * J
        IJ = I * J

        sum_filter = torch.ones([1, 1, self.win[0], self.win[1]],
                                device=I.device)

        I_sum = F.conv2d(I, sum_filter, padding=self.win[0] // 2)
        J_sum = F.conv2d(J, sum_filter, padding=self.win[0] // 2)
        I2_sum = F.conv2d(I2, sum_filter, padding=self.win[0] // 2)
        J2_sum = F.conv2d(J2, sum_filter, padding=self.win[0] // 2)
        IJ_sum = F.conv2d(IJ, sum_filter, padding=self.win[0] // 2)

        win_size = self.win[0] * self.win[1]

        u_I = I_sum / win_size
        u_J = J_sum / win_size

        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size

        # Here we filter the zero-value background to avoid NaN
        non_zero = I_var * J_var > np.power(np.e, -15)
        zero = I_var * J_var <= np.power(np.e, -15)
        cross = non_zero * cross + zero
        I_var = non_zero * I_var + zero
        J_var = non_zero * J_var + zero

        cc = cross * cross / (I_var * J_var + np.power(np.e, -15))

        # calculating weight according the intensity difference
        P = self.normal.log_prob(torch.abs(I - J)).exp()
        weight = P / self.normal.log_prob(0).exp()

        dccp = weight + cc * (1 - weight)

        return -1.0 * torch.mean(dccp, dim=[1, 2, 3]) + 1
