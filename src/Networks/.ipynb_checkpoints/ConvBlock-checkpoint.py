from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat, einsum
from typing import Optional

class BayesConv1dLRT(nn.Module):
    """
    一维卷积版的贝叶斯层（带 Local Reparameterization Trick）
    支持：
        - 参数级别后验：weight_mu, weight_log_sigma
        - 可学习先验：weight_prior_mu, weight_prior_log_precision
        - 输出端采样（LRT）
        - KL散度计算
    """
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, groups=1, bias=True, track_stats=False):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.use_sampling = True
        self.track_stats = track_stats # 控制是否记录统计量

        # ---------- 后验参数 ----------
        self.weight_mu = nn.Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size))
        self.weight_log_sigma = nn.Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size))

        # ---------- 可学习先验 ----------
        self.weight_prior_mu = nn.Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size))
        self.weight_prior_log_precision = nn.Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size))

        if bias:
            self.bias_mu = nn.Parameter(torch.Tensor(out_channels))
            self.bias_log_sigma = nn.Parameter(torch.Tensor(out_channels))
            self.bias_prior_mu = nn.Parameter(torch.Tensor(out_channels))
            self.bias_prior_log_precision = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_log_sigma', None)
            self.register_parameter('bias_prior_mu', None)
            self.register_parameter('bias_prior_log_precision', None)

        self.reset_parameters()
        
        # 记录最近一次输出的统计量
        self.last_mean = None
        self.last_var = None

    # ----------------- 初始化 -----------------
    def reset_parameters(self):
        # 后验参数初始化
        nn.init.kaiming_normal_(self.weight_mu, mode='fan_out')
        nn.init.constant_(self.weight_log_sigma, -4)

        # 可学习先验参数初始化
        nn.init.constant_(self.weight_prior_mu, 0)
        nn.init.constant_(self.weight_prior_log_precision, torch.log(torch.tensor(0.01)))

        if self.bias_mu is not None:
            nn.init.constant_(self.bias_mu, 0)
            nn.init.constant_(self.bias_log_sigma, -4)
            nn.init.constant_(self.bias_prior_mu, 0)
            nn.init.constant_(self.bias_prior_log_precision, torch.log(torch.tensor(0.01)))

    # ----------------- 模式控制 -----------------
    def set_sampling_mode(self, use_sampling: bool):
        """控制是否启用采样（评估阶段可关闭）"""
        self.use_sampling = use_sampling

    # ----------------- 前向传播 -----------------
    def forward(self, x):
        """
        x: (B, C, L)
        使用 Local Reparameterization Trick 在输出端采样
        """
        if not self.use_sampling:
            # 关闭采样，使用均值推理
            return F.conv1d(x, self.weight_mu, self.bias_mu,
                            stride=self.stride, padding=self.padding, groups=self.groups)

        # --- 输出端采样 ---
        # 均值项
        mean_out = F.conv1d(x, self.weight_mu, self.bias_mu,
                            stride=self.stride, padding=self.padding, groups=self.groups)

        # 方差项
        weight_sigma2 = torch.exp(2 * self.weight_log_sigma)
        var_out = F.conv1d(x.pow(2), weight_sigma2, None,
                           stride=self.stride, padding=self.padding, groups=self.groups)

        self.last_mean = mean_out.mean().detach().item()
        self.last_var = var_out.mean().detach().item()
        
        eps = torch.randn_like(mean_out)
        out = mean_out + torch.sqrt(var_out + 1e-8) * eps
        return out

    # ----------------- KL散度计算 -----------------
    def kl_divergence(self):
        if not self.use_sampling:
            return torch.tensor(0.0, device=self.weight_mu.device)
        
        # 权重 KL
        w_kl = self._kl_term_with_precision(
            self.weight_mu, self.weight_log_sigma,
            self.weight_prior_mu, self.weight_prior_log_precision
        )
        # 偏置 KL
        if self.bias_mu is not None:
            b_kl = self._kl_term_with_precision(
                self.bias_mu, self.bias_log_sigma,
                self.bias_prior_mu, self.bias_prior_log_precision
            )
        else:
            b_kl = torch.tensor(0.0, device=self.weight_mu.device)
        return w_kl + b_kl

    # ----------------- KL公式实现 -----------------
    def _kl_term_with_precision(self, mu, log_sigma, prior_mu, prior_log_precision):
        """
        使用精度（precision）形式计算KL散度：
        KL = 0.5 * [ log(σ_prior^2 / σ_post^2)
                     + σ_post^2 / σ_prior^2
                     + (μ_post - μ_prior)^2 / σ_prior^2 - 1 ]
        其中 σ_prior^2 = 1 / precision
        """
        sigma2 = torch.exp(2 * log_sigma)
        precision = torch.exp(prior_log_precision)   # precision = 1/σ_prior^2
        term1 = - prior_log_precision - 2 * log_sigma  # log(σ_prior^2 / σ_post^2)
        term2 = precision * sigma2                   # σ_post^2 / σ_prior^2
        term3 = precision * (mu - prior_mu) ** 2     # (μ_post - μ_prior)^2 / σ_prior^2

        kl_per_param = 0.5 * (term1 + term2 + term3 - 1)
        return kl_per_param.sum()

# -------------------- RMSNorm --------------------
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps) * self.weight


# -------------------- Vectorized Selective SSM --------------------
class SelectiveSSMVec(nn.Module):
    def __init__(self, d_inner:int, n_state:int, dt_rank:int=None,
                 dt_min=1e-3, dt_max=0.1, dt_init='random', dt_scale=1.0):
        super().__init__()
        self.d_inner = d_inner
        self.n_state = n_state
        self.dt_rank = dt_rank or math.ceil(d_inner / 16)

        # 输入 -> [dt_rank, B, C]
        self.x_proj = nn.Linear(d_inner, self.dt_rank + self.n_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        # 初始化 dt_proj
        dt_init_std = (self.dt_rank ** -0.5) * dt_scale
        if dt_init == 'random':
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        elif dt_init == 'constant':
            nn.init.constant_(self.dt_proj.weight, dt_init_std)

        dt = torch.exp(torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # A 参数
        A = repeat(torch.arange(1, self.n_state + 1, dtype=torch.float32),
                   'n -> d n', d=self.d_inner).contiguous()
        self.A_log = nn.Parameter(torch.log(A))

        # D 参数
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # C 投影
        self.C = nn.Linear(self.n_state, self.d_inner, bias=False)

    def forward(self, x):
        """
        x: (B, L, d_inner)
        """
        B, L, D = x.shape

        # 分解出 dt, B, C
        x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2*n_state)
        dt_part = x_dbl[:, :, :self.dt_rank]
        B_part = x_dbl[:, :, self.dt_rank : self.dt_rank + self.n_state]
        # C_part = x_dbl[:, :, self.dt_rank + self.n_state :]  # 不直接用，学参数C

        dt_full = F.softplus(self.dt_proj(dt_part))  # (B, L, D)

        # A -> Phi
        A = -torch.exp(self.A_log.float())  # (D, N)
        Phi = torch.exp(dt_full.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (B, L, D, N)

        # 输入驱动
        u = B_part.unsqueeze(2) * x.unsqueeze(-1)  # (B, L, D, N)

        # 前缀积 & 前缀和
        P = torch.cumprod(Phi + 1e-12, dim=1)      # (B, L, D, N)
        S = u / (P + 1e-12)
        S_prefix = torch.cumsum(S, dim=1)
        h = P * S_prefix                           # (B, L, D, N)

        # 输出
        y = torch.einsum('bldn,dn->bld', h, self.C.weight)  # (B, L, D)
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)

        return y


# -------------------- MambaLayer --------------------
class MambaLayer(nn.Module):
    def __init__(self, d_model:int, d_state:int=16, expand:int=2, d_conv:int=4, dt_rank:int=None,
                 use_bnn: bool=False):  # ✅ 添加控制参数
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.use_bnn = use_bnn  # 保存开关状态

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # ✅ 根据use_bnn选择卷积类型
        if self.use_bnn:
            self.conv1d = BayesConv1dLRT(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                kernel_size=d_conv,
                padding=d_conv - 1,
                groups=self.d_inner
            )
        else:
            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                kernel_size=d_conv,
                padding=d_conv - 1,
                groups=self.d_inner
            )

        self.act = nn.SiLU()
        self.ssm = SelectiveSSMVec(self.d_inner, n_state=d_state, dt_rank=dt_rank)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        xz = self.in_proj(x)
        x_proj, z = xz.chunk(2, dim=-1)

        # depthwise conv
        x_proj = rearrange(x_proj, 'b l d -> b d l')
        x_proj = self.conv1d(x_proj)[:, :, :x.size(1)]
        x_proj = rearrange(x_proj, 'b d l -> b l d')

        x_proj = self.act(x_proj)
        y = self.ssm(x_proj)
        y = y * torch.sigmoid(z)
        return self.out_proj(y)


# -------------------- MambaBlock (带残差) --------------------
class MambaWrapper(nn.Module):
    def __init__(self, d_model=2, d_state=16, expand=4, d_conv=5, res_scale=0.3):
        super().__init__()
        self.mamba = MambaBlock(
            d_model=d_model,
            d_state=d_state, # 隐状态维度，记忆容量
            expand=expand, # 通道扩张比，控制非线性映射能力
            d_conv=d_conv # 局部窗口，控制平滑与空间感知范围
        )
        self.res_scale = res_scale # 残差融合比例，控制Mamba对整体的影响强度

    def forward(self, x):
        return x + self.res_scale * self.mamba(x)


class MambaBlock(nn.Module):
    def __init__(self, d_model:int, d_state:int=16, expand:int=4, d_conv:int=5,
                 use_bnn: bool=False):  # ✅ 添加控制参数
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.layer = MambaLayer(d_model, d_state, expand, d_conv, use_bnn=use_bnn)  # ✅ 传参
        self.use_bnn = use_bnn

    def forward(self, x):
        return self.layer(self.norm(x)) + x

# class LearnablePriorBayesConv2d(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size,
#                  stride=1, padding=0, dilation=1, groups=1, bias=True):
#         super().__init__()
        
#         self.stride = stride
#         self.padding = padding
#         self.dilation = dilation
#         self.groups = groups
        
#         # 可学习的后验参数
#         self.weight_mu = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))
#         self.weight_log_sigma = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))
        
#         # 可学习先验
#         self.weight_prior_mu = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))
#         self.weight_prior_log_precision = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))
        
#         if bias:
#             self.bias_mu = nn.Parameter(torch.Tensor(out_channels))
#             self.bias_log_sigma = nn.Parameter(torch.Tensor(out_channels))
#             self.bias_prior_mu = nn.Parameter(torch.Tensor(out_channels))
#             self.bias_prior_log_precision = nn.Parameter(torch.Tensor(out_channels))
#         else:
#             self.register_parameter('bias_mu', None)
#             self.register_parameter('bias_log_sigma', None)
#             self.register_parameter('bias_prior_mu', None)
#             self.register_parameter('bias_prior_log_precision', None)
        
#         self.reset_parameters()
#         self.variance_history = []
#         self.use_sampling = True

#     def reset_parameters(self):
#         nn.init.kaiming_normal_(self.weight_mu, mode='fan_out')
#         nn.init.constant_(self.weight_log_sigma, -4)
#         nn.init.constant_(self.weight_prior_mu, 0)
#         nn.init.constant_(self.weight_prior_log_precision, torch.log(torch.tensor(0.01)))

#         if self.bias_mu is not None:
#             nn.init.constant_(self.bias_mu, 0)
#             nn.init.constant_(self.bias_log_sigma, -4)
#             nn.init.constant_(self.bias_prior_mu, 0)
#             nn.init.constant_(self.bias_prior_log_precision, torch.log(torch.tensor(0.01)))

#     def set_sampling_mode(self, use_sampling):
#         self.use_sampling = use_sampling

#     def forward(self, x):
#         if not self.use_sampling:
#             # 直接使用均值（确定性模式）
#             return F.conv2d(x, self.weight_mu, self.bias_mu, self.stride, self.padding, self.dilation, self.groups)

#         # ============ 重点修改部分（Local Reparameterization Trick） ============
#         # 输出端采样，不在参数端采样

#         # 1️⃣ 输出均值
#         mean_out = F.conv2d(x, self.weight_mu, self.bias_mu, self.stride, self.padding, self.dilation, self.groups)
        
#         # 2️⃣ 输出方差：conv(x^2, σ^2)
#         weight_sigma2 = torch.exp(2 * self.weight_log_sigma)
#         var_out = F.conv2d(x.pow(2), weight_sigma2, None, self.stride, self.padding, self.dilation, self.groups)
        
#         # 3️⃣ 对输出端采样
#         eps = torch.randn_like(mean_out)
#         out = mean_out + torch.sqrt(var_out + 1e-8) * eps
#         # ================================================================

#         avg_prior_precision = torch.exp(self.weight_prior_log_precision).mean().item()
#         self.variance_history.append(avg_prior_precision)
        
#         return out
class LearnablePriorBayesConv2d(nn.Module):
    # 共享BNN
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=True):
        super().__init__()

        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        # 可学习的后验参数
        self.weight_mu = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))
        self.weight_log_sigma = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))

        # 可学习的先验参数
        self.prior_mu = nn.Parameter(torch.zeros(1))  # 共享均值
        self.prior_sigma = nn.Parameter(torch.ones(1))  # 共享标准差

        if bias:
            self.bias_mu = nn.Parameter(torch.Tensor(out_channels))
            self.bias_log_sigma = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_log_sigma', None)

        self.reset_parameters()

    def reset_parameters(self):
        # 初始化后验
        nn.init.kaiming_normal_(self.weight_mu, mode='fan_out')
        nn.init.constant_(self.weight_log_sigma, -4)
        if self.bias_mu is not None:
            nn.init.constant_(self.bias_mu, 0)
            nn.init.constant_(self.bias_log_sigma, -4)

        # 初始化先验
        nn.init.constant_(self.prior_mu, 0)
        nn.init.constant_(self.prior_sigma, 1)  # 初始先验标准差=0.1

    def forward(self, x):
        # 重参数化采样
        weight_sigma = torch.exp(self.weight_log_sigma)
        weight = self.weight_mu + weight_sigma * torch.randn_like(weight_sigma)

        if self.bias_mu is not None:
            bias_sigma = torch.exp(self.bias_log_sigma)
            bias = self.bias_mu + bias_sigma * torch.randn_like(bias_sigma)
        else:
            bias = None

        return F.conv2d(x, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    def kl_divergence(self):
        """返回当前层的总KL散度"""
        # 权重KL
        w_kl = self._kl_term(self.weight_mu, self.weight_log_sigma)

        # 偏置KL
        b_kl = self._kl_term(self.bias_mu, self.bias_log_sigma) if self.bias_mu is not None else 0

        return w_kl + b_kl

    def _kl_term(self, mu, log_sigma):
        if mu is None: return 0

        log_prior_sigma = torch.log(self.prior_sigma + 1e-8)
        sigma = torch.exp(log_sigma)

        kl = (log_prior_sigma - log_sigma +
              (sigma ** 2 + (mu - self.prior_mu) ** 2) / (2 * self.prior_sigma ** 2) - 0.5)
        return kl.sum()

    def kl_divergence(self):
        w_kl = self._kl_term_with_precision(
            self.weight_mu,
            self.weight_log_sigma,
            self.weight_prior_mu,
            self.weight_prior_log_precision
        )
        
        if self.bias_mu is not None:
            b_kl = self._kl_term_with_precision(
                self.bias_mu,
                self.bias_log_sigma,
                self.bias_prior_mu,
                self.bias_prior_log_precision
            )
        else:
            b_kl = 0

        return w_kl + b_kl

    def _kl_term_with_precision(self, mu, log_sigma, prior_mu, prior_log_precision):
        sigma_squared = torch.exp(2 * log_sigma)
        prior_precision = torch.exp(prior_log_precision)
        
        term1 = - prior_log_precision - 2 * log_sigma
        term2 = prior_precision * sigma_squared
        term3 = prior_precision * (mu - prior_mu) ** 2
        
        kl_per_param = 0.5 * (term1 + term2 + term3 - 1)
        return kl_per_param.sum()


class ConvLayer(nn.Module):
    """
    a combination of conv and relu
    """

    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=1):
        super(ConvLayer, self).__init__()
        self.layer = nn.Sequential(
            OrderedDict([('conv',
                          nn.Conv2d(in_dim,  # channel，也称feature map
                                    out_dim,
                                    kernel_size,
                                    stride=stride,
                                    padding=padding)),
                         ('relu', nn.LeakyReLU(0.2, inplace=True))]))

    def forward(self, feature):
        return self.layer(feature)


class ConvLayerBNN(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=1):
        # kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size  # 确保是元组
        super(ConvLayerBNN, self).__init__()
        self.layer = nn.Sequential(
            OrderedDict([
                ('conv', LearnablePriorBayesConv2d(
                    in_channels=in_dim,
                    out_channels=out_dim,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding
                )),
                ('relu', nn.LeakyReLU(0.2, inplace=True))  # 激活层作为独立条目
            ])
        )
        # conv_layer = self.layer.conv
        #
        # # 初始化后验均值（mu）为较小的值
        # init.normal_(conv_layer.weight_mu, mean=0.0, std=0.1)
        #
        # # 关键：限制后验方差初始值不超过1
        # # 方差 = exp(weight_log_sigma) <=1 → weight_log_sigma <=0
        # # 初始化为较大的负值（如-10），使exp(-10)≈4.5e-5 <<1
        # init.constant_(conv_layer.weight_log_sigma, -4.0)
        #
        # # 如果有偏置项，同样限制
        # if conv_layer.bias_mu is not None:
        #     init.normal_(conv_layer.bias_mu, mean=0.0, std=0.1)
        #     init.constant_(conv_layer.bias_log_sigma, -4.0)

    def forward(self, feature):
        return self.layer(feature)


class ConvLayerP(nn.Module):
    """
    a combination of conv and relu
    """

    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=1):
        super(ConvLayerP, self).__init__()
        self.layer = nn.Sequential(
            OrderedDict([('conv',
                          nn.Conv2d(in_dim,  # channel，也称feature map
                                    out_dim,
                                    kernel_size,
                                    stride=stride,
                                    padding=padding)),
                         ('relu', nn.Sigmoid())]))

    def forward(self, feature):
        return self.layer(feature)


class DeconvLayer(nn.Module):
    def __init__(self,
                 in_dim,
                 out_dim,
                 kernel_size=3,
                 stride=2,
                 padding=1,
                 output_padding=1):
        super(DeconvLayer, self).__init__()
        self.layer = nn.Sequential(
            OrderedDict([('deconv',
                          nn.ConvTranspose2d(in_dim,
                                             out_dim,
                                             kernel_size,
                                             stride=stride,
                                             padding=padding,
                                             output_padding=output_padding)),
                         ('relu', nn.LeakyReLU(0.2, inplace=True))]))

    def forward(self, feature):
        return self.layer(feature)


class ConvBlock(nn.Module):
    """
    Combination of convs of same output dim.
    """

    def __init__(self, num, dim, input_dim):
        """
        Args:
            num (int): the num of convs

            dim (int): the output of all convs
            input_dim (int): the input dim
        """
        super(ConvBlock, self).__init__()
        layers = [('convlayer%d' % (i + 1), ConvLayer(dim if i else input_dim, dim))
                  for i in range(num)]
        # Sequential: Modules will be added to it in the order they are passed in the constructor.
        # Alternatively, an OrderedDict of modules can be passed in.
        self.block = nn.Sequential(OrderedDict(layers))  # OrderedDict：有序字典

    def forward(self, features):
        # The forward() method of Sequential accepts any input and forwards it to the first module it contains.
        # It then "chains" outputs to inputs sequentially for each subsequent module,
        # finally returning the output of the last module.
        return self.block(features)


class ConvBlockBNN(nn.Module):
    """
    Combination of convs of same output dim.
    """

    def __init__(self, num, dim, input_dim):
        """
        Args:
            num (int): the num of convs

            dim (int): the output of all convs
            input_dim (int): the input dim
        """
        super(ConvBlockBNN, self).__init__()
        layers = [('convlayer%d' % (i + 1), ConvLayerBNN(dim if i else input_dim, dim))
                  for i in range(num)]
        # Sequential: Modules will be added to it in the order they are passed in the constructor.
        # Alternatively, an OrderedDict of modules can be passed in.
        self.block = nn.Sequential(OrderedDict(layers))  # OrderedDict：有序字典

    def forward(self, features):
        # The forward() method of Sequential accepts any input and forwards it to the first module it contains.
        # It then "chains" outputs to inputs sequentially for each subsequent module,
        # finally returning the output of the last module.
        return self.block(features)


class ConvBlockP(nn.Module):
    """
    Combination of convs of same output dim.
    """

    def __init__(self, num, dim, input_dim):
        """
        Args:
            num (int): the num of convs

            dim (int): the output of all convs
            input_dim (int): the input dim
        """
        super(ConvBlockP, self).__init__()
        layers = [('convlayer%d' % (i + 1), ConvLayerP(dim if i else input_dim, dim))
                  for i in range(num)]
        # Sequential: Modules will be added to it in the order they are passed in the constructor.
        # Alternatively, an OrderedDict of modules can be passed in.
        self.block = nn.Sequential(OrderedDict(layers))  # OrderedDict：有序字典

    def forward(self, features):
        # The forward() method of Sequential accepts any input and forwards it to the first module it contains.
        # It then "chains" outputs to inputs sequentially for each subsequent module,
        # finally returning the output of the last module.
        return self.block(features)


class ConvNullBlock(nn.Module):
    def __init__(self):
        super(ConvNullBlock, self).__init__()

    def forward(self, x):
        return x


class EncoderConvModule(nn.Module):
    def __init__(self,
                 in_dim,
                 num_layers=[2, 2, 2, 2],
                 dims=[16, 32, 64, 128]):
        super(EncoderConvModule, self).__init__()
        self.module = nn.Sequential(
            OrderedDict([('convlayer0', ConvLayer(in_dim, dims[0]))]))
        for i in range(len(num_layers)):
            if num_layers[i]:
                block = ConvBlock(num_layers[i], dims[i], input_dim=dims[i])
                self.module.add_module('convblock%d' % (i + 1), block)
            if i != len(num_layers) - 1:
                down = nn.Conv2d(dims[i], dims[i + 1], 3, stride=2, padding=1)
                self.module.add_module('dowm%d' % (i + 1), down)
                relu = nn.LeakyReLU(0.2, inplace=True)
                self.module.add_module('drelu%d' % (i + 1), relu)

    def forward(self, x):
        return self.module(x)
