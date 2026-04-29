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
        self.track_stats = track_stats  # 控制是否记录统计量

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
        precision = torch.exp(prior_log_precision)  # precision = 1/σ_prior^2
        term1 = - prior_log_precision - 2 * log_sigma  # log(σ_prior^2 / σ_post^2)
        term2 = precision * sigma2  # σ_post^2 / σ_prior^2
        term3 = precision * (mu - prior_mu) ** 2  # (μ_post - μ_prior)^2 / σ_prior^2

        kl_per_param = 0.5 * (term1 + term2 + term3 - 1)
        return kl_per_param.sum()

class BayesLinearLRT(nn.Module):
    """
    轻量化 BNN 线性层（Local Reparameterization Trick）
    - 用于 Mamba 的 C 投影
    """
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # 后验参数
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weight_log_sigma = nn.Parameter(torch.Tensor(out_features, in_features))

        # 可学习先验参数
        self.weight_prior_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weight_prior_log_precision = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # self.register_buffer('weight_prior_mu', torch.zeros_like(self.weight_mu))
        # self.register_buffer('weight_prior_log_precision', torch.log(torch.tensor(0.01)))

        if bias:
            self.bias_mu = nn.Parameter(torch.Tensor(out_features))
            self.bias_log_sigma = nn.Parameter(torch.Tensor(out_features))
            self.bias_prior_mu = nn.Parameter(torch.Tensor(out_features))
            self.bias_prior_log_precision = nn.Parameter(torch.Tensor(out_features))
        else:
            self.bias_mu = self.bias_log_sigma = None
            self.bias_prior_mu = self.bias_prior_log_precision = None

        self.reset_parameters()
        self.use_sampling = True

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight_mu)
        nn.init.constant_(self.weight_log_sigma, -4)
        nn.init.constant_(self.weight_prior_mu, 0)
        nn.init.constant_(self.weight_prior_log_precision, math.log(0.01))
        if self.bias_mu is not None:
            nn.init.constant_(self.bias_mu, 0)
            nn.init.constant_(self.bias_log_sigma, -4)
            nn.init.constant_(self.bias_prior_mu, 0)
            nn.init.constant_(self.bias_prior_log_precision, math.log(0.01))

    def set_sampling_mode(self, use_sampling=True):
        self.use_sampling = use_sampling

    def forward(self, x):
        if x.dim() <= 3:
            if not self.use_sampling:
                return F.linear(x, self.weight_mu, self.bias_mu)
            # LRT: 在输出端采样
            mean_out = F.linear(x, self.weight_mu, self.bias_mu)
            weight_sigma2 = torch.exp(2 * self.weight_log_sigma)
            var_out = F.linear(x.pow(2), weight_sigma2, None)
            if self.bias_log_sigma is not None:
                var_out = var_out + torch.exp(2 * self.bias_log_sigma)

            eps = torch.randn_like(mean_out)
            return mean_out + torch.sqrt(var_out + 1e-8) * eps

        assert x.dim() == 4, "SSM mode expects x with shape [B, L, D, N]"
        B, L, D, N = x.shape
        assert N == self.in_features
        assert D == self.out_features

        # mean: y[b,l,d] = sum_n h[b,l,d,n] * mu[d,n]
        mean = torch.einsum('bldn,dn->bld', x, self.weight_mu)

        if self.bias_mu is not None:
            mean = mean + self.bias_mu.view(1, 1, D)

        if not self.use_sampling:
            return mean

        # variance: sum_n h^2 * sigma^2
        var = torch.einsum(
            'bldn,dn->bld',
            x.pow(2),
            torch.exp(2 * self.weight_log_sigma)
        )

        if self.bias_log_sigma is not None:
            var = var + torch.exp(2 * self.bias_log_sigma).view(1, 1, D)

        eps = torch.randn_like(mean)
        return mean + torch.sqrt(var + 1e-8) * eps

    def kl_divergence(self):
        w_kl = self._kl(self.weight_mu, self.weight_log_sigma, self.weight_prior_mu, self.weight_prior_log_precision)
        b_kl = 0.0
        if self.bias_mu is not None:
            b_kl = self._kl(self.bias_mu, self.bias_log_sigma, self.bias_prior_mu, self.bias_prior_log_precision)
        return w_kl + b_kl

    def _kl(self, mu, log_sigma, prior_mu, prior_log_precision):
        sigma2 = torch.exp(2 * log_sigma)
        precision = torch.exp(prior_log_precision)
        term1 = - prior_log_precision - 2 * log_sigma
        term2 = precision * sigma2
        term3 = precision * (mu - prior_mu) ** 2
        return 0.5 * (term1 + term2 + term3 - 1).sum()

#==========================================================普通Mamba============================================================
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
    def __init__(self, d_inner: int, n_state: int, dt_rank: int = None,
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

    def forward(self, x, C_weight=None):
        """
        x: (B, L, d_inner)
        """
        B, L, D = x.shape

        # 分解出 dt, B, C
        x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2*n_state)
        dt_part = x_dbl[:, :, :self.dt_rank]
        B_part = x_dbl[:, :, self.dt_rank: self.dt_rank + self.n_state]
        # C_part = x_dbl[:, :, self.dt_rank + self.n_state :]  # 不直接用，学参数C

        dt_full = F.softplus(self.dt_proj(dt_part))  # (B, L, D)

        # A -> Phi
        A = -torch.exp(self.A_log.float())  # (D, N)
        Phi = torch.exp(dt_full.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (B, L, D, N)

        # 输入驱动
        u = B_part.unsqueeze(2) * x.unsqueeze(-1)  # (B, L, D, N)

        # 前缀积 & 前缀和
        P = torch.cumprod(Phi + 1e-12, dim=1)  # (B, L, D, N)
        S = u / (P + 1e-12)
        S_prefix = torch.cumsum(S, dim=1)
        h = P * S_prefix  # (B, L, D, N)

        # 输出
        C = self.C.weight if C_weight is None else C_weight
        y = torch.einsum('bldn,dn->bld', h, C)# (B, L, D)
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)

        return y

# -------------------- MambaLayer --------------------
class MambaLayer(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, d_conv: int = 4, dt_rank: int = None,
                 ):  # ✅ 添加控制参数
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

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

class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 4, d_conv: int = 5,
                 ):  # ✅ 添加控制参数
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.layer = MambaLayer(d_model, d_state, expand, d_conv)  # ✅ 传参

    def forward(self, x):
        return self.layer(self.norm(x)) + x
#=====================================================================================================================================


#==========================================================对Mamba C 做BNN============================================================
class SelectiveSSMVecBNN(nn.Module):
    """
    带显式C采样控制的 Mamba-SSM 模块，用于SVGD优化。
    只对C层做BNN，其它部分保持确定性。
    """
    def __init__(self, d_inner, n_state, dt_rank=None,
                 dt_min=1e-3, dt_max=0.1, dt_scale=1.0):
        super().__init__()
        self.d_inner = d_inner
        self.n_state = n_state
        self.dt_rank = dt_rank or math.ceil(d_inner / 16)

        # ========= 前面是确定的部分 =========
        self.x_proj = nn.Linear(d_inner, self.dt_rank + n_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        dt_init_std = (self.dt_rank ** -0.5) * dt_scale
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        A = repeat(torch.arange(1, n_state + 1, dtype=torch.float32), 'n -> d n', d=d_inner)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))

        # ========= C 是 BNN 层 =========
        self.C = BayesLinearLRT(n_state, d_inner, bias=False)

    # ----------------- 接口1: 获取C参数 -----------------
    def get_C_params(self):
        """返回当前C的(mu, log_sigma)"""
        return {
            "mu": self.C.weight_mu.detach().clone(),
            "log_sigma": self.C.weight_log_sigma.detach().clone()
        }

    # ----------------- 接口2: 设置C参数 -----------------
    def set_C_params(self, params):
        """手动替换C参数 (用于SVGD更新)"""
        with torch.no_grad():
            self.C.weight_mu.copy_(params["mu"])
            self.C.weight_log_sigma.copy_(params["log_sigma"])

    # ----------------- 前向传播 -----------------
    def forward(self, x, C_params=None):
        """
        若传入C_params，则使用外部采样的C；
        否则使用自身的C。
        """
        B, L, D = x.shape
        x_dbl = self.x_proj(x)
        dt_part = x_dbl[:, :, :self.dt_rank]
        B_part = x_dbl[:, :, self.dt_rank:self.dt_rank + self.n_state]

        # 状态演化 (确定的)
        dt_full = F.softplus(self.dt_proj(dt_part))
        A = -torch.exp(self.A_log.float())
        Phi = torch.exp(dt_full.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        u = B_part.unsqueeze(2) * x.unsqueeze(-1)
        P = torch.cumprod(Phi + 1e-12, dim=1)
        S = u / (P + 1e-12)
        S_prefix = torch.cumsum(S, dim=1)
        h = P * S_prefix

        # 状态到输出映射 (随机的C)
        if C_params is not None:
            # 外部 SVGD 粒子（确定性）
            y = torch.einsum('bldn,dn->bld', h, C_params["mu"])
            if self.C.bias_mu is not None:
                y = y + self.C.bias_mu.view(1, 1, -1)
        else:
            # ✅ 内部 Bayesian C（LRT）
            y = self.C(h)

        return y

class MambaLayerBNN_C(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, d_conv: int = 4, dt_rank: int = None):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner
        )
        self.act = nn.SiLU()
        self.ssm = SelectiveSSMVecBNN(self.d_inner, n_state=d_state, dt_rank=dt_rank)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    # ✅ 接口封装：获取C参数
    def get_C_params(self):
        return self.ssm.get_C_params()

    # ✅ 接口封装：设置C参数
    def set_C_params(self, params):
        self.ssm.set_C_params(params)

    # ✅ 前向传播：可传入外部采样粒子参数
    def forward(self, x, C_params=None):
        xz = self.in_proj(x)
        x_proj, z = xz.chunk(2, dim=-1)

        x_proj = rearrange(x_proj, 'b l d -> b d l')
        x_proj = self.conv1d(x_proj)[:, :, :x.size(1)]
        x_proj = rearrange(x_proj, 'b d l -> b l d')

        x_proj = self.act(x_proj)
        y = self.ssm(x_proj, C_params=C_params)
        y = y * torch.sigmoid(z)
        y = y + x_proj * self.ssm.D.unsqueeze(0).unsqueeze(0)
        return self.out_proj(y)

class MambaBlockBNN_C(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 4, d_conv: int = 5,
                 ):  # ✅ 添加控制参数
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.layer = MambaLayerBNN_C(d_model, d_state, expand, d_conv)  # ✅ 传参

    def forward(self, x):
        return self.layer(self.norm(x)) + x
#======================================================================================================================================
#=========================================================对Mamba x_proj做BNN==========================================================
class SelectiveSSMVecBNN_X(nn.Module):
    """
    Ablation Version: Bayesian ONLY on x_proj
    C layer reverted to deterministic nn.Linear
    """
    def __init__(self, d_inner, n_state, dt_rank=None,
                 dt_min=1e-3, dt_max=0.1, dt_scale=1.0):
        super().__init__()
        self.d_inner = d_inner
        self.n_state = n_state
        self.dt_rank = dt_rank or math.ceil(d_inner / 16)

        # ========= x_proj is now Bayesian =========
        self.x_proj = BayesLinearLRT(d_inner, self.dt_rank + n_state * 2, bias=False)  # ⭐ 保留BNN

        # ========= deterministic parts =========
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        dt_init_std = (self.dt_rank ** -0.5) * dt_scale
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        A = repeat(torch.arange(1, n_state + 1, dtype=torch.float32), 'n -> d n', d=d_inner)
        self.A_log = nn.Parameter(torch.log(A))

        self.D = nn.Parameter(torch.ones(d_inner))

        # ========= C reverted to standard Linear =========
        self.C = nn.Linear(self.n_state, self.d_inner, bias=False) 

    # ---------- BNN 控制接口 (只有x_proj需要SVGD管理) ----------
    def get_bnn_params(self):
        """返回 x_proj 作为粒子参数"""
        return {
            "mu": self.x_proj.weight_mu.detach().clone(),
            "log_sigma": self.x_proj.weight_log_sigma.detach().clone()
        }

    def set_bnn_params(self, params):
        """手动替换 x_proj 参数 (用于SVGD 更新粒子)"""
        with torch.no_grad():
            self.x_proj.weight_mu.copy_(params["mu"])
            self.x_proj.weight_log_sigma.copy_(params["log_sigma"])

    # ---------- forward ----------
    def forward(self, x, bnn_params=None):
        # Bayesian x_proj
        if bnn_params is None:
            x_dbl = self.x_proj(x)   # LRT sample inside
        else:
            # external particles from SVGD
            x_dbl = torch.matmul(x, bnn_params["mu"].T)

        B, L, D = x.shape

        dt_part = x_dbl[:, :, :self.dt_rank]
        B_part  = x_dbl[:, :, self.dt_rank:self.dt_rank + self.n_state]

        # SSM core (same)
        dt_full = F.softplus(self.dt_proj(dt_part))
        A = -torch.exp(self.A_log.float())
        Phi = torch.exp(dt_full.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))

        u = B_part.unsqueeze(2) * x.unsqueeze(-1)
        P = torch.cumprod(Phi + 1e-12, dim=1)
        S = u / (P + 1e-12)
        S_prefix = torch.cumsum(S, dim=1)
        h = P * S_prefix

        # C is now deterministic
        y = torch.einsum('bldn,n d -> bld', h, self.C.weight.T)

        # residual mixing
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)
        return y
    
class MambaLayerBNN_X(nn.Module):
    def __init__(self, d_model, d_state=16, expand=2, d_conv=4, dt_rank=None):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                padding=d_conv - 1, groups=self.d_inner)
        self.act = nn.SiLU()

        self.ssm = SelectiveSSMVecBNN_X(self.d_inner, d_state, dt_rank)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x, params=None):
        xz = self.in_proj(x)
        x_proj, z = xz.chunk(2, dim=-1)

        x_proj = rearrange(x_proj, 'b l d -> b d l')
        x_proj = self.conv1d(x_proj)[:, :, :x.size(1)]
        x_proj = rearrange(x_proj, 'b d l -> b l d')

        x_proj = self.act(x_proj)
        y = self.ssm(x_proj, bnn_params=params)
        return self.out_proj(y * torch.sigmoid(z))
    
class MambaBlockBNN_X(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 4, d_conv: int = 5,
                 ):  # ✅ 添加控制参数
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.layer = MambaLayerBNN_X(d_model, d_state, expand, d_conv)  # ✅ 传参

    def forward(self, x):
        return self.layer(self.norm(x)) + x

#======================================================================================================================================

#=========================================================对Mamba dt_proj做BNN==========================================================
class SelectiveSSMVecBNN_DT(nn.Module):
    """
    Ablation Version:
    Only dt_proj is Bayesian.
    x_proj and C are deterministic Linear.
    """
    def __init__(self, d_inner, n_state, dt_rank=None,
                 dt_min=1e-3, dt_max=0.1, dt_scale=1.0):
        super().__init__()
        self.d_inner = d_inner
        self.n_state = n_state
        self.dt_rank = dt_rank or math.ceil(d_inner / 16)

        # ============================================
        # x_proj: deterministic
        # ============================================
        self.x_proj = nn.Linear(d_inner,
                                self.dt_rank + n_state * 2,
                                bias=False)

        # ============================================
        # dt_proj: Bayesian (BNN)
        # ============================================
        self.dt_proj = BayesLinearLRT(self.dt_rank, d_inner, bias=True)

        # bias initialization (same as original)
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias_mu.copy_(inv_dt)   # Bayesian bias mean
            # log_sigma use default small init

        # ============================================
        # SSM parameters (deterministic)
        # ============================================
        A = repeat(torch.arange(1, n_state + 1, dtype=torch.float32),
                   'n -> d n', d=d_inner)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))

        # ============================================
        # C: deterministic Linear
        # ============================================
        self.C = nn.Linear(self.n_state, self.d_inner, bias=False)

    # ==================================================
    #  SVGD interface: dt_proj is the only Bayesian layer
    # ==================================================
    def get_dt_params(self):
        return {
            "mu_w": self.dt_proj.weight_mu.detach().clone(),
            "log_sigma_w": self.dt_proj.weight_log_sigma.detach().clone(),
            "mu_b": self.dt_proj.bias_mu.detach().clone(),
            "log_sigma_b": self.dt_proj.bias_log_sigma.detach().clone(),
        }

    def set_dt_params(self, params):
        with torch.no_grad():
            self.dt_proj.weight_mu.copy_(params["mu_w"])
            self.dt_proj.weight_log_sigma.copy_(params["log_sigma_w"])
            self.dt_proj.bias_mu.copy_(params["mu_b"])
            self.dt_proj.bias_log_sigma.copy_(params["log_sigma_b"])

    # ==================================================
    # Forward
    # ==================================================
    def forward(self, x, dt_params=None):
        B, L, D = x.shape
        
        # deterministic x_proj
        x_dbl = self.x_proj(x)

        # split
        dt_part = x_dbl[:, :, :self.dt_rank]
        B_part  = x_dbl[:, :, self.dt_rank:self.dt_rank + self.n_state]

        # Bayesian dt_proj
        if dt_params is None:
            dt_full = F.softplus(self.dt_proj(dt_part))
        else:
            mu_w = dt_params["mu_w"]
            mu_b = dt_params["mu_b"]
            dt_full = F.softplus(
                torch.einsum('bld,md->blm', dt_part, mu_w) + mu_b
            )

        # SSM core
        A = -torch.exp(self.A_log.float())
        Phi = torch.exp(dt_full.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))

        u = B_part.unsqueeze(2) * x.unsqueeze(-1)
        P = torch.cumprod(Phi + 1e-12, dim=1)
        S = u / (P + 1e-12)
        S_prefix = torch.cumsum(S, dim=1)
        h = P * S_prefix

        # deterministic C (FIXED einsum)
        y = torch.einsum('bldn,dn->bld', h, self.C.weight)

        return y

class MambaLayerBNN_DT(nn.Module):
    def __init__(self, d_model, d_state=16, expand=2, d_conv=4, dt_rank=None):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner
        )

        self.act = nn.SiLU()
        self.ssm = SelectiveSSMVecBNN_DT(self.d_inner, d_state, dt_rank)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x, dt_params=None):
        xz = self.in_proj(x)
        x_proj, z = xz.chunk(2, dim=-1)

        x_proj = rearrange(x_proj, 'b l d -> b d l')
        x_proj = self.conv1d(x_proj)[:, :, :x.size(1)]
        x_proj = rearrange(x_proj, 'b d l -> b l d')

        x_proj = self.act(x_proj)
        y = self.ssm(x_proj, dt_params=dt_params)
        y = y * torch.sigmoid(z)
        y = y + x_proj * self.ssm.D.unsqueeze(0).unsqueeze(0)
        return self.out_proj(y)

class MambaBlockBNN_DT(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 4, d_conv: int = 5,
                 ):  # ✅ 添加控制参数
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.layer = MambaLayerBNN_DT(d_model, d_state, expand, d_conv)  # ✅ 传参

    def forward(self, x):
        return self.layer(self.norm(x)) + x

#======================================================================================================================================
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
