import math
import torch
import numbers
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


# ---------------------- 工具函数 ----------------------
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _safe_pad(x, padding):
    if max(padding) == 0:
        return x
    return F.pad(x, padding, mode="replicate")


def _crop(x, h, w):
    return x[..., :h, :w]


def _pad_to_stride(x, stride):
    h, w = x.shape[-2:]
    pad_h = (stride - h % stride) % stride
    pad_w = (stride - w % stride) % stride
    x = _safe_pad(x, (0, pad_w, 0, pad_h))
    return x, (h, w)


def _cv_squared(x, eps=1e-6):
    if x.numel() <= 1:
        return x.new_tensor(0.0)
    x = x.float()
    return x.var(unbiased=False) / (x.mean().pow(2) + eps)


def _topk_mask(logits, top_k):
    _, indices = torch.topk(logits, k=top_k, dim=-1)
    mask = torch.zeros_like(logits)
    return mask.scatter(-1, indices, 1.0)


def _make_group_aligned_channels(channels, groups):
    channels = max(int(math.ceil(channels)), 1)
    groups = max(int(groups), 1)
    return int(math.ceil(channels / groups) * groups)


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        self.dim = dim
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class RouterMLP(nn.Module):
    """轻量级路由 MLP，"""

    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class RegionInfo:
    def __init__(self, original_hw, padded_hw, extended_hw, grid_hw,
                 channels, stride, kernel_size, overlap_pad):
        self.original_hw = original_hw
        self.padded_hw = padded_hw
        self.extended_hw = extended_hw
        self.grid_hw = grid_hw
        self.channels = channels
        self.stride = stride
        self.kernel_size = kernel_size
        self.overlap_pad = overlap_pad


class RegionPartition(nn.Module):
    """零拷贝区域切分"""

    def __init__(self, region_size, overlap_ratio=0.0):
        super().__init__()
        self.region_size = region_size
        overlap = int(round(region_size * overlap_ratio))
        self.kernel_size = region_size + max(overlap, 0)
        self.overlap = self.kernel_size - region_size

    def forward(self, x):
        B, C, H, W = x.shape
        R = self.region_size
        K = self.kernel_size
        ov = self.overlap

        x, original_hw = _pad_to_stride(x, R)
        pH, pW = x.shape[-2:]

        half = ov // 2
        pad_l, pad_r = half, ov - half
        pad_t, pad_b = half, ov - half
        if ov > 0:
            x = F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode='replicate')
        eH, eW = x.shape[-2:]

        if ov == 0:
            gH, gW = pH // R, pW // R
            patches = x.view(B, C, gH, R, gW, R)
            patches = patches.permute(0, 2, 4, 1, 3, 5).contiguous()
            patches = patches.view(B, gH * gW, C, R, R)
        else:
            gH = (eH - K) // R + 1
            gW = (eW - K) // R + 1
            patches = x.unfold(2, K, R).unfold(3, K, R)
            patches = patches.permute(0, 2, 4, 1, 3, 5).contiguous()
            patches = patches.view(B, gH * gW, C, K, K)

        info = RegionInfo(
            original_hw=original_hw,
            padded_hw=(pH, pW),
            extended_hw=(eH, eW),
            grid_hw=(pH // R, pW // R),
            channels=C,
            stride=R,
            kernel_size=K,
            overlap_pad=(pad_l, pad_r, pad_t, pad_b),
        )
        return patches, info


class RegionMerging(nn.Module):
    """高效区域合并"""

    def __init__(self):
        super().__init__()
        self._norm_cache = {}

    def _get_normalizer(self, B, C, eH, eW, K, R, device, dtype):
        """预计算或缓存归一化因子"""
        key = (eH, eW, K, R)
        cached = self._norm_cache.get(key)
        if cached is None or cached.device != device or cached.dtype != dtype:
            gH = (eH - K) // R + 1
            gW = (eW - K) // R + 1
            ones = torch.ones(1, K * K, gH * gW, device=device, dtype=dtype)
            norm = F.fold(ones, (eH, eW), (K, K), stride=(R, R))
            self._norm_cache[key] = norm.clamp_min(1e-6)
        return self._norm_cache[key]

    def forward(self, patches, info):
        B, N, C, K, K = patches.shape
        gH, gW = info.grid_hw
        R = info.stride
        eH, eW = info.extended_hw

        if K == R:
            patches = patches.view(B, gH, gW, C, R, R)
            patches = patches.permute(0, 3, 1, 4, 2, 5)
            x = patches.reshape(B, C, gH * R, gW * R)
        else:
            cols = patches.permute(0, 2, 3, 4, 1).reshape(B, C * K * K, N)
            x = F.fold(cols, (eH, eW), (K, K), stride=(R, R))

            norm = self._get_normalizer(B, C, eH, eW, K, R, x.device, x.dtype)
            x = x / norm

        pl, pr, pt, pb = info.overlap_pad
        pH, pW = info.padded_hw
        x = x[:, :, pt:pt+pH, pl:pl+pW]
        return _crop(x, *info.original_hw)


class RegionEmbedding(nn.Module):
    def __init__(self, region_size, overlap_ratio=0.0):
        super().__init__()
        self.partition = RegionPartition(region_size, overlap_ratio)
        self.merge = RegionMerging()

    @property
    def token_dim(self):
        return self.partition.kernel_size * self.partition.kernel_size

    def feature_to_tokens(self, x):
        """将特征图转为 tokens: [B, C*num_regions, token_dim]"""
        patches, info = self.partition(x)
        b, n_regions, c, kh, kw = patches.shape
        tokens = patches.permute(0, 2, 1, 3, 4).contiguous()
        tokens = tokens.view(b, c * n_regions, kh * kw)
        return tokens, info

    def feature_to_region_tokens(self, x):
        """将特征图转为区域内 tokens: [B, num_regions, C, token_dim]"""
        patches, info = self.partition(x)
        b, n_regions, c, kh, kw = patches.shape
        tokens = patches.contiguous().view(b, n_regions, c, kh * kw)
        return tokens, info

    def tokens_to_feature(self, tokens, info):
        """将 tokens 转回特征图"""
        b, n_tokens, token_dim = tokens.shape
        n_regions = info.grid_hw[0] * info.grid_hw[1]
        expected_tokens = info.channels * n_regions
        expected_dim = info.kernel_size * info.kernel_size
        if n_tokens != expected_tokens:
            raise ValueError(f"Expected {expected_tokens} tokens, got {n_tokens}.")
        if token_dim != expected_dim:
            raise ValueError(f"Expected token dim {expected_dim}, got {token_dim}.")

        patches = tokens.view(
            b, info.channels, n_regions, info.kernel_size, info.kernel_size
        )
        patches = patches.permute(0, 2, 1, 3, 4).contiguous()
        return self.merge(patches, info)

    def region_tokens_to_feature(self, tokens, info):
        """将区域内 tokens 转回特征图。输入形状: [B, num_regions, C, token_dim]"""
        b, n_regions, c, token_dim = tokens.shape
        expected_regions = info.grid_hw[0] * info.grid_hw[1]
        expected_dim = info.kernel_size * info.kernel_size
        if n_regions != expected_regions:
            raise ValueError(f"Expected {expected_regions} regions, got {n_regions}.")
        if c != info.channels:
            raise ValueError(f"Expected {info.channels} channels, got {c}.")
        if token_dim != expected_dim:
            raise ValueError(f"Expected token dim {expected_dim}, got {token_dim}.")

        patches = tokens.contiguous().view(
            b, n_regions, c, info.kernel_size, info.kernel_size
        )
        return self.merge(patches, info)


class RouterOutput:
    def __init__(self, weights, dense_scores, chosen, logits,
                 clean_logits, noise_std, info, aux):
        self.weights = weights
        self.dense_scores = dense_scores
        self.chosen = chosen
        self.logits = logits
        self.clean_logits = clean_logits
        self.noise_std = noise_std
        self.info = info
        self.aux = aux


class RegionFeatExtractor(nn.Module):
    """
    对区域 patches [B*N, C, K, K] 提取可学习的 D 维特征向量。
    结构：两层 3x3 卷积 + ReLU + 全局平均池化，极为轻量。
    """
    def __init__(self, in_channels, feature_dim=6, reduction=2):
        super().__init__()
        hidden = max(in_channels // reduction, 16)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, feature_dim, kernel_size=3, padding=1, bias=False),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1)                 # 输出 (B*N, feature_dim)
        )

    def forward(self, patches_bn):
        # patches_bn: (B*N, C, K, K)
        return self.net(patches_bn)


class RegionAwarePixelDistributionRouter(nn.Module):
    """
    Region-level router for MoDRA.
    """

    def __init__(self, dim, region_size, num_experts, top_k=2, overlap_ratio=0.0,
                 noisy_gating=True, use_sparse_weights=True, noise_epsilon=1e-2,
                 feat_dim=32):         
        super().__init__()
        if num_experts <= 0:
            raise ValueError("num_experts must be positive.")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must satisfy 1 <= top_k <= num_experts.")

        self.num_experts, self.top_k = num_experts, top_k
        self.noisy_gating = noisy_gating
        self.use_sparse_weights = use_sparse_weights
        self.noise_epsilon = noise_epsilon
        self.region_embedding = RegionEmbedding(region_size, overlap_ratio)

        self.feat_extractor = RegionFeatExtractor(dim, feature_dim=feat_dim)

        self.score_mlp = RouterMLP(feat_dim, dim, num_experts)
        self.noise_mlp = RouterMLP(feat_dim, dim, num_experts)

    def route_patches(self, patches, info):
        """
        输入 patches: [B, N, C, K, K]
        """
        B, N, C, K, _ = patches.shape
        # 合并 batch 和 region 维度进行并行特征提取
        flat_patches = patches.reshape(B * N, C, K, K)
        region_feat = self.feat_extractor(flat_patches)   # [B*N, feat_dim]
        region_feat = region_feat.view(B, N, -1)          # [B, N, feat_dim]


        clean_logits = self.score_mlp(region_feat)        # [B, N, num_experts]

        logits = clean_logits
        noise_std = None
        if self.training and self.noisy_gating:
            noise_std = F.softplus(self.noise_mlp(region_feat)) + self.noise_epsilon
            logits = clean_logits + torch.randn_like(clean_logits) * noise_std

        dense_scores = torch.softmax(logits, dim=-1)
        chosen = _topk_mask(logits, self.top_k)

        if self.use_sparse_weights:
            sparse_logits = logits.masked_fill(chosen < 0.5, torch.finfo(logits.dtype).min)
            weights = torch.softmax(sparse_logits, dim=-1) * chosen
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            weights = dense_scores

        # 负载均衡损失
        importance = weights.sum(dim=(0, 1))
        soft_load = dense_scores.sum(dim=(0, 1))
        aux = {"load_balance_loss": _cv_squared(importance) + _cv_squared(soft_load)}

        return RouterOutput(weights, dense_scores, chosen, logits,
                            clean_logits, noise_std, info, aux)

    def forward(self, x):
        patches, info = self.region_embedding.partition(x)
        return self.route_patches(patches, info)
    

class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class SimplifiedChannelAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(dim, dim, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.pool(x)
        out = self.conv(u)
        return out

class HybridBlockExpert(nn.Module):
    def __init__(
        self,
        dim: int,
        mix_ratio: float = 0.5,
        naf_kernel_size: int = 3,
        mdt_num_heads: int = 4,
    ):
        super().__init__()
        self.dim = dim
        self.half_dim = dim >> 1
        self.mix_ratio = mix_ratio
        self.mdt_num_heads = mdt_num_heads
        self.mdt_head_dim = self.half_dim // mdt_num_heads

        # ============================
        # Branch 1: NAFNet Sub-Block
        # ============================
        naf_pad = naf_kernel_size >> 1
        naf_gate_dim = self.half_dim << 1

        self.naf_ln = nn.LayerNorm(self.half_dim)
        self.naf_conv1 = nn.Conv2d(self.half_dim, naf_gate_dim, 1, bias=False)
        
        self.naf_dconv = nn.Conv2d(
            naf_gate_dim, naf_gate_dim, naf_kernel_size,
            padding=naf_pad, groups=naf_gate_dim, bias=False
        )
        self.naf_sg = SimpleGate()
        self.naf_sca = SimplifiedChannelAttention(self.half_dim)

        self.naf_proj = nn.Conv2d(self.half_dim, self.half_dim, 1, bias=False)

        # ============================
        # Branch 2: MDTA Sub-Block
        # ============================
        self.mdt_ln = nn.LayerNorm(self.half_dim)
        self.mdt_qkv = nn.Conv2d(self.half_dim, self.half_dim * 3, 1, bias=False)
        self.mdt_qkv_dwconv = nn.Conv2d(
            self.half_dim * 3, self.half_dim * 3, 3,
            padding=1, groups=self.half_dim * 3, bias=False
        )
        
        self.mdt_temperature = 1.0
        self.mdt_proj = nn.Conv2d(self.half_dim, self.half_dim, 1, bias=False)

        # ============================
        self.merge_norm = nn.GroupNorm(num_groups=dim, num_channels=dim)
        self.merge_dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)

        self._init_weights()

    def _init_weights(self):
        for m in [self.naf_conv1, self.naf_proj, self.mdt_qkv, self.mdt_proj, self.naf_sca.conv]:
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in [self.naf_dconv, self.mdt_qkv_dwconv, self.merge_dw]:
            if isinstance(m, nn.Conv2d):
                nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _channel_shuffle(x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x.view(b, 2, c >> 1, h, w)
        x = x.transpose(1, 2).contiguous()
        return x.view(b, c, h, w)

    def _naf_forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.naf_ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        # 升维 + 深度卷积
        y = self.naf_dconv(self.naf_conv1(y))
        
        # SimpleGate: [B, 2*C_half, H, W] -> [B, C_half, H, W] (0参数)
        y = self.naf_sg(y)
        
        # SCA: 在 C_half 维度上做注意力并相乘
        sca = self.naf_sca(y)
        y = y * sca
        
        # 最终投影
        return self.naf_proj(y)

    def _mdt_forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.mdt_ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        qkv = self.mdt_qkv_dwconv(self.mdt_qkv(y))
        q, k, v = qkv.chunk(3, dim=1)
        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.mdt_num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.mdt_num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.mdt_num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.mdt_temperature
        attn = attn.softmax(dim=-1) #

        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.mdt_num_heads, h=h, w=w)
        return self.mdt_proj(out)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        if patches.numel() == 0:
            return patches

        x = self._channel_shuffle(patches)
        half = self.half_dim
        out_naf = self._naf_forward(x[:, half:])
        out_mdt = self._mdt_forward(x[:, :half])

        merged = torch.cat(
            [
                self.mix_ratio * out_naf,
                (1.0 - self.mix_ratio) * out_mdt,
            ],
            dim=1,
        )

        merged = self.merge_norm(merged)
        return self.merge_dw(merged)


class MoDRA(nn.Module):
    def __init__(self, dim, region_size=8, num_experts=4, top_k=2, overlap_ratio=0.0,
                 noisy_gating=True, use_sparse_weights=True):
        super().__init__()
        self.dim = dim
        self.num_experts = num_experts
        self.use_sparse_weights = use_sparse_weights
        
        self.region_embedding = RegionEmbedding(region_size, overlap_ratio)
        self.router = RegionAwarePixelDistributionRouter(
            dim=dim, region_size=region_size, num_experts=num_experts,
            top_k=top_k, overlap_ratio=overlap_ratio, 
            noisy_gating=noisy_gating, use_sparse_weights=use_sparse_weights
        )
        
        expert_configs = [
            dict(mix_ratio=0.2, naf_kernel_size=3, mdt_num_heads=8),  # E0: 强全局 + 精细纹理
            dict(mix_ratio=0.5, naf_kernel_size=3, mdt_num_heads=4),  # E1: 均衡标准修复
            dict(mix_ratio=0.5, naf_kernel_size=7, mdt_num_heads=4),  # E2: 大核中等尺度修复
            dict(mix_ratio=0.8, naf_kernel_size=7, mdt_num_heads=8),  # E3: 强纹理 + 细粒度全局
        ]
        
        self.experts = nn.ModuleList([
            HybridBlockExpert(dim=dim, **expert_configs[i % len(expert_configs)])
            for i in range(num_experts)
        ])
        
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1)
        self.cross_region_mix = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1),          
            nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2),  
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 1),          
        )

    def forward(self, x, return_aux=False):
        patches, info = self.region_embedding.partition(x)
        router_out = self.router.route_patches(patches, info)

        b, num_regions, c, kh, kw = patches.shape
        flat_patches = patches.reshape(b * num_regions, c, kh, kw)
        mixed = None

        weights = router_out.weights.reshape(b * num_regions, self.num_experts)
        if self.use_sparse_weights:
            dispatch_mask = router_out.chosen.reshape(b * num_regions, self.num_experts).bool()
        else:
            dispatch_mask = torch.ones_like(weights, dtype=torch.bool)

        for expert_id, expert in enumerate(self.experts):
            indices = torch.nonzero(dispatch_mask[:, expert_id], as_tuple=False).flatten()
            if indices.numel() == 0:
                continue

            selected = flat_patches.index_select(0, indices)
            expert_out = expert(selected)
            
            expert_weight = weights.index_select(0, indices)[:, expert_id]
            expert_weight = expert_weight.view(-1, 1, 1, 1).to(expert_out.dtype)
            
            if mixed is None:
                mixed = torch.zeros(
                    flat_patches.shape,
                    device=flat_patches.device,
                    dtype=expert_out.dtype,
                )
            mixed.index_add_(0, indices, expert_out * expert_weight)

        if mixed is None:
            mixed = torch.zeros_like(flat_patches)
            
        out_patches = mixed.view(b, num_regions, c, kh, kw)
        out = self.project_out(self.region_embedding.merge(out_patches, info))
        out = out + self.cross_region_mix(out)
        
        return (out, router_out.aux) if return_aux else out


class IlluminationColorExpert(nn.Module):
    """颜色与光照专家"""
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        mid = max(dim // 2, 1)                     
        hidden = max(int(mid * ffn_expansion_factor), 16)  

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(mid, hidden, bias=bias),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, mid, bias=bias),
            nn.Sigmoid()
        )
        self.light_conv = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias),
        )
        self.proj = nn.Conv2d(mid, dim, 1, bias=bias)
        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)                 # 各一半通道
        # 分支1：全局颜色注意力
        w = self.global_pool(x1).view(x1.shape[0], -1)
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1) # [B, mid, 1, 1]
        f_color = x1 * w
        # 分支2：局部光照门控
        g_light = torch.sigmoid(self.light_conv(x2))
        # 门控融合
        out = f_color * g_light
        out = self.proj(out)
        return x + self.res_scale * out


class DetailTextureExpert(nn.Module):
    """细节纹理专家"""
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        mid = max(dim // 2, 1)
        hidden = _make_group_aligned_channels(max(mid * ffn_expansion_factor, 16), mid)

        self.smooth = nn.Sequential(
            nn.Conv2d(mid, hidden, 3, padding=1, groups=mid, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, mid, 1, bias=bias)
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(mid, hidden, 1, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, mid, 3, padding=1, groups=mid, bias=bias),
            nn.Sigmoid()
        )
        self.proj = nn.Conv2d(mid, dim, 1, bias=bias)
        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        # 高频细节 = 原图 - 平滑图（通道数匹配）
        f_detail = x1 - self.smooth(x1)             # [B, mid, H, W]
        g_att = self.spatial_att(x2)
        out = f_detail * g_att
        out = self.proj(out)
        return x + self.res_scale * out


class NoiseCompressionExpert(nn.Module):
    """噪声压缩专家（门控版，5x5 用两个 3x3 深度卷积替代）"""
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        mid = max(dim // 2, 1)
        hidden = max(int(mid * ffn_expansion_factor), 16)

        self.noise_est = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid, hidden, 1, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, mid, 1, bias=bias),
            nn.Sigmoid()
        )
        self.conv_3x3 = nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias)

        self.conv_5x5 = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias),
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias)
        )
        self.proj = nn.Conv2d(mid, dim, 1, bias=bias)
        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        noise_level = self.noise_est(x1)
        f_noise = x1 * noise_level
        g_noise = torch.sigmoid(self.conv_3x3(x2) + self.conv_5x5(x2))
        out = f_noise * g_noise
        out = self.proj(out)
        return x + self.res_scale * out

class FreqStructureExpert(nn.Module):
    """频域结构专家"""
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        mid = max(dim // 2, 1)
        hidden = max(int(mid * 2 * ffn_expansion_factor), 16)  

        self.freq_conv = nn.Sequential(
            nn.Conv2d(mid * 2, hidden, 1, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, mid * 2, 1, bias=bias)
        )
        # 空域门控
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias), 
            nn.Sigmoid()
        )
        self.proj = nn.Conv2d(mid, dim, 1, bias=bias)
        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        B, C2, H, W = x1.shape
        x1_f32 = x1.float()
        x_freq = torch.fft.rfft2(x1_f32, norm='ortho')
        real, imag = x_freq.real, x_freq.imag
        cat = torch.cat([real, imag], dim=1)
        cat = self.freq_conv(cat)               
        cat = cat.float()                        
        out_real, out_imag = cat[:, :C2], cat[:, C2:]
        x_freq_filtered = torch.complex(out_real, out_imag)
        f_freq = torch.fft.irfft2(x_freq_filtered, s=(H, W), norm='ortho').to(x.dtype)
        g_spatial = self.spatial_gate(x2)
        out = f_freq * g_spatial
        out = self.proj(out)
        return x + self.res_scale * out



class DAMoE(nn.Module):
    """
    Degradation-Adaptive Mixture of Experts
    - 仅使用全局统计量生成样本级软门控 (softmax)
    - 四个轻量专家共享门控权重，所有专家均被计算并软加权
    """
    def __init__(self, dim, ffn_expansion_factor, bias, num_experts):
        super().__init__()
        self.num_experts = num_experts
        self.dim = dim

        expert_pool = [
            IlluminationColorExpert,
            DetailTextureExpert,
            NoiseCompressionExpert,
            FreqStructureExpert,
        ]
        self.experts = nn.ModuleList([
            expert_pool[i % len(expert_pool)](dim=dim, ffn_expansion_factor=ffn_expansion_factor, bias=bias) for i in range(num_experts)
        ])

        # --- 增强型门控网络（完全保持你原有的设计） ---
        hidden_gate = max(dim // 2, 16)
        self.gate_net = nn.Sequential(
            nn.Linear(dim * 3, hidden_gate),  # 输入 3*dim
            nn.GELU(),
            nn.Linear(hidden_gate, self.num_experts)
        )

        # 高频能量提取器（保持原样）
        self.high_freq_extractor = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False)
        )
        # 初始化为拉普拉斯边缘检测风格
        with torch.no_grad():
            self.high_freq_extractor[0].weight.fill_(1.0 / 9.0)
            center = torch.zeros_like(self.high_freq_extractor[0].weight)
            center[:, :, 1, 1] = 1.0
            self.high_freq_extractor[0].weight.copy_(center - self.high_freq_extractor[0].weight)

        # 输出投影
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1)

    def _get_degradation_features(self, x):
        B, C, H, W = x.shape
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        std = x.std(dim=(2, 3))
        high_freq = self.high_freq_extractor(x)
        hf_energy = F.adaptive_avg_pool2d(high_freq.abs(), 1).flatten(1)
        return torch.cat([avg, std, hf_energy], dim=1)

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. 门控特征与权重
        deg_feat = self._get_degradation_features(x)
        logits = self.gate_net(deg_feat)                # [B, E]
        mix_w = torch.softmax(logits, dim=1)            # [B, E]

        # 3. 计算所有专家输出并加权求和
        out = 0
        for i, expert in enumerate(self.experts):
            expert_out = expert(x)                      # [B, C, H, W]
            w = mix_w[:, i].view(B, 1, 1, 1)            # [B, 1, 1, 1]
            out = out + expert_out * w

        # 4. 输出投影
        out = self.out_proj(out)
        return out
    


# ===========================================================================
# 基础计算单元：MoDRA -> DAMoE
# ===========================================================================
class RestorationBlock(nn.Module):
    def __init__(self, dim,
                 LayerNorm_type,
                 modra_num_experts=4,
                 damoe_num_experts = 4,
                 ffn_expansion_factor=2.66,
                 modra_region_size=8,
                 modra_overlap_ratio=0.0,
                 modra_top_k=2,
                 noisy_gating=True,
                 bias=False,):
        super().__init__()

        self.norm_modra = LayerNorm(dim, LayerNorm_type)
        self.modra = MoDRA(
            dim=dim,
            region_size=modra_region_size,
            num_experts=modra_num_experts,
            top_k=modra_top_k,
            overlap_ratio=modra_overlap_ratio,
            noisy_gating=noisy_gating,
            use_sparse_weights=True,
        )
        self.modra_scale = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.1)

        self.norm_damoe = LayerNorm(dim, LayerNorm_type)
        self.damoe = DAMoE(
            dim=dim, 
            ffn_expansion_factor=ffn_expansion_factor,
            bias=bias,
            num_experts=damoe_num_experts
            )   # 固定4个专家
        self.damoe_scale = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.1)

    def forward(self, x, return_aux=False):
        # MoDRA
        modra_out, modra_aux = self.modra(self.norm_modra(x), return_aux=True)
        x = x + modra_out * self.modra_scale

        damoe_out = self.damoe(self.norm_damoe(x))
        x = x + damoe_out * self.damoe_scale

        if return_aux:
            return x, modra_aux["load_balance_loss"] 
        return x


# ===========================================================================
# 下采样 / 上采样
# ===========================================================================
class Downsample(nn.Module):
    """卷积 + PixelUnshuffle，下采样 2 倍并让通道翻倍。"""

    def __init__(self, dim):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("Downsample dim must be even because PixelUnshuffle doubles channels.")
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    """卷积 + PixelShuffle，上采样 2 倍并让通道减半。"""

    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)
    

class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        """
        嵌入重叠图像块
        :param in_c: 输入通道数
        :param embed_dim:  嵌入维度
        :param bias:  是否使用偏置
        """
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)  # 3x3卷积层嵌入图像块

    def forward(self, x):
        x = self.proj(x)
        return x

class MoDERIR(nn.Module):
    """
    图像复原网络 (MoDRA + DAMoE)。

    Args:
        in_channels: 输入图像通道数。
        out_channels: 输出图像通道数。
        base_dim: 第一阶段特征通道数，必须为正偶数；训练常用 32 或 48。
        encoder_blocks: 四个编码/瓶颈阶段的 block 数，长度必须为 4。
        decoder_blocks: 三个解码阶段的 block 数，长度必须为 3。
        refinement_blocks: 输出前细化阶段的 block 数。
        modra_num_experts: MoDRA 区域路由注意力专家数量。
        damoe_num_experts: DAMoE 退化自适应专家数量。
        modra_top_k: MoDRA 路由默认选择的专家数量。
        modra_region_sizes: 8 个阶段的区域大小；None 时使用默认配置。
        modra_overlap_ratios: 8 个阶段的区域重叠比例；None 时使用默认配置。
        modra_top_ks: 8 个阶段的 top-k；None 时全部使用 modra_top_k。
        damoe_gate_scope: DAMoE 激活粒度；global 为图像/tile 级专家集合，pixel 为逐像素 top-k。
        ffn_expansion_factor: GDFN 隐藏通道扩张倍率。
        noisy_gating: 训练时是否启用 noisy top-k gating。
    """

    def __init__(
            self,
            in_channels=3,
            out_channels=3,
            base_dim=32,
            encoder_blocks=[4, 6, 6, 8],
            decoder_blocks=[4, 4, 2],
            refinement_blocks=1,
            modra_num_experts=4,
            damoe_num_experts=4,
            modra_top_k=2,
            modra_region_sizes=None,
            modra_overlap_ratios=None,
            modra_top_ks=None,
            ffn_expansion_factor=2,
            LayerNorm_type='WithBias',
            noisy_gating=True,
            bias=False,
    ):
        super().__init__()

        # # 各阶段的 region_size, overlap_ratio, top_k 配置
        # default_region_sizes = (32, 16, 8, 8, 8, 16, 32, 32)
        # default_overlap_ratios = (0.0, 0.05, 0.1, 0.1, 0.1, 0.05, 0.0, 0.0)

        default_region_sizes = (32, 16, 16, 16, 16, 16, 32, 32) 
        default_overlap_ratios = (0.0, 0.25, 0.25, 0.5, 0.25, 0.25, 0.25, 0.0)

        stage_region_sizes = tuple(
            default_region_sizes if modra_region_sizes is None else modra_region_sizes
        )
        stage_overlap_ratios = tuple(
            default_overlap_ratios if modra_overlap_ratios is None else modra_overlap_ratios
        )
        stage_top_ks = tuple((modra_top_k,) * 8 if modra_top_ks is None else modra_top_ks)
        if len(stage_region_sizes) != 8:
            raise ValueError("modra_region_sizes must have length 8.")
        if len(stage_overlap_ratios) != 8:
            raise ValueError("modra_overlap_ratios must have length 8.")
        if len(stage_top_ks) != 8:
            raise ValueError("modra_top_ks must have length 8.")
        if any(k < 1 or k > modra_num_experts for k in stage_top_ks):
            raise ValueError("Each MoDRA top-k must satisfy 1 <= top_k <= modra_num_experts.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.pad_multiple = 8

        dim1 = base_dim
        dim2 = base_dim * 2
        dim3 = base_dim * 4
        dim4 = base_dim * 8

        self.patch_embed = OverlapPatchEmbed(in_c=in_channels, embed_dim=base_dim, bias=False)

        # ---------------- Encoder ----------------
        self.encoder1 = self._make_stage(
            dim1, encoder_blocks[0], modra_num_experts, damoe_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[0], stage_overlap_ratios[0], stage_top_ks[0], noisy_gating, bias=True 
        )
        self.down1_2 = Downsample(dim1)

        self.encoder2 = self._make_stage(
            dim2, encoder_blocks[1], modra_num_experts, damoe_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[1], stage_overlap_ratios[1], stage_top_ks[1], noisy_gating, bias=True
        )
        self.down2_3 = Downsample(dim2)

        self.encoder3 = self._make_stage(
            dim3, encoder_blocks[2], modra_num_experts, damoe_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[2], stage_overlap_ratios[2], stage_top_ks[2], noisy_gating, bias=True
        )
        self.down3_latent = Downsample(dim3)

        # ---------------- Latent ----------------
        self.latent = self._make_stage(
            dim4, encoder_blocks[3], modra_num_experts, damoe_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[3], stage_overlap_ratios[3], stage_top_ks[3],  noisy_gating, bias=True
        )

        # ---------------- Decoder (cat skip) ----------------
        self.up_latent_3 = Upsample(dim4)
        self.skip3 = nn.Conv2d(dim3 * 2, dim3, kernel_size=1)
        self.decoder3 = self._make_stage(
            dim3, decoder_blocks[0], modra_num_experts, damoe_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[4], stage_overlap_ratios[4], stage_top_ks[4], noisy_gating, bias=bias
        )

        self.up3_2 = Upsample(dim3)
        self.skip2 = nn.Conv2d(dim2 * 2, dim2, kernel_size=1)
        self.decoder2 = self._make_stage(
            dim2, decoder_blocks[1], modra_num_experts, damoe_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[5], stage_overlap_ratios[5], stage_top_ks[5], noisy_gating, bias=bias
        )

        self.up2_1 = Upsample(dim2)
        self.skip1 = nn.Conv2d(dim1 * 2, dim1, kernel_size=1)
        self.decoder1 = self._make_stage(
            dim1, decoder_blocks[2], modra_num_experts, damoe_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[6], stage_overlap_ratios[6], stage_top_ks[6], noisy_gating, bias=bias
        )

        # ---------------- Refinement ----------------
        self.refinement = self._make_stage(
            dim1, refinement_blocks, modra_num_experts, damoe_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[7], stage_overlap_ratios[7], stage_top_ks[7], noisy_gating, bias=bias
        )

        self.output = nn.Conv2d(dim1, out_channels, kernel_size=3, stride=1, padding=1)

    @staticmethod
    def _make_stage(dim, depth, modra_num_experts, damoe_num_experts, ffn_expansion_factor, LayerNorm_type,
                    modra_region_size, modra_overlap_ratio, modra_top_k, noisy_gating, bias):
        return nn.ModuleList([
            RestorationBlock(
                dim=dim,
                LayerNorm_type=LayerNorm_type,
                modra_num_experts=modra_num_experts,
                damoe_num_experts=damoe_num_experts,
                ffn_expansion_factor=ffn_expansion_factor,
                modra_region_size=modra_region_size,
                modra_overlap_ratio=modra_overlap_ratio,
                modra_top_k=modra_top_k,
                noisy_gating=noisy_gating,
                bias=bias
            ) for _ in range(depth)
        ])

    @staticmethod
    def _forward_stage(stage, x, records, return_aux=False):
        for block in stage:
            if return_aux:
                x, loss_scalar = block(x, return_aux=True)
                records.append(loss_scalar)
            else:
                x = block(x, return_aux=False)
        return x

    @staticmethod
    def _aggregate_aux(records, ref):
        if not records:
            return {"modra_balance_loss": ref.new_tensor(0.0)}
        modra_balance_loss = torch.stack(records).mean()
        return {"modra_balance_loss": modra_balance_loss}

    def forward(self, x, return_aux=False):
        inp = x
        x, original_hw = _pad_to_stride(x, self.pad_multiple)
        records = []

        # 浅层特征
        x1 = self.patch_embed(x) 

        # Encoder
        x1 = self._forward_stage(self.encoder1, x1, records, return_aux=return_aux)
        x2 = self.down1_2(x1)
        x2 = self._forward_stage(self.encoder2, x2, records, return_aux=return_aux)
        x3 = self.down2_3(x2)
        x3 = self._forward_stage(self.encoder3, x3, records, return_aux=return_aux)

        # Latent
        xl = self.down3_latent(x3)
        xl = self._forward_stage(self.latent, xl, records, return_aux=return_aux)

        # Decoder with concat skip
        y3 = self.up_latent_3(xl)
        y3 = self.skip3(torch.cat([y3, x3], dim=1))
        y3 = self._forward_stage(self.decoder3, y3, records, return_aux=return_aux)

        y2 = self.up3_2(y3)
        y2 = self.skip2(torch.cat([y2, x2], dim=1))
        y2 = self._forward_stage(self.decoder2, y2, records, return_aux=return_aux)

        y1 = self.up2_1(y2)
        y1 = self.skip1(torch.cat([y1, x1], dim=1))
        y1 = self._forward_stage(self.decoder1, y1, records, return_aux=return_aux)

        # Refinement + output
        y1 = self._forward_stage(self.refinement, y1, records, return_aux=return_aux)
        residual = self.output(y1)
        residual = _crop(residual, *original_hw)

        if self.in_channels == self.out_channels:
            out = inp + residual
        else:
            out = residual

        if return_aux:
            return out, self._aggregate_aux(records, out)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MoDERIR(
        in_channels=3,
        out_channels=3,
        base_dim=48,
        encoder_blocks=[4, 6, 6, 8],
        decoder_blocks=[4, 4, 2],
        refinement_blocks=1,
        modra_num_experts=4,
        damoe_num_experts=4,
        modra_top_k=1,
        noisy_gating=True,
    ).to(device)

    x = torch.randn(1, 3, 128, 128, device=device)

    model.eval()
    with torch.no_grad():
        y, aux = model(x, return_aux=True)

    expected_shape = (1, 3, 128, 128)
    assert tuple(y.shape) == expected_shape, (
        f"Output shape {tuple(y.shape)} != expected shape {expected_shape}"
    )
    infer_mem = torch.cuda.max_memory_allocated() / 1024 ** 2
    print("MoDERIR sanity test")
    print(f"  device:                 {device}")
    print(f"  input:                  {tuple(x.shape)}")
    print(f"  output:                 {tuple(y.shape)}")
    print(f"  params:                 {count_parameters(model) / 1e6:.2f} M")
    print(f"  infer peak memory:   {infer_mem:>10.3f} MB")  # ← 推理显存
    print(f"  modra_balance_loss:     {aux['modra_balance_loss'].item():.6f}")

    model.train()
    torch.cuda.reset_peak_memory_stats()
    y_train, aux_train = model(x, return_aux=True)
    loss = (
        F.l1_loss(y_train, x)
        + 0.1 * aux_train["modra_balance_loss"]
    )
    loss.backward()
    print(f"  train loss:          {loss.item():.6f}")
    print("  backward:            OK")
    train_mem = torch.cuda.max_memory_allocated() / 1024 ** 2
    print(f"  train peak memory:   {train_mem:>10.3f} MB")  # ← 训练显存
    # try:
    #     from fvcore.nn import FlopCountAnalysis, flop_count_table

    #     model.eval()
    #     flops = FlopCountAnalysis(model, x[:1])
    #     flops.unsupported_ops_warnings(False)
    #     flops.uncalled_modules_warnings(False)
    #     print(flop_count_table(flops, max_depth=2))
    # except Exception as exc:
    #     print(f"  [fvcore not available, skip FLOPs: {exc}]")

