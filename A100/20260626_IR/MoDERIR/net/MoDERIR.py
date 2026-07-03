import math
import torch
import numbers
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


# ---------------------- 工具函数（原样保留）---------------------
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


# ---------------------- LayerNorm 系列（原样）---------------------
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


# ---------------------- 路由 MLP（原样）---------------------
class RouterMLP(nn.Module):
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


# ---------------------- 区域分区/合并（原样，但删除了设备缓存）---------------------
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
    def __init__(self):
        super().__init__()
        # 删除缓存，避免设备不匹配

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

            # 直接计算归一化因子，无缓存
            ones = torch.ones(1, K * K, N, device=x.device, dtype=x.dtype)
            norm = F.fold(ones, (eH, eW), (K, K), stride=(R, R))
            x = x / norm.clamp_min(1e-6)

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
        patches, info = self.partition(x)
        b, n_regions, c, kh, kw = patches.shape
        tokens = patches.permute(0, 2, 1, 3, 4).contiguous()
        tokens = tokens.view(b, c * n_regions, kh * kw)
        return tokens, info

    def feature_to_region_tokens(self, x):
        patches, info = self.partition(x)
        b, n_regions, c, kh, kw = patches.shape
        tokens = patches.contiguous().view(b, n_regions, c, kh * kw)
        return tokens, info

    def tokens_to_feature(self, tokens, info):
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


# ---------------------- 新：多尺度区域特征提取器（优化1）---------------------
class MultiScaleRegionFeatExtractor(nn.Module):
    def __init__(self, in_channels, feature_dim=64):
        super().__init__()
        hidden = max(in_channels // 2, 16)
        
        # 分支1：局部细节（去雨）- 深度卷积
        self.local_net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, 
                      groups=in_channels, bias=False),  # 输入=输出=in_channels
            nn.ReLU(inplace=True)
        )
        # 分支2：全局散射（去雾）- 空洞深度卷积
        self.global_net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 7, padding=6,
                      groups=in_channels, dilation=2, bias=False),
            nn.ReLU(inplace=True)
        )
        # 融合层：将两个分支（各in_channels维）降维到feature_dim
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels * 2, feature_dim, 1, bias=False),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1)
        )

    def forward(self, patches_bn):
        # patches_bn: (B*N, C, K, K)
        feat_local = self.local_net(patches_bn)
        feat_global = self.global_net(patches_bn)
        return self.fuse(torch.cat([feat_local, feat_global], dim=1))


# ---------------------- 新：退化提示生成器（优化3）---------------------
class DegradationPromptGenerator(nn.Module):
    """在瓶颈处生成全局退化嵌入，用于指导路由"""
    def __init__(self, dim, num_prompts=4, num_heads=8, out_dim=32):
        super().__init__()
        self.num_prompts = num_prompts
        self.prompts = nn.Parameter(torch.randn(1, num_prompts, dim))
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        # 将多prompt压缩为固定维度的嵌入
        self.compress = nn.Linear(dim, out_dim)

    def forward(self, x):
        # x: [B, C, H, W] (Latent特征)
        B, C, H, W = x.shape
        x_flat = x.flatten(2).permute(0, 2, 1)   # [B, H*W, C]
        prompts = self.prompts.expand(B, -1, -1) # [B, num_prompts, C]
        attn_out, _ = self.cross_attn(prompts, x_flat, x_flat)  # [B, num_prompts, C]
        prompt_embed = self.compress(attn_out.mean(dim=1))      # [B, out_dim]
        return prompt_embed


# ---------------------- 新 RouterOutput 含 alphas（优化2）---------------------
class RouterOutput:
    def __init__(self, weights, dense_scores, chosen, logits,
                 clean_logits, noise_std, info, aux, alphas):
        self.weights = weights
        self.dense_scores = dense_scores
        self.chosen = chosen
        self.logits = logits
        self.clean_logits = clean_logits
        self.noise_std = noise_std
        self.info = info
        self.aux = aux
        self.alphas = alphas   # 新增：动态混合系数


# ---------------------- 路由器（融合优化1,2,3）---------------------
class RegionAwarePixelDistributionRouter(nn.Module):
    def __init__(self, dim, region_size, num_experts, top_k=2, overlap_ratio=0.0,
                 noisy_gating=True, use_sparse_weights=True, noise_epsilon=1e-2,
                 feat_dim=64):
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

        # 优化1：多尺度特征提取器
        self.feat_extractor = MultiScaleRegionFeatExtractor(dim, feature_dim=feat_dim)

        # 路由相关MLP
        router_in_dim = feat_dim * 2
        self.score_mlp = RouterMLP(router_in_dim, max(router_in_dim * 2, 64), num_experts)
        self.alpha_mlp = RouterMLP(router_in_dim, max(router_in_dim * 2, 64), num_experts)
        self.noise_mlp = RouterMLP(router_in_dim, max(router_in_dim * 2, 64), num_experts)


    def route_patches(self, patches, info, prompt_embed=None):
        B, N, C, K, _ = patches.shape
        flat_patches = patches.reshape(B * N, C, K, K)
        region_feat = self.feat_extractor(flat_patches)   # [B*N, feat_dim]
        region_feat = region_feat.view(B, N, -1)          # [B, N, feat_dim]

        # 优化3：注入退化提示
        if prompt_embed is None:
            prompt_expand = torch.zeros_like(region_feat)
        else:
            prompt_expand = prompt_embed.unsqueeze(1).expand(-1, N, -1)

        router_input = torch.cat([region_feat, prompt_expand], dim=-1)

        clean_logits = self.score_mlp(router_input)

        logits = clean_logits
        noise_std = None
        if self.training and self.noisy_gating:
            # ✅ 修复：noise_mlp 也应使用包含 prompt 的 router_input
            noise_std = F.softplus(self.noise_mlp(router_input)) + self.noise_epsilon
            logits = clean_logits + torch.randn_like(clean_logits) * noise_std

        dense_scores = torch.softmax(logits, dim=-1)
        chosen = _topk_mask(logits, self.top_k)

        if self.use_sparse_weights:
            sparse_logits = logits.masked_fill(chosen < 0.5, torch.finfo(logits.dtype).min)
            weights = torch.softmax(sparse_logits, dim=-1) * chosen
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            weights = dense_scores


        alphas = torch.sigmoid(self.alpha_mlp(router_input))

        # 负载均衡损失
        importance = weights.sum(dim=(0, 1))
        soft_load = dense_scores.sum(dim=(0, 1))
        aux = {"load_balance_loss": _cv_squared(importance) + _cv_squared(soft_load)}

        return RouterOutput(weights, dense_scores, chosen, logits,
                            clean_logits, noise_std, info, aux, alphas)

    def forward(self, x, prompt_embed=None):
        patches, info = self.region_embedding.partition(x)
        return self.route_patches(patches, info, prompt_embed)


# ---------------------- 基础模块（原样）---------------------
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


# ---------------------- 修改：HybridBlockExpert（含动态Alpha，优化2）---------------------
class HybridBlockExpert(nn.Module):
    def __init__(
        self,
        dim: int,
        naf_kernel_size: int = 3,
        mdt_num_heads: int = 4,
    ):
        super().__init__()
        self.dim = dim
        self.half_dim = dim >> 1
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
        self.merge_dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)

    # 去掉 _channel_shuffle，保持通道语义

    def _naf_forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.naf_ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        y = self.naf_dconv(self.naf_conv1(y))
        y = self.naf_sg(y)
        sca = self.naf_sca(y)
        y = y * sca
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
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.mdt_num_heads, h=h, w=w)
        return self.mdt_proj(out)

    def forward(self, patches: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """
        patches: (B*N, C, K, K)
        alpha:   (B*N, 1)  控制NAF的比例，0~1
        """
        if patches.numel() == 0:
            return patches

        half = self.half_dim
        # 前一半通道走MDT，后一半走NAF（保持简单直接，无需混洗）
        out_naf = self._naf_forward(patches[:, half:])
        out_mdt = self._mdt_forward(patches[:, :half])

        # 动态混合
        alpha_exp = alpha.view(-1, 1, 1, 1).to(out_naf.dtype)
        # 对两半分别混合，然后拼接
        mixed_naf = alpha_exp * out_naf + (1 - alpha_exp) * out_mdt
        mixed_mdt = (1 - alpha_exp) * out_naf + alpha_exp * out_mdt
        merged = torch.cat([mixed_naf, mixed_mdt], dim=1)

        return self.merge_dw(merged)


# ---------------------- 修改：MoDRA（集成新Router和专家）---------------------
class MoDRA(nn.Module):
    def __init__(self, dim, region_size=8, num_experts=4, top_k=2, overlap_ratio=0.0,
                 noisy_gating=True, use_sparse_weights=True, prompt_feat_dim=64):
        super().__init__()
        self.dim = dim
        self.num_experts = num_experts
        self.use_sparse_weights = use_sparse_weights
        
        self.region_embedding = RegionEmbedding(region_size, overlap_ratio)
        self.router = RegionAwarePixelDistributionRouter(
            dim=dim, region_size=region_size, num_experts=num_experts,
            top_k=top_k, overlap_ratio=overlap_ratio, 
            noisy_gating=noisy_gating, use_sparse_weights=use_sparse_weights,
            feat_dim=prompt_feat_dim
        )
        
        # 专家配置（不再包含 mix_ratio）
        expert_configs = [
            dict(naf_kernel_size=3, mdt_num_heads=8),  # E0
            dict(naf_kernel_size=3, mdt_num_heads=4),  # E1
            dict(naf_kernel_size=7, mdt_num_heads=4),  # E2
            dict(naf_kernel_size=7, mdt_num_heads=8),  # E3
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

    def forward(self, x, prompt_embed=None, return_aux=False):
        patches, info = self.region_embedding.partition(x)
        router_out = self.router.route_patches(patches, info, prompt_embed)

        b, num_regions, c, kh, kw = patches.shape
        flat_patches = patches.reshape(b * num_regions, c, kh, kw)
        flat_alphas = router_out.alphas.reshape(b * num_regions, self.num_experts)
        flat_weights = router_out.weights.reshape(b * num_regions, self.num_experts)
        flat_chosen = router_out.chosen.reshape(b * num_regions, self.num_experts)

        mixed = None

        for expert_id, expert in enumerate(self.experts):
            indices = torch.nonzero(flat_chosen[:, expert_id], as_tuple=False).flatten()
            if indices.numel() == 0:
                continue

            selected = flat_patches.index_select(0, indices)
            expert_alpha = flat_alphas.index_select(0, indices)[:, expert_id]
            expert_out = expert(selected, expert_alpha)
            
            expert_weight = flat_weights.index_select(0, indices)[:, expert_id]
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


# ---------------------- 全局上下文（原样，但建议优化，此处保留）---------------------
class GlobalContextBlock(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.norm = LayerNorm(dim, 'WithBias')
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        
    def forward(self, x):
        B, C, H, W = x.shape
        y = self.norm(x)
        qkv = self.qkv(y)
        q, k, v = qkv.chunk(3, dim=1)
        
        q = rearrange(q, 'b (h d) H W -> b h (H W) d', h=self.num_heads)
        k = rearrange(k, 'b (h d) H W -> b h (H W) d', h=self.num_heads)
        v = rearrange(v, 'b (h d) H W -> b h (H W) d', h=self.num_heads)
        
        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = attn.softmax(dim=-1)
        out = (attn @ v)
        out = rearrange(out, 'b h (H W) d -> b (h d) H W', H=H, W=W)
        return x + self.proj(out)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim*ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class ConditionalFeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, prompt_feat_dim, bias):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, 
                                kernel_size=3, stride=1, padding=1, 
                                groups=hidden_features * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

        # 条件调制模块：用prompt生成scale和shift
        self.scale_net = nn.Linear(prompt_feat_dim, hidden_features)
        self.shift_net = nn.Linear(prompt_feat_dim, hidden_features)

    def forward(self, x, prompt_embed=None):
        """
        x: (B, C, H, W)
        prompt_embed: (B, prompt_feat_dim) 或 None
        """
        # 标准GDFN前向
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)   # x1, x2: (B, hidden_features, H, W)
        x = F.gelu(x1) * x2                       # 门控激活

        # 条件调制（若prompt可用）
        if prompt_embed is not None:
            scale = self.scale_net(prompt_embed).unsqueeze(-1).unsqueeze(-1)  # (B, hidden, 1, 1)
            shift = self.shift_net(prompt_embed).unsqueeze(-1).unsqueeze(-1)
            x = x * scale + shift

        x = self.project_out(x)
        return x

# ---------------------- 修改：RestorationBlock（支持prompt_embed）---------------------
class RestorationBlock(nn.Module):
    def __init__(self, dim,
                 LayerNorm_type,
                 modra_num_experts=4,
                 ffn_expansion_factor=2.66,
                 modra_region_size=8,
                 modra_overlap_ratio=0.0,
                 modra_top_k=2,
                 noisy_gating=True,
                 prompt_feat_dim=64,
                 bias=False):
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
            prompt_feat_dim=prompt_feat_dim,
        )

        self.norm_ffn = LayerNorm(dim, LayerNorm_type)
        # self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
        self.ffn = ConditionalFeedForward(dim, ffn_expansion_factor, prompt_feat_dim, bias)

    def forward(self, x, prompt_embed=None, return_aux=False):
        # MoDRA
        modra_out, modra_aux = self.modra(self.norm_modra(x), prompt_embed, return_aux=True)
        x = x + modra_out 

        ffn_out = self.ffn(self.norm_ffn(x), prompt_embed)
        x = x + ffn_out 

        if return_aux:
            return x, modra_aux["load_balance_loss"] 
        return x


# ---------------------- 下采样/上采样（原样）---------------------
class Downsample(nn.Module):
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
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


# ---------------------- 主模型：MoDERIR（集成所有优化）---------------------
class MoDERIR(nn.Module):
    def __init__(
            self,
            in_channels=3,
            out_channels=3,
            base_dim=48,
            encoder_blocks=[4, 4, 6, 6],
            decoder_blocks=[4, 4, 2],
            refinement_blocks=1,
            modra_num_experts=4,
            modra_top_k=2,
            modra_region_sizes=None,
            modra_overlap_ratios=None,
            modra_top_ks=None,
            ffn_expansion_factor=2.66,
            LayerNorm_type='WithBias',
            noisy_gating=True,
            bias=False,
            prompt_feat_dim=64,          
    ):
        super().__init__()

        # 各阶段的 region_size, overlap_ratio, top_k 配置（原样）
        default_region_sizes = (32, 16, 8, 8, 8, 16, 32, 32)
        default_overlap_ratios = (0.0, 0.05, 0.1, 0.1, 0.1, 0.05, 0.0, 0.0)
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
            dim1, encoder_blocks[0], modra_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[0], stage_overlap_ratios[0], stage_top_ks[0],
            noisy_gating, bias, prompt_feat_dim
        )
        self.down1_2 = Downsample(dim1)

        self.encoder2 = self._make_stage(
            dim2, encoder_blocks[1], modra_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[1], stage_overlap_ratios[1], stage_top_ks[1],
            noisy_gating, bias, prompt_feat_dim
        )
        self.down2_3 = Downsample(dim2)

        self.encoder3 = self._make_stage(
            dim3, encoder_blocks[2], modra_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[2], stage_overlap_ratios[2], stage_top_ks[2],
            noisy_gating, bias, prompt_feat_dim
        )
        self.down3_latent = Downsample(dim3)

        # ---------------- Latent ----------------
        self.latent = self._make_stage(
            dim4, encoder_blocks[3], modra_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[3], stage_overlap_ratios[3], stage_top_ks[3],
            noisy_gating, bias, prompt_feat_dim
        )
        self.global_ctx = GlobalContextBlock(dim4, num_heads=8)

        # 优化3：退化提示生成器（在瓶颈处）
        self.prompt_generator = DegradationPromptGenerator(
            dim=dim4,
            num_prompts=4,
            num_heads=8,
            out_dim=prompt_feat_dim   # 与router特征维度一致
        )

        # ---------------- Decoder (cat skip) ----------------
        self.up_latent_3 = Upsample(dim4)
        self.skip3 = nn.Conv2d(dim3 * 2, dim3, kernel_size=1)
        self.decoder3 = self._make_stage(
            dim3, decoder_blocks[0], modra_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[4], stage_overlap_ratios[4], stage_top_ks[4],
            noisy_gating, bias, prompt_feat_dim
        )

        self.up3_2 = Upsample(dim3)
        self.skip2 = nn.Conv2d(dim2 * 2, dim2, kernel_size=1)
        self.decoder2 = self._make_stage(
            dim2, decoder_blocks[1], modra_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[5], stage_overlap_ratios[5], stage_top_ks[5],
            noisy_gating, bias, prompt_feat_dim
        )

        self.up2_1 = Upsample(dim2)
        self.skip1 = nn.Conv2d(dim1 * 2, dim1, kernel_size=1)
        self.decoder1 = self._make_stage(
            dim1, decoder_blocks[2], modra_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[6], stage_overlap_ratios[6], stage_top_ks[6],
            noisy_gating, bias, prompt_feat_dim
        )

        # ---------------- Refinement ----------------
        self.refinement = self._make_stage(
            dim1, refinement_blocks, modra_num_experts, ffn_expansion_factor, LayerNorm_type,
            stage_region_sizes[7], stage_overlap_ratios[7], stage_top_ks[7],
            noisy_gating, bias, prompt_feat_dim
        )

        self.output = nn.Conv2d(dim1, out_channels, kernel_size=3, stride=1, padding=1)

    @staticmethod
    def _make_stage(dim, depth, modra_num_experts, ffn_expansion_factor, LayerNorm_type,
                    modra_region_size, modra_overlap_ratio, modra_top_k,
                    noisy_gating, bias, prompt_feat_dim):
        return nn.ModuleList([
            RestorationBlock(
                dim=dim,
                LayerNorm_type=LayerNorm_type,
                modra_num_experts=modra_num_experts,
                ffn_expansion_factor=ffn_expansion_factor,
                modra_region_size=modra_region_size,
                modra_overlap_ratio=modra_overlap_ratio,
                modra_top_k=modra_top_k,
                noisy_gating=noisy_gating,
                prompt_feat_dim=prompt_feat_dim,
                bias=bias
            ) for _ in range(depth)
        ])

    @staticmethod
    def _forward_stage(stage, x, prompt_embed, records, return_aux):
        for block in stage:
            if return_aux:
                x, loss_scalar = block(x, prompt_embed, return_aux=True)
                records.append(loss_scalar)
            else:
                x = block(x, prompt_embed, return_aux=False)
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

        # Encoder (不注入prompt)
        x1 = self._forward_stage(self.encoder1, x1, None, records, return_aux)
        x2 = self.down1_2(x1)
        x2 = self._forward_stage(self.encoder2, x2, None, records, return_aux)
        x3 = self.down2_3(x2)
        x3 = self._forward_stage(self.encoder3, x3, None, records, return_aux)

        # Latent
        xl = self.down3_latent(x3)
        xl = self._forward_stage(self.latent, xl, None, records, return_aux)
        xl = self.global_ctx(xl)

        # ===== 关键：在瓶颈处生成退化提示 =====
        prompt_embed = self.prompt_generator(xl)  # [B, prompt_feat_dim]

        # Decoder with concat skip (注入prompt)
        y3 = self.up_latent_3(xl)
        y3 = self.skip3(torch.cat([y3, x3], dim=1))
        y3 = self._forward_stage(self.decoder3, y3, prompt_embed, records, return_aux)

        y2 = self.up3_2(y3)
        y2 = self.skip2(torch.cat([y2, x2], dim=1))
        y2 = self._forward_stage(self.decoder2, y2, prompt_embed, records, return_aux)

        y1 = self.up2_1(y2)
        y1 = self.skip1(torch.cat([y1, x1], dim=1))
        y1 = self._forward_stage(self.decoder1, y1, prompt_embed, records, return_aux)

        # Refinement + output (注入prompt)
        y1 = self._forward_stage(self.refinement, y1, prompt_embed, records, return_aux)
        residual = self.output(y1)
        residual = _crop(residual, *original_hw)

        if self.in_channels == self.out_channels:
            out = inp + residual
        else:
            out = residual

        if return_aux:
            return out, self._aggregate_aux(records, out)
        return out


# ---------------------- 测试代码（可选）---------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MoDERIR().to(device)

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
    try:
        from fvcore.nn import FlopCountAnalysis, flop_count_table

        model.eval()
        flops = FlopCountAnalysis(model, x[:1])
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        print(flop_count_table(flops, max_depth=2))
    except Exception as exc:
        print(f"  [fvcore not available, skip FLOPs: {exc}]")