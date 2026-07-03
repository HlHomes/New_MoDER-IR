import math
import torch
import numbers
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


# ===================== 工具函数（保持原样） =====================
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


# ===================== LayerNorm 工具 =====================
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


# ===================== Router MLP =====================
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


# ===================== 区域划分/合并（保持原样） =====================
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
        self._norm_cache = {}

    def _get_normalizer(self, B, C, eH, eW, K, R, device, dtype):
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
        patches = tokens.view(b, info.channels, n_regions, info.kernel_size, info.kernel_size)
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
        patches = tokens.contiguous().view(b, n_regions, c, info.kernel_size, info.kernel_size)
        return self.merge(patches, info)


# ===================== 原 Router、HybridBlockExpert 等（保持完全不变） =====================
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


class RegionAwarePixelDistributionRouter(nn.Module):
    def __init__(self, dim, region_size, num_experts, top_k=2, overlap_ratio=0.0,
                 noisy_gating=True, use_sparse_weights=True, noise_epsilon=1e-2):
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
        self.score_mlp = RouterMLP(6, dim, num_experts)
        self.noise_mlp = RouterMLP(6, dim, num_experts)

    @staticmethod
    def _region_features(patches):
        region_mean = patches.mean(dim=(2, 3, 4))
        region_std = patches.flatten(2).std(dim=-1, unbiased=False)
        region_abs = patches.abs().mean(dim=(2, 3, 4))
        region_energy = patches.pow(2).mean(dim=(2, 3, 4)).sqrt()
        if patches.shape[-2] > 1:
            grad_h = (patches[..., 1:, :] - patches[..., :-1, :]).abs()
            grad_h = grad_h.mean(dim=(2, 3, 4))
        else:
            grad_h = region_mean.new_zeros(region_mean.shape)
        if patches.shape[-1] > 1:
            grad_w = (patches[..., 1:] - patches[..., :-1]).abs()
            grad_w = grad_w.mean(dim=(2, 3, 4))
        else:
            grad_w = region_mean.new_zeros(region_mean.shape)
        return torch.stack(
            [region_mean, region_std, region_abs, region_energy, grad_h, grad_w], dim=-1)

    def route_patches(self, patches, info):
        region_feat = self._region_features(patches)
        clean_logits = self.score_mlp(region_feat)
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
        importance = weights.sum(dim=(0, 1))
        soft_load = dense_scores.sum(dim=(0, 1))
        aux = {"load_balance_loss": _cv_squared(importance) + _cv_squared(soft_load)}
        return RouterOutput(weights, dense_scores, chosen, logits,
                            clean_logits, noise_std, info, aux)

    def forward(self, x):
        patches, info = self.region_embedding.partition(x)
        return self.route_patches(patches, info)


class HybridBlockExpert(nn.Module):
    def __init__(self, dim: int, mix_ratio: float = 0.5, naf_kernel_size: int = 3,
                 mdt_num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.half_dim = dim >> 1
        self.mix_ratio = mix_ratio
        self.mdt_num_heads = mdt_num_heads
        self.mdt_head_dim = self.half_dim // mdt_num_heads

        naf_pad = naf_kernel_size >> 1
        naf_gate_dim = self.half_dim << 1
        self.naf_ln = nn.LayerNorm(self.half_dim)
        self.naf_conv1 = nn.Conv2d(self.half_dim, naf_gate_dim, 1, bias=False)
        self.naf_dconv = nn.Conv2d(naf_gate_dim, naf_gate_dim, naf_kernel_size,
                                   padding=naf_pad, groups=naf_gate_dim, bias=False)
        self.naf_sca_fc = nn.Conv2d(self.half_dim, naf_gate_dim, 1, bias=True)
        self.naf_proj = nn.Conv2d(naf_gate_dim, self.half_dim, 1, bias=False)

        self.mdt_ln = nn.LayerNorm(self.half_dim)
        self.mdt_qkv = nn.Conv2d(self.half_dim, self.half_dim * 3, 1, bias=False)
        self.mdt_qkv_dwconv = nn.Conv2d(self.half_dim * 3, self.half_dim * 3, 3,
                                        padding=1, groups=self.half_dim * 3, bias=False)
        self.mdt_temperature = 1.0
        self.mdt_proj = nn.Conv2d(self.half_dim, self.half_dim, 1, bias=False)

        self.merge_norm = nn.GroupNorm(num_groups=dim, num_channels=dim)
        self.merge_dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self._init_weights()

    def _init_weights(self):
        for m in [self.naf_conv1, self.naf_proj, self.mdt_qkv, self.mdt_proj]:
            nn.init.xavier_uniform_(m.weight)
        for m in [self.naf_dconv, self.mdt_qkv_dwconv, self.merge_dw]:
            nn.init.ones_(m.weight)
        nn.init.zeros_(self.naf_sca_fc.weight)
        nn.init.ones_(self.naf_sca_fc.bias)

    @staticmethod
    def _channel_shuffle(x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x.view(b, 2, c >> 1, h, w)
        x = x.transpose(1, 2).contiguous()
        return x.view(b, c, h, w)

    def _naf_forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.naf_ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        gate = self.naf_dconv(self.naf_conv1(y))
        sca = self.naf_sca_fc(F.adaptive_avg_pool2d(y, 1))
        return self.naf_proj(gate * sca)

    def _mdt_forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        y = self.mdt_ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        qkv = self.mdt_qkv_dwconv(self.mdt_qkv(y))
        q, k, v = qkv.chunk(3, dim=1)
        q = q.view(b, self.mdt_num_heads, self.mdt_head_dim, n)
        k = k.view(b, self.mdt_num_heads, self.mdt_head_dim, n)
        v = v.view(b, self.mdt_num_heads, self.mdt_head_dim, n)
        q = F.normalize(q, dim=-2)
        k = F.normalize(k, dim=-2)
        attn = torch.matmul(k.transpose(-2, -1), q) * self.mdt_temperature
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(v, attn).contiguous().view(b, c, h, w)
        return self.mdt_proj(out)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        if patches.numel() == 0:
            return patches
        x = self._channel_shuffle(patches)
        half = self.half_dim
        out_naf = self._naf_forward(x[:, :half])
        out_mdt = self._mdt_forward(x[:, half:])
        merged = torch.cat([self.mix_ratio * out_naf, (1.0 - self.mix_ratio) * out_mdt], dim=1)
        merged = self.merge_norm(merged)
        return self.merge_dw(merged)


# ===================== 多尺度 MoDRA（新核心模块） =====================
class MultiScaleMoDRA(nn.Module):
    """
    多尺度区域路由 MoE：
    - 第一级：根据全局特征为每个样本选择一个最优尺度（Top-1 稀疏）。
    - 第二级：在所选尺度内，复用原有的 RegionAwarePixelDistributionRouter 进行专家选择。
    - 专家池在所有尺度间共享。
    - 输出融合特征图及辅助损失（专家负载均衡 + 尺度平衡）。
    """
    def __init__(self, dim, scale_configs, num_experts, top_k=2,
                 noisy_gating=True, use_sparse_weights=True, scale_top_k=1):
        super().__init__()
        self.dim = dim
        self.num_scales = len(scale_configs)
        self.scale_top_k = scale_top_k
        self.use_sparse_weights = use_sparse_weights

        # 为每个尺度创建独立的 RegionEmbedding 和 Router
        self.region_embeds = nn.ModuleList()
        self.routers = nn.ModuleList()
        for cfg in scale_configs:
            rs = cfg['region_size']
            ov = cfg.get('overlap_ratio', 0.0)
            self.region_embeds.append(RegionEmbedding(rs, ov))
            self.routers.append(
                RegionAwarePixelDistributionRouter(
                    dim=dim, region_size=rs, num_experts=num_experts,
                    top_k=top_k, overlap_ratio=ov, noisy_gating=noisy_gating,
                    use_sparse_weights=use_sparse_weights))

        # 专家池：与原 MoDRA 相同配置
        expert_configs = [
            dict(mix_ratio=0.2, naf_kernel_size=3, mdt_num_heads=8),
            dict(mix_ratio=0.5, naf_kernel_size=3, mdt_num_heads=4),
            dict(mix_ratio=0.5, naf_kernel_size=7, mdt_num_heads=4),
            dict(mix_ratio=0.8, naf_kernel_size=7, mdt_num_heads=8),
        ]
        self.experts = nn.ModuleList([
            HybridBlockExpert(dim=dim, **expert_configs[i % len(expert_configs)])
            for i in range(num_experts)
        ])

        # 第一级路由：尺度选择器
        hidden = max(dim // 4, 8)
        self.scale_router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.num_scales)
        )

        self.project_out = nn.Conv2d(dim, dim, 1)
        self.cross_region_mix = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1),
            nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 1),
        )

    def _dispatch_experts(self, flat_patches, router_out):
        """专家调度核心逻辑，与原 MoDRA.forward 中完全一致"""
        bN, C, K, _ = flat_patches.shape
        weights = router_out.weights.reshape(bN, -1)  # [bN, E]
        if self.use_sparse_weights:
            dispatch_mask = router_out.chosen.reshape(bN, -1).bool()
        else:
            dispatch_mask = torch.ones_like(weights, dtype=torch.bool)

        mixed = None
        for eid, expert in enumerate(self.experts):
            indices = torch.nonzero(dispatch_mask[:, eid], as_tuple=False).flatten()
            if indices.numel() == 0:
                continue
            selected = flat_patches.index_select(0, indices)
            expert_out = expert(selected)
            w = weights.index_select(0, indices)[:, eid].view(-1, 1, 1, 1).to(expert_out.dtype)
            if mixed is None:
                mixed = torch.zeros(flat_patches.shape, device=flat_patches.device, dtype=expert_out.dtype)
            mixed.index_add_(0, indices, expert_out * w)

        if mixed is None:
            mixed = torch.zeros_like(flat_patches)
        return mixed

    def forward(self, x, return_aux=False):
        B, C, H, W = x.shape

        # ---------- 第一级：尺度选择 ----------
        scale_logits = self.scale_router(x)                     # [B, S]
        scale_weights = torch.softmax(scale_logits, dim=-1)

        # 稀疏化（Top-1 或 Top-K）
        if self.scale_top_k is not None and self.scale_top_k < self.num_scales:
            mask = _topk_mask(scale_logits, self.scale_top_k)
            scale_weights = scale_weights * mask
            scale_weights = scale_weights / scale_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # 为了分组计算，找出每个样本的主尺度（若为软加权则全部尺度均参与）
        if self.scale_top_k == 1 and self.training:   # 训练时也按硬分组提升效率
            scale_ids = scale_weights.argmax(dim=-1)  # [B]
        else:
            # 软加权或 top_k>1 时，所有尺度均需前向传播，按权重累加
            scale_ids = None

        out = torch.zeros_like(x)
        total_aux = {"load_balance_loss": 0.0}

        if scale_ids is not None:
            # ---------- 硬分组模式：每个样本只计算一个尺度 ----------
            for s_idx in range(self.num_scales):
                mask_s = (scale_ids == s_idx)
                if mask_s.sum() == 0:
                    continue
                xs = x[mask_s]
                embed = self.region_embeds[s_idx]
                router = self.routers[s_idx]

                patches, info = embed.partition(xs)
                router_out = router.route_patches(patches, info)

                b_sub, n_regions, c_sub, kh, kw = patches.shape
                flat_patches = patches.reshape(b_sub * n_regions, c_sub, kh, kw)
                mixed = self._dispatch_experts(flat_patches, router_out)
                out_patches = mixed.view(b_sub, n_regions, c_sub, kh, kw)

                out_sub = self.project_out(embed.merge(out_patches, info))
                out_sub = out_sub + self.cross_region_mix(out_sub)
                out[mask_s] = out_sub

                # 累积专家负载均衡损失（按样本数加权）
                total_aux["load_balance_loss"] += router_out.aux["load_balance_loss"] * mask_s.float().mean()
        else:
            # ---------- 软加权模式：所有尺度均计算，最终按权重累加 ----------
            for s_idx in range(self.num_scales):
                embed = self.region_embeds[s_idx]
                router = self.routers[s_idx]

                patches, info = embed.partition(x)
                router_out = router.route_patches(patches, info)

                b, n_regions, c, kh, kw = patches.shape
                flat_patches = patches.reshape(b * n_regions, c, kh, kw)
                mixed = self._dispatch_experts(flat_patches, router_out)
                out_patches = mixed.view(b, n_regions, c, kh, kw)

                out_s = self.project_out(embed.merge(out_patches, info))
                out_s = out_s + self.cross_region_mix(out_s)

                w = scale_weights[:, s_idx].view(B, 1, 1, 1)
                out = out + out_s * w

                total_aux["load_balance_loss"] += router_out.aux["load_balance_loss"] * w.mean()

        # ---------- 尺度平衡损失（鼓励尺度多样性） ----------
        if self.training:
            # 软选择下的期望使用频率
            scale_usage = scale_weights.mean(dim=0)  # [S]
            scale_balance_loss = _cv_squared(scale_usage)
            total_aux["load_balance_loss"] += 0.1 * scale_balance_loss   # 权重可调

        if return_aux:
            return out, total_aux
        return out


# ===================== 原有 DAMoE 专家系列（保持完全不变） =====================
class IlluminationColorExpert(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        mid = max(dim // 2, 1)
        hidden = max(int(mid * ffn_expansion_factor), 16)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(mid, hidden, bias=bias),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, mid, bias=bias),
            nn.Sigmoid())
        self.light_conv = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias))
        self.proj = nn.Conv2d(mid, dim, 1, bias=bias)
        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        w = self.global_pool(x1).view(x1.shape[0], -1)
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        f_color = x1 * w
        g_light = torch.sigmoid(self.light_conv(x2))
        out = f_color * g_light
        out = self.proj(out)
        return x + self.res_scale * out


class DetailTextureExpert(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        mid = max(dim // 2, 1)
        hidden = _make_group_aligned_channels(max(mid * ffn_expansion_factor, 16), mid)
        self.smooth = nn.Sequential(
            nn.Conv2d(mid, hidden, 3, padding=1, groups=mid, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, mid, 1, bias=bias))
        self.spatial_att = nn.Sequential(
            nn.Conv2d(mid, hidden, 1, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, mid, 3, padding=1, groups=mid, bias=bias),
            nn.Sigmoid())
        self.proj = nn.Conv2d(mid, dim, 1, bias=bias)
        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        f_detail = x1 - self.smooth(x1)
        g_att = self.spatial_att(x2)
        out = f_detail * g_att
        out = self.proj(out)
        return x + self.res_scale * out


class NoiseCompressionExpert(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        mid = max(dim // 2, 1)
        hidden = max(int(mid * ffn_expansion_factor), 16)
        self.noise_est = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid, hidden, 1, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, mid, 1, bias=bias),
            nn.Sigmoid())
        self.conv_3x3 = nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias)
        self.conv_5x5 = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias),
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias))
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
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        mid = max(dim // 2, 1)
        hidden = max(int(mid * 2 * ffn_expansion_factor), 16)
        self.freq_conv = nn.Sequential(
            nn.Conv2d(mid * 2, hidden, 1, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, mid * 2, 1, bias=bias))
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias),
            nn.Sigmoid())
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
    def __init__(self, dim, ffn_expansion_factor, bias, num_experts):
        super().__init__()
        self.num_experts = num_experts
        self.dim = dim
        expert_pool = [IlluminationColorExpert, DetailTextureExpert,
                       NoiseCompressionExpert, FreqStructureExpert]
        self.experts = nn.ModuleList([
            expert_pool[i % len(expert_pool)](dim=dim, ffn_expansion_factor=ffn_expansion_factor, bias=bias)
            for i in range(num_experts)])
        hidden = max(dim // 4, 8)
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_experts))
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        std = x.std(dim=(2, 3))
        global_feat = torch.cat([avg, std], dim=1)
        logits = self.gate(global_feat)
        mix_w = torch.softmax(logits, dim=1)
        out = 0
        for i, expert in enumerate(self.experts):
            expert_out = expert(x)
            w = mix_w[:, i].view(B, 1, 1, 1)
            out = out + expert_out * w
        return self.out_proj(out)


# ===================== RestorationBlock（适配多尺度） =====================
class RestorationBlock(nn.Module):
    def __init__(self, dim, LayerNorm_type,
                 modra_num_experts=4,
                 damoe_num_experts=4,
                 ffn_expansion_factor=2.66,
                 modra_scale_configs=None,
                 modra_top_k=2,
                 noisy_gating=True,
                 bias=False):
        super().__init__()

        if modra_scale_configs is None:
            # 默认单尺度（与原 MoDRA 行为一致，退化为单尺度）
            modra_scale_configs = [{'region_size': 8, 'overlap_ratio': 0.0}]

        self.norm_modra = LayerNorm(dim, LayerNorm_type)
        self.modra = MultiScaleMoDRA(
            dim=dim,
            scale_configs=modra_scale_configs,
            num_experts=modra_num_experts,
            top_k=modra_top_k,
            noisy_gating=noisy_gating,
            use_sparse_weights=True,
            scale_top_k=1          # 硬分组，每个样本只用一个尺度
        )
        self.modra_scale = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.1)

        self.norm_damoe = LayerNorm(dim, LayerNorm_type)
        self.damoe = DAMoE(dim=dim, ffn_expansion_factor=ffn_expansion_factor,
                           bias=bias, num_experts=damoe_num_experts)
        self.damoe_scale = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.1)

    def forward(self, x, return_aux=False):
        modra_out, modra_aux = self.modra(self.norm_modra(x), return_aux=True)
        x = x + modra_out * self.modra_scale

        damoe_out = self.damoe(self.norm_damoe(x))
        x = x + damoe_out * self.damoe_scale

        if return_aux:
            return x, modra_aux["load_balance_loss"]
        return x


# ===================== 下采样 / 上采样 =====================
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
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


# ===================== 完整模型 MoDERIR（更新参数） =====================
class MoDERIR(nn.Module):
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
            modra_scale_configs=None,          # 新增：多尺度配置列表，None则使用默认单尺度
            ffn_expansion_factor=2,
            LayerNorm_type='WithBias',
            noisy_gating=True,
            bias=False,
    ):
        super().__init__()

        # 默认多尺度配置：如果未提供，则退化为单尺度（8x8），与原版一致
        if modra_scale_configs is None:
            default_scale_configs = [{'region_size': 8, 'overlap_ratio': 0.0}]
        else:
            default_scale_configs = modra_scale_configs

        # 以下原版 region_sizes 等参数仅用于向后兼容，实际不再使用
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.pad_multiple = 8

        dim1 = base_dim
        dim2 = base_dim * 2
        dim3 = base_dim * 4
        dim4 = base_dim * 8

        self.patch_embed = OverlapPatchEmbed(in_c=in_channels, embed_dim=base_dim, bias=False)

        # Encoder
        self.encoder1 = self._make_stage(dim1, encoder_blocks[0], modra_num_experts,
                                         damoe_num_experts, ffn_expansion_factor,
                                         LayerNorm_type, default_scale_configs,
                                         modra_top_k, noisy_gating, bias=True)
        self.down1_2 = Downsample(dim1)

        self.encoder2 = self._make_stage(dim2, encoder_blocks[1], modra_num_experts,
                                         damoe_num_experts, ffn_expansion_factor,
                                         LayerNorm_type, default_scale_configs,
                                         modra_top_k, noisy_gating, bias=True)
        self.down2_3 = Downsample(dim2)

        self.encoder3 = self._make_stage(dim3, encoder_blocks[2], modra_num_experts,
                                         damoe_num_experts, ffn_expansion_factor,
                                         LayerNorm_type, default_scale_configs,
                                         modra_top_k, noisy_gating, bias=True)
        self.down3_latent = Downsample(dim3)

        # Latent
        self.latent = self._make_stage(dim4, encoder_blocks[3], modra_num_experts,
                                       damoe_num_experts, ffn_expansion_factor,
                                       LayerNorm_type, default_scale_configs,
                                       modra_top_k, noisy_gating, bias=True)

        # Decoder
        self.up_latent_3 = Upsample(dim4)
        self.skip3 = nn.Conv2d(dim3 * 2, dim3, kernel_size=1)
        self.decoder3 = self._make_stage(dim3, decoder_blocks[0], modra_num_experts,
                                         damoe_num_experts, ffn_expansion_factor,
                                         LayerNorm_type, default_scale_configs,
                                         modra_top_k, noisy_gating, bias=bias)

        self.up3_2 = Upsample(dim3)
        self.skip2 = nn.Conv2d(dim2 * 2, dim2, kernel_size=1)
        self.decoder2 = self._make_stage(dim2, decoder_blocks[1], modra_num_experts,
                                         damoe_num_experts, ffn_expansion_factor,
                                         LayerNorm_type, default_scale_configs,
                                         modra_top_k, noisy_gating, bias=bias)

        self.up2_1 = Upsample(dim2)
        self.skip1 = nn.Conv2d(dim1 * 2, dim1, kernel_size=1)
        self.decoder1 = self._make_stage(dim1, decoder_blocks[2], modra_num_experts,
                                         damoe_num_experts, ffn_expansion_factor,
                                         LayerNorm_type, default_scale_configs,
                                         modra_top_k, noisy_gating, bias=bias)

        # Refinement
        self.refinement = self._make_stage(dim1, refinement_blocks, modra_num_experts,
                                           damoe_num_experts, ffn_expansion_factor,
                                           LayerNorm_type, default_scale_configs,
                                           modra_top_k, noisy_gating, bias=bias)

        self.output = nn.Conv2d(dim1, out_channels, kernel_size=3, stride=1, padding=1)

    @staticmethod
    def _make_stage(dim, depth, modra_num_experts, damoe_num_experts,
                    ffn_expansion_factor, LayerNorm_type,
                    scale_configs, modra_top_k, noisy_gating, bias):
        return nn.ModuleList([
            RestorationBlock(
                dim=dim,
                LayerNorm_type=LayerNorm_type,
                modra_num_experts=modra_num_experts,
                damoe_num_experts=damoe_num_experts,
                ffn_expansion_factor=ffn_expansion_factor,
                modra_scale_configs=scale_configs,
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

        x1 = self.patch_embed(x)

        x1 = self._forward_stage(self.encoder1, x1, records, return_aux=return_aux)
        x2 = self.down1_2(x1)
        x2 = self._forward_stage(self.encoder2, x2, records, return_aux=return_aux)
        x3 = self.down2_3(x2)
        x3 = self._forward_stage(self.encoder3, x3, records, return_aux=return_aux)

        xl = self.down3_latent(x3)
        xl = self._forward_stage(self.latent, xl, records, return_aux=return_aux)

        y3 = self.up_latent_3(xl)
        y3 = self.skip3(torch.cat([y3, x3], dim=1))
        y3 = self._forward_stage(self.decoder3, y3, records, return_aux=return_aux)

        y2 = self.up3_2(y3)
        y2 = self.skip2(torch.cat([y2, x2], dim=1))
        y2 = self._forward_stage(self.decoder2, y2, records, return_aux=return_aux)

        y1 = self.up2_1(y2)
        y1 = self.skip1(torch.cat([y1, x1], dim=1))
        y1 = self._forward_stage(self.decoder1, y1, records, return_aux=return_aux)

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


# ===================== 测试代码（展示多尺度用法） =====================
if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 定义三个候选尺度：4x4（小），8x8（中），16x16（大）
    multi_scale_cfgs = [
        {'region_size': 4,  'overlap_ratio': 0.25},   # 小尺度，带重叠，抓精细纹理
        {'region_size': 8,  'overlap_ratio': 0.0},    # 中尺度，默认均衡
        {'region_size': 16, 'overlap_ratio': 0.0}     # 大尺度，覆盖大范围退化
    ]

    model = MoDERIR(
        in_channels=3,
        out_channels=3,
        base_dim=32,
        encoder_blocks=[4, 6, 6, 8],
        decoder_blocks=[4, 4, 2],
        refinement_blocks=1,
        modra_num_experts=4,
        damoe_num_experts=4,
        modra_top_k=2,
        modra_scale_configs=multi_scale_cfgs,   # <--- 启用多尺度
        noisy_gating=True,
    ).to(device)

    x = torch.randn(2, 3, 128, 128, device=device)   # batch_size=2，可混合不同退化类型

    # 推理测试
    model.eval()
    with torch.no_grad():
        y, aux = model(x, return_aux=True)

    expected_shape = (2, 3, 128, 128)
    assert tuple(y.shape) == expected_shape, f"Output shape {tuple(y.shape)} mismatch"
    print(f"MoDERIR (Multi-Scale) sanity test on {device}")
    print(f"  Input:              {tuple(x.shape)}")
    print(f"  Output:             {tuple(y.shape)}")
    print(f"  Params:             {count_parameters(model) / 1e6:.2f} M")
    if device.type == 'cuda':
        print(f"  Infer peak memory:  {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB")

    # 训练测试
    model.train()
    torch.cuda.reset_peak_memory_stats()
    y_train, aux_train = model(x, return_aux=True)
    loss = F.l1_loss(y_train, x) + 0.1 * aux_train["modra_balance_loss"]
    loss.backward()
    print(f"  Train loss:         {loss.item():.6f}")
    print(f"  Backward:           OK")
    if device.type == 'cuda':
        print(f"  Train peak memory:  {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB")