import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.utils.checkpoint as checkpoint

# Import timm helpers with a pure-PyTorch fallback (e.g. if timm or Pillow DLL is unavailable)
try:
    from timm.layers import DropPath, to_2tuple, trunc_normal_
except Exception:
    try:
        from timm.models.layers import DropPath, to_2tuple, trunc_normal_
    except Exception:
        def to_2tuple(x):
            if isinstance(x, (tuple, list)):
                return tuple(x)
            return (x, x)

        def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
            return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)

        class DropPath(nn.Module):
            """Drop paths (Stochastic Depth) per sample."""

            def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
                super().__init__()
                self.drop_prob = drop_prob
                self.scale_by_keep = scale_by_keep

            def forward(self, x):
                if self.drop_prob == 0.0 or not self.training:
                    return x
                keep_prob = 1.0 - self.drop_prob
                shape = (x.shape[0],) + (1,) * (x.ndim - 1)
                random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
                if keep_prob > 0.0 and self.scale_by_keep:
                    random_tensor.div_(keep_prob)
                return x * random_tensor

# Optional native Microsoft Tutel MoE backend
try:
    from tutel import moe as tutel_moe
except Exception:
    tutel_moe = None

MOE_BACKEND = 'tutel' if tutel_moe is not None else 'pytorch_fallback'


def get_moe_backend() -> str:
    """Return the active MoE backend ('tutel' or 'pytorch_fallback')."""
    return MOE_BACKEND


class _FallbackCosineTopKGate(nn.Module):
    """Tutel CosineTopKGate-compatible gate for pure-PyTorch inference."""

    def __init__(self, model_dim: int, num_global_experts: int, k: int = 1,
                 capacity_factor: float = 1.25, gate_noise: float = 1.0,
                 proj_dim: int = 256, init_t: float = 0.5, fp32_gate: bool = True):
        super().__init__()
        self.top_k = min(num_global_experts, int(k))
        self.capacity_factor = float(capacity_factor)
        self.gate_noise = float(gate_noise)
        self.fp32_gate = bool(fp32_gate)

        self.temperature = nn.Parameter(torch.log(torch.full((1,), float(init_t))))
        self.cosine_projector = nn.Linear(model_dim, proj_dim)
        self.sim_matrix = nn.Parameter(torch.zeros(proj_dim, num_global_experts))
        nn.init.normal_(self.sim_matrix, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fp32_gate:
            x = x.float()
            proj_w = self.cosine_projector.weight.float()
            proj_b = self.cosine_projector.bias.float() if self.cosine_projector.bias is not None else None
            h = F.linear(x, proj_w, proj_b)
            sim = self.sim_matrix.float()
            temp = self.temperature.float()
        else:
            h = self.cosine_projector(x)
            sim = self.sim_matrix
            temp = self.temperature

        logits = torch.matmul(
            F.normalize(h, dim=1),
            F.normalize(sim, dim=0),
        )
        logit_scale = torch.clamp(temp, max=math.log(100.0)).exp()
        return logits * logit_scale


class _FallbackTopKGate(nn.Module):
    """Tutel TopKGate-compatible linear gate for pure-PyTorch inference."""

    def __init__(self, model_dim: int, num_global_experts: int, k: int = 1,
                 capacity_factor: float = 1.25, gate_noise: float = 1.0,
                 fp32_gate: bool = True):
        super().__init__()
        self.top_k = min(num_global_experts, int(k))
        self.capacity_factor = float(capacity_factor)
        self.gate_noise = float(gate_noise)
        self.fp32_gate = bool(fp32_gate)
        self.wg = nn.Linear(model_dim, num_global_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fp32_gate:
            return F.linear(x.float(), self.wg.weight.float())
        return self.wg(x)


class _FallbackFusedExperts(nn.Module):
    """Tutel FusedExpertsNetwork-compatible parameter layout."""

    def __init__(self, num_local_experts: int, model_dim: int,
                 hidden_size_per_expert: int, activation_fn=None):
        super().__init__()
        self.num_local_experts = num_local_experts
        self.model_dim = model_dim
        self.hidden_size_per_expert = hidden_size_per_expert
        self.activation_fn = activation_fn

        self.batched_fc1_w = nn.Parameter(
            torch.empty(num_local_experts, hidden_size_per_expert, model_dim)
        )
        self.batched_fc2_w = nn.Parameter(
            torch.empty(num_local_experts, hidden_size_per_expert, model_dim)
        )
        self.batched_fc1_bias = nn.Parameter(
            torch.zeros(num_local_experts, hidden_size_per_expert)
        )
        self.batched_fc2_bias = nn.Parameter(
            torch.zeros(num_local_experts, model_dim)
        )

    def forward_expert(self, expert_idx: int, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.batched_fc1_w[expert_idx], self.batched_fc1_bias[expert_idx])
        if self.activation_fn is not None:
            h = self.activation_fn(h)
        else:
            h = F.gelu(h)
        out = torch.matmul(h, self.batched_fc2_w[expert_idx]) + self.batched_fc2_bias[expert_idx]
        return out


class _FallbackMoELayer(nn.Module):
    """
    Pure-PyTorch Tutel-compatible MoE layer used when `tutel` is not installed.

    Preserves the exact state_dict parameter/buffer layout produced by Tutel:
      - _num_global_experts
      - experts.{batched_fc1_w, batched_fc2_w, batched_fc1_bias, batched_fc2_bias}
      - gates.0.{temperature, sim_matrix, cosine_projector.weight, cosine_projector.bias}
    """

    def __init__(self, gate_type: dict, model_dim: int, experts: dict,
                 batch_prioritized_routing: bool = True,
                 normalize_gate: bool = True,
                 is_gshard_loss: bool = True):
        super().__init__()
        num_experts = int(experts['count_per_node'])
        hidden_size = int(experts['hidden_size_per_expert'])
        activation_fn = experts.get('activation_fn', F.gelu)

        self.model_dim = model_dim
        self.num_local_experts = num_experts
        self.batch_prioritized_routing = bool(batch_prioritized_routing)
        self.normalize_gate = bool(normalize_gate)
        self.is_gshard_loss = bool(is_gshard_loss)
        self.capacity_factor = float(gate_type.get('capacity_factor', 1.25))
        self.top_k = min(num_experts, int(gate_type.get('k', 1)))
        self.l_aux = None

        self.register_buffer(
            '_num_global_experts',
            torch.tensor(num_experts, dtype=torch.int64),
        )

        self.experts = _FallbackFusedExperts(
            num_local_experts=num_experts,
            model_dim=model_dim,
            hidden_size_per_expert=hidden_size,
            activation_fn=activation_fn,
        )

        if gate_type.get('type') == 'cosine_top':
            gate = _FallbackCosineTopKGate(
                model_dim=model_dim,
                num_global_experts=num_experts,
                k=self.top_k,
                capacity_factor=self.capacity_factor,
                gate_noise=gate_type.get('gate_noise', 1.0),
                proj_dim=gate_type.get('proj_dim', 256),
                init_t=gate_type.get('init_t', 0.5),
                fp32_gate=gate_type.get('fp32_gate', True),
            )
        else:
            gate = _FallbackTopKGate(
                model_dim=model_dim,
                num_global_experts=num_experts,
                k=self.top_k,
                capacity_factor=self.capacity_factor,
                gate_noise=gate_type.get('gate_noise', 1.0),
                fp32_gate=gate_type.get('fp32_gate', True),
            )
        self.gates = nn.ModuleList([gate])

    def _compute_capacity(self, num_tokens: int, num_experts: int) -> int:
        if self.capacity_factor <= 0:
            return num_tokens
        return max(1, int(math.ceil(num_tokens * self.top_k * self.capacity_factor / num_experts)))

    def _compute_aux_loss(self, scores: torch.Tensor, top1_indices: torch.Tensor,
                          num_experts: int) -> torch.Tensor:
        me = scores.mean(dim=0)
        mask1 = F.one_hot(top1_indices, num_classes=num_experts).float()
        ce = mask1.mean(dim=0)
        if self.is_gshard_loss:
            return torch.mean(me * ce) * (num_experts * num_experts)
        return torch.mean(me * ce) * num_experts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        num_tokens, dim = x.shape
        num_experts = int(self._num_global_experts.item())
        input_dtype = x.dtype

        gate = self.gates[0]
        logits = gate(x)  # (S, E), fp32 when fp32_gate=True
        scores = F.softmax(logits.float(), dim=-1)

        if self.top_k == 1:
            top1_indices = torch.argmax(scores, dim=-1)
            top1_scores = scores.gather(1, top1_indices.unsqueeze(1)).squeeze(1)
            topk_indices = top1_indices.unsqueeze(1)
            # Tutel retains the top-1 softmax probability directly (normalize_gate applies to top_k > 1).
            topk_gates = top1_scores.unsqueeze(1)
        else:
            topk_scores, topk_indices = torch.topk(scores, k=self.top_k, dim=-1)
            top1_indices = topk_indices[:, 0]
            if self.normalize_gate:
                denom = torch.clamp(topk_scores.sum(dim=-1, keepdim=True), min=torch.finfo(topk_scores.dtype).eps)
                topk_gates = topk_scores / denom
            else:
                topk_gates = topk_scores

        self.l_aux = self._compute_aux_loss(scores, top1_indices, num_experts)

        capacity = self._compute_capacity(num_tokens, num_experts)
        out = torch.zeros(num_tokens, dim, device=x.device, dtype=input_dtype)

        # Match Tutel batch-prioritized routing (BPR) capacity enforcement
        for k_idx in range(self.top_k):
            exp_ids = topk_indices[:, k_idx]
            gate_vals = topk_gates[:, k_idx]
            if self.batch_prioritized_routing:
                importance = scores.gather(1, exp_ids.unsqueeze(1)).squeeze(1)
            else:
                importance = None

            for e in range(num_experts):
                token_idx = torch.nonzero(exp_ids == e, as_tuple=False).squeeze(1)
                if token_idx.numel() == 0:
                    continue
                if token_idx.numel() > capacity:
                    if importance is not None:
                        order = torch.argsort(importance[token_idx], descending=True, stable=True)
                        token_idx = token_idx[order[:capacity]]
                    else:
                        token_idx = token_idx[:capacity]

                x_e = x.index_select(0, token_idx)
                y_e = self.experts.forward_expert(e, x_e).to(dtype=input_dtype)
                g_e = gate_vals.index_select(0, token_idx).to(dtype=input_dtype).unsqueeze(1)
                out.index_add_(0, token_idx, y_e * g_e)

        return out


class MoeRouterStats:
    """MoE路由统计类 - 使用forward hook零侵入地获取路由信息"""

    def __init__(self, moe_layer, num_experts, k, interval=100):
        self.moe_layer = moe_layer
        self.k = k
        self.num_experts = num_experts
        self.interval = max(1, int(interval))
        self.step = 0
        self.last_logits = None
        self.hook = None

        self._register_hook()

    def _register_hook(self):
        """注册forward hook到gate模块"""
        try:
            gate_module = None
            if hasattr(self.moe_layer, 'gates') and len(self.moe_layer.gates) > 0:
                gate_module = self.moe_layer.gates[0]
            elif hasattr(self.moe_layer, 'gate'):
                gate_module = self.moe_layer.gate

            if gate_module is not None:
                self.hook = gate_module.register_forward_hook(self._gate_hook)
        except Exception:
            pass

    @torch.no_grad()
    def _gate_hook(self, module, inputs, output):
        """Gate模块的forward hook - 捕获router logits"""
        self.last_logits = output.detach() if torch.is_tensor(output) else output

    @torch.no_grad()
    def maybe_report(self, tokens_per_rank, capacity_factor=None, world_size=None):
        """可能报告统计信息（每interval步）"""
        self.step += 1
        if self.step % self.interval != 0 or self.last_logits is None:
            return None

        try:
            topk_idx = torch.topk(self.last_logits, k=self.k, dim=-1).indices
            hist_local = torch.bincount(
                topk_idx.reshape(-1),
                minlength=self.num_experts
            ).float().to(self.last_logits.device)

            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(hist_local, op=dist.ReduceOp.SUM)
                if world_size is None:
                    world_size = dist.get_world_size()

            dropped = None
            cap_per_expert = None
            if capacity_factor is not None:
                cap_per_expert = int(capacity_factor * tokens_per_rank * self.k / self.num_experts)
                cap = torch.full_like(hist_local, fill_value=cap_per_expert)
                overflow = torch.clamp(hist_local - cap, min=0)
                dropped = overflow.sum().item()

            stats = {
                "step": self.step,
                "topk": self.k,
                "tokens_per_expert": hist_local.cpu().tolist(),
                "tokens_total": float(hist_local.sum().item()),
            }

            if dropped is not None:
                stats.update({
                    "capacity_per_expert_est": int(cap_per_expert),
                    "dropped_tokens_est": float(dropped),
                    "drop_rate_est_%": float(dropped / max(1.0, hist_local.sum().item()) * 100.0),
                })

            return stats

        except Exception:
            return None

    def close(self):
        """清理hook"""
        if self.hook is not None:
            self.hook.remove()
            self.hook = None


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.,
                 mlp_fc2_bias=True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=mlp_fc2_bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class MoEMlp(nn.Module):
    def __init__(self, in_features, hidden_features, num_local_experts=1, top_value=1, capacity_factor=1.25,
                 cosine_router=False, normalize_gate=False, use_bpr=True, is_gshard_loss=True,
                 gate_noise=1.0, cosine_router_dim=256, cosine_router_init_t=0.5, moe_drop=0.0, init_std=0.02,
                 mlp_fc2_bias=True):
        super().__init__()

        self.in_features = in_features
        self.hidden_features = hidden_features
        self.num_local_experts = num_local_experts
        self.top_value = top_value
        self.capacity_factor = capacity_factor
        self.cosine_router = cosine_router
        self.normalize_gate = normalize_gate
        self.use_bpr = use_bpr
        self.init_std = init_std
        self.mlp_fc2_bias = mlp_fc2_bias
        self.use_moe = True
        self.backend = MOE_BACKEND

        self._dropout = nn.Dropout(p=moe_drop)

        try:
            self.dist_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        except Exception:
            self.dist_rank = 0

        _gate_type = {
            'type': 'cosine_top' if cosine_router else 'top',
            'k': top_value,
            'capacity_factor': capacity_factor,
            'gate_noise': gate_noise,
            'fp32_gate': True,
        }
        if cosine_router:
            _gate_type['proj_dim'] = cosine_router_dim
            _gate_type['init_t'] = cosine_router_init_t

        _experts_cfg = {
            'type': 'ffn',
            'count_per_node': num_local_experts,
            'hidden_size_per_expert': hidden_features,
            'activation_fn': lambda x: self._dropout(F.gelu(x)),
        }

        if tutel_moe is not None:
            self._moe_layer = tutel_moe.moe_layer(
                gate_type=_gate_type,
                model_dim=in_features,
                experts=_experts_cfg,
                scan_expert_func=lambda name, param: setattr(param, 'skip_allreduce', True),
                seeds=(1, self.dist_rank + 1, self.dist_rank + 1),
                batch_prioritized_routing=use_bpr,
                normalize_gate=normalize_gate,
                is_gshard_loss=is_gshard_loss,
            )
        else:
            self._moe_layer = _FallbackMoELayer(
                gate_type=_gate_type,
                model_dim=in_features,
                experts=_experts_cfg,
                batch_prioritized_routing=use_bpr,
                normalize_gate=normalize_gate,
                is_gshard_loss=is_gshard_loss,
            )

        if not self.mlp_fc2_bias:
            self._moe_layer.experts.batched_fc2_bias.requires_grad = False

    def forward(self, x):
        original_shape = x.shape
        x = x.view(-1, x.size(-1))  # flatten to [num_tokens, model_dim]

        result = self._moe_layer(x)

        if isinstance(result, tuple):
            x, l_aux = result
        else:
            x = result
            if hasattr(self._moe_layer, 'l_aux') and self._moe_layer.l_aux is not None:
                l_aux = self._moe_layer.l_aux
            else:
                l_aux = torch.tensor(0.0, device=x.device)

        x = x.view(*original_shape)
        return x, l_aux

    def create_router_stats(self, interval=100):
        """创建MoE路由统计对象"""
        if not self.use_moe or not hasattr(self, '_moe_layer'):
            return None
        return MoeRouterStats(
            moe_layer=self._moe_layer,
            num_experts=self.num_local_experts,
            k=self.top_value,
            interval=interval
        )

    def _init_weights(self):
        if self.use_moe and hasattr(self._moe_layer, "experts"):
            trunc_normal_(self._moe_layer.experts.batched_fc1_w, std=self.init_std)
            trunc_normal_(self._moe_layer.experts.batched_fc2_w, std=self.init_std)
            nn.init.constant_(self._moe_layer.experts.batched_fc1_bias, 0)
            nn.init.constant_(self._moe_layer.experts.batched_fc2_bias, 0)


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size
    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image
    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.,
                 pretrained_window_size=[0, 0]):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.pretrained_window_size = pretrained_window_size
        self.num_heads = num_heads

        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # mlp to generate continuous relative position bias
        self.cpb_mlp = nn.Sequential(nn.Linear(2, 512, bias=True),
                                     nn.ReLU(inplace=True),
                                     nn.Linear(512, num_heads, bias=False))

        # get relative_coords_table
        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(
            torch.meshgrid([relative_coords_h,
                            relative_coords_w])).permute(1, 2, 0).contiguous().unsqueeze(0)  # 1, 2*Wh-1, 2*Ww-1, 2
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)
        relative_coords_table *= 8  # normalize to -8, 8
        relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
            torch.abs(relative_coords_table) + 1.0) / np.log2(8)

        self.register_buffer("relative_coords_table", relative_coords_table)

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
        relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    r""" Swin Transformer Block.
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, mlp_fc2_bias=True, init_std=0.02, pretrained_window_size=0,
                 is_moe=False, num_local_experts=1, top_value=1, capacity_factor=1.25, cosine_router=False,
                 normalize_gate=False, use_bpr=True, is_gshard_loss=True, gate_noise=1.0,
                 cosine_router_dim=256, cosine_router_init_t=0.5, moe_drop=0.0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.is_moe = is_moe
        self.capacity_factor = capacity_factor
        self.top_value = top_value

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        # Ensure window size divides input resolution
        H, W = self.input_resolution
        while H % self.window_size != 0 or W % self.window_size != 0:
            self.window_size -= 1
            if self.window_size < 1:
                self.window_size = 1
                break

        if self.shift_size >= self.window_size:
            self.shift_size = self.window_size // 2

        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size))

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        if self.is_moe:
            self.mlp = MoEMlp(in_features=dim,
                              hidden_features=mlp_hidden_dim,
                              num_local_experts=num_local_experts,
                              top_value=top_value,
                              capacity_factor=capacity_factor,
                              cosine_router=cosine_router,
                              normalize_gate=normalize_gate,
                              use_bpr=use_bpr,
                              is_gshard_loss=is_gshard_loss,
                              gate_noise=gate_noise,
                              cosine_router_dim=cosine_router_dim,
                              cosine_router_init_t=cosine_router_init_t,
                              moe_drop=moe_drop,
                              mlp_fc2_bias=mlp_fc2_bias,
                              init_std=init_std)
        else:
            self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop,
                           mlp_fc2_bias=mlp_fc2_bias)

        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)

        shortcut = x
        x = self.norm2(x)
        if self.is_moe:
            x, l_aux = self.mlp(x)
            x = shortcut + self.drop_path(x)
            return x, l_aux
        else:
            x = shortcut + self.drop_path(self.mlp(x))
            return x


class SwinMoECore(nn.Module):
    """
    Core Swin Transformer MoE module for processing fused features.
    """

    def __init__(self,
                 input_resolution=(180, 360),
                 embed_dim=560,
                 num_blocks=48,
                 num_heads=20,
                 window_size=9,
                 mlp_ratio=4.0,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.0,
                 attn_drop_rate=0.0,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 moe_blocks=None,
                 num_local_experts=4,
                 top_value=2,
                 capacity_factor=1.25,
                 cosine_router=False,
                 normalize_gate=False,
                 use_bpr=True,
                 is_gshard_loss=True,
                 gate_noise=1.0,
                 cosine_router_dim=256,
                 cosine_router_init_t=0.5,
                 moe_drop=0.0,
                 aux_loss_weight=0.01):
        super().__init__()

        self.input_resolution = input_resolution
        self.embed_dim = embed_dim
        self.num_blocks = num_blocks
        self.aux_loss_weight = aux_loss_weight

        if moe_blocks is None:
            moe_blocks = list(range(num_blocks))
        self.moe_blocks = moe_blocks

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_blocks)]

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=embed_dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                is_moe=i in moe_blocks,
                num_local_experts=num_local_experts,
                top_value=top_value,
                capacity_factor=capacity_factor,
                cosine_router=cosine_router,
                normalize_gate=normalize_gate,
                use_bpr=use_bpr,
                is_gshard_loss=is_gshard_loss,
                gate_noise=gate_noise,
                cosine_router_dim=cosine_router_dim,
                cosine_router_init_t=cosine_router_init_t,
                moe_drop=moe_drop
            )
            for i in range(num_blocks)
        ])

        self.norm = norm_layer(embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, MoEMlp):
            m._init_weights()

    def forward(self, x):
        B, C, H, W = x.shape
        assert (H, W) == self.input_resolution, f"Input resolution {(H, W)} doesn't match expected {self.input_resolution}"
        assert C == self.embed_dim, f"Input channels {C} doesn't match expected {self.embed_dim}"

        x = x.flatten(2).transpose(1, 2)

        total_aux_loss = 0.0
        for block in self.blocks:
            out = block(x)
            if isinstance(out, tuple):
                x, aux_loss = out
                total_aux_loss += aux_loss
            else:
                x = out

        x = self.norm(x)
        x = x.transpose(1, 2).view(B, C, H, W)

        return x, total_aux_loss * self.aux_loss_weight

    def create_all_router_stats(self, interval=100):
        """为所有MoE层创建路由统计对象"""
        router_stats = {}

        for block_idx, block in enumerate(self.blocks):
            if hasattr(block, 'is_moe') and block.is_moe and hasattr(block, 'mlp'):
                stats_obj = block.mlp.create_router_stats(interval=interval)
                if stats_obj is not None:
                    router_stats[f'block_{block_idx}'] = stats_obj

        return router_stats if router_stats else None

    def collect_router_stats(self, router_stats_dict, tokens_per_rank, capacity_factor=None):
        """从所有MoE层收集路由统计信息"""
        if not router_stats_dict:
            return {}

        all_stats = {}
        for layer_name, stats_obj in router_stats_dict.items():
            stats = stats_obj.maybe_report(
                tokens_per_rank=tokens_per_rank,
                capacity_factor=capacity_factor
            )
            if stats is not None:
                all_stats[layer_name] = stats

        return all_stats if all_stats else None
