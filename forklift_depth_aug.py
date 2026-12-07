"""Active AGN augmentation operators from revision 5c446ef."""
import math

import numpy as np
import torch

def invalidate_out_of_range_depth(x, min_depth: float = 0.0, max_depth: float = 4.5):
    """把量程外的深度置 0（无效），**不 clamp 到边界**。

    这是训练 / 评估两侧统一的量程处理语义：
      - ``x < min_depth`` 或 ``x > max_depth`` → **0**（表示「看不清 / 无效」）
      - 量程内保持原值

    与 ``clamp(min, max)`` 的区别（这是关键）：clamp 会把远景压成 ``max_depth``，
    凭空造出一个「贴顶的有效平面」；而 ToF 实际超出量程时是测不到的，应记为无效。
    原先数据加载用 clamp、训练增强 ``RandomDepthRangeClipAug`` 又随机置 0，
    导致训练见到的远景一半是 0、一半是 4.5，而推理时永远是 4.5 —— 分布不一致。
    这里统一成「一律置 0」。

    支持 torch.Tensor（任意形状）与 numpy.ndarray，返回同类型、同 shape、同精度。
    """
    t = torch.as_tensor(x)
    invalid = (t < float(min_depth)) | (t > float(max_depth))
    out = torch.where(invalid, torch.zeros_like(t), t)
    if isinstance(x, np.ndarray):
        return out.cpu().numpy() if out.is_cuda else out.numpy()
    return out


class RandomDepthRangeClipAug:
    """把深度裁剪到随机 [near, far]，范围外置 0（无效）。

    模拟 ToF 相机的有效量程（NYX650 ≈ 0.3–4.5m）：近处(<near)与远处(>far)都返回无效，
    配合同步的 pallet_mask 教网络「0 深度 + 背景/未知 mask = 这里看不清」。
    输入深度为米制 float [B,1,H,W]（或 [...,1,H,W]），输出 shape 不变。
    """

    def __init__(
        self,
        near_min=0.25,
        near_max=0.4,
        far_min=4.2,
        far_max=4.8,
        prob=1.0,
    ):
        self.near_min = float(near_min)
        self.near_max = float(near_max)
        self.far_min = float(far_min)
        self.far_max = float(far_max)
        self.prob = float(prob)

    def __call__(self, x):
        if self.prob <= 0.0:
            return x
        if torch.rand((), device=x.device).item() > self.prob:
            return x
        near = _uniform(self.near_min, self.near_max, x.device, x.dtype)
        far = _uniform(self.far_min, self.far_max, x.device, x.dtype)
        invalid = (x < near) | (x > far)
        return torch.where(invalid, torch.zeros_like(x), x)


class RandomDepthHoleAug:
    """在深度图随机撒无效空洞（置 0），模拟金属/镜面低反射导致的缺失区。

    随机空腔 + 离散散点缺失（盐噪）。只把现有有效像素清零，不动已无效(0)处。
    `hole_shape` 决定空腔形状："rect"（轴对齐方块，旧行为）或 "blob"（随机椭圆 + 高斯
    抖动的不规则团块，更接近真实传感器的缺失区）。

    实现按**整批并行**：先一次采样出每个样本的空洞数，再按「第 j 个空洞」批量生成
    [B, H, W] 掩码。旧实现逐样本循环且每洞多次 ``.item()``，在 B=1024 时每 batch
    约 2~4 万次 CUDA 同步，会把整个 step 拖慢数倍（GPU 空转）。
    """

    def __init__(
        self,
        prob=0.5,
        holes_per_image=(2, 8),
        hole_area_frac=(0.001, 0.02),
        speckle_prob=0.005,
        hole_shape="blob",
        aspect_ratio=(0.5, 2.0),
        irregularity=0.25,
    ):
        self.prob = float(prob)
        self.holes_per_image = tuple(int(v) for v in holes_per_image)
        self.hole_area_frac = tuple(float(v) for v in hole_area_frac)
        self.speckle_prob = float(speckle_prob)
        self.hole_shape = hole_shape
        self.aspect_ratio = tuple(float(v) for v in aspect_ratio)
        self.irregularity = float(irregularity)

    def __call__(self, x):
        if self.prob <= 0.0:
            return x
        if torch.rand((), device=x.device).item() > self.prob:
            return x
        B, C, H, W = x.shape
        device, dtype = x.device, x.dtype
        lo, hi = self.holes_per_image
        holes_per_sample = torch.randint(lo, hi + 1, (B,), device=device)
        yy = torch.arange(H, device=device, dtype=dtype).view(1, H, 1)
        xx = torch.arange(W, device=device, dtype=dtype).view(1, 1, W)
        hit_mask = None
        for j in range(hi):
            active = holes_per_sample > j
            if not active.any().item():
                break
            area = (
                self.hole_area_frac[0]
                + (self.hole_area_frac[1] - self.hole_area_frac[0])
                * torch.rand(B, device=device, dtype=dtype)
            ) * (H * W)
            if self.hole_shape == "blob":
                hit = self._blob_hit(area, H, W, device, dtype, yy, xx)
            else:
                hit = self._rect_hit(area, H, W, device, dtype, yy, xx)
            hit = hit & active.view(B, 1, 1)
            hit_mask = hit if hit_mask is None else (hit_mask | hit)
        out = x.clone()
        if hit_mask is not None:
            out = out.masked_fill(hit_mask.unsqueeze(1), 0)
        if self.speckle_prob > 0:
            speck = torch.rand(B, C, H, W, device=device, dtype=dtype) < self.speckle_prob
            out = out.masked_fill(speck, 0)
        return out

    def _rect_hit(self, area, H, W, device, dtype, yy, xx):
        """[B] 面积 → [B, H, W] 轴对齐方块命中掩码（替代旧的逐样本 _zero_rect）。"""
        side = area.sqrt().round().clamp_min(1.0)
        max_y0 = (H - side + 1).clamp_min(1.0)
        max_x0 = (W - side + 1).clamp_min(1.0)
        y0 = torch.rand(area.shape, device=device, dtype=dtype) * max_y0
        x0 = torch.rand(area.shape, device=device, dtype=dtype) * max_x0
        y0 = y0.floor().view(-1, 1, 1)
        x0 = x0.floor().view(-1, 1, 1)
        side = side.view(-1, 1, 1)
        return (
            (yy >= y0) & (yy < y0 + side) & (xx >= x0) & (xx < x0 + side)
        )

    def _blob_hit(self, area, H, W, device, dtype, yy, xx):
        """[B] 面积 → [B, H, W] 椭圆（+高斯抖动）命中掩码（替代旧的逐样本 _zero_blob）。"""
        # 椭圆面积 = pi * ry * rx；由 target 面积反推 ry，rx = ry * aspect
        aspect = self.aspect_ratio[0] + (
            self.aspect_ratio[1] - self.aspect_ratio[0]
        ) * torch.rand(area.shape, device=device, dtype=dtype)
        ry = torch.sqrt(area.clamp_min(1e-3) / (math.pi * aspect.clamp_min(1e-3)))
        rx = ry * aspect
        ry = ry.clamp(0.5, float(H))
        rx = rx.clamp(0.5, float(W))
        cy = (torch.rand(area.shape, device=device, dtype=dtype) * (H - 1)).view(-1, 1, 1)
        cx = (torch.rand(area.shape, device=device, dtype=dtype) * (W - 1)).view(-1, 1, 1)
        g = ((yy - cy) / ry.view(-1, 1, 1)) ** 2 + ((xx - cx) / rx.view(-1, 1, 1)) ** 2
        if self.irregularity > 0:
            g = g + self.irregularity * torch.randn(
                area.shape[0], H, W, device=device, dtype=dtype
            )
        return g <= 1.0


class RandomDepthNoiseAug:
    """距离相关加性高斯噪声 + 少量跳变离群点，模拟 ToF 传感器的颗粒误差。

    σ = relative_sigma·z + bias_sigma（随深度增长），叠加 sparse spike_multipath 跳变。
    只在有效(depth>0)像素上施加，保留无效空洞为 0；结果 clamp ≥ 0。
    """

    def __init__(
        self,
        prob=0.5,
        relative_sigma=0.015,
        bias_sigma=0.01,
        spike_prob=0.001,
        spike_sigma=0.3,
    ):
        self.prob = float(prob)
        self.relative_sigma = float(relative_sigma)
        self.bias_sigma = float(bias_sigma)
        self.spike_prob = float(spike_prob)
        self.spike_sigma = float(spike_sigma)

    def __call__(self, x):
        if self.prob <= 0.0:
            return x
        if torch.rand((), device=x.device).item() > self.prob:
            return x
        valid = (x > 0).to(dtype=x.dtype)
        noise = torch.randn_like(x) * (self.relative_sigma * x + self.bias_sigma)
        spikes = torch.randn_like(x) * self.spike_sigma
        spike_mask = (torch.rand_like(x) < self.spike_prob) & (x > 0)
        out = x + noise * valid + spikes * spike_mask.to(dtype=x.dtype)
        return out.clamp(min=0.0)


class MaskMorphOp:
    """单一种类的形态学增强器：按 kernel 对 mask 重复应用一次操作。

    与 MaskAug（每次随机挑一种 op）不同，每个 op 独立存在、自带参数，
    可被 build_mask_augmentations 按顺序组合成 pipeline（镜像深度增强语义）。
    作用于 [N,C,H,W] 的 0/1 mask，返回 shape 不变。
    """

    def __init__(self, kernel=3, iterations=1):
        self.kernel = int(kernel)
        self.iterations = max(1, int(iterations))
        self.pad = self.kernel // 2

    def _apply(self, x):
        raise NotImplementedError

    def __call__(self, x):
        for _ in range(self.iterations):
            x = self._apply(x)
        return x


class MaskDilateOp(MaskMorphOp):
    """膨胀：扩展前景区域。"""

    def _apply(self, x):
        return torch.nn.functional.max_pool2d(x, self.kernel, 1, self.pad)


class MaskErodeOp(MaskMorphOp):
    """腐蚀：收缩前景区域。"""

    def _apply(self, x):
        return -torch.nn.functional.max_pool2d(-x, self.kernel, 1, self.pad)


class MaskOpeningOp(MaskMorphOp):
    """开运算（先腐蚀后膨胀）：平滑边界、去除小杂点。"""

    def _apply(self, x):
        return self._dilate(self._erode(x))

    def _erode(self, x):
        return -torch.nn.functional.max_pool2d(-x, self.kernel, 1, self.pad)

    def _dilate(self, x):
        return torch.nn.functional.max_pool2d(x, self.kernel, 1, self.pad)


class MaskClosingOp(MaskMorphOp):
    """闭运算（先膨胀后腐蚀）：填充小孔洞。"""

    def _apply(self, x):
        return self._erode(self._dilate(x))

    def _erode(self, x):
        return -torch.nn.functional.max_pool2d(-x, self.kernel, 1, self.pad)

    def _dilate(self, x):
        return torch.nn.functional.max_pool2d(x, self.kernel, 1, self.pad)


class MaskFrameDropOp:
    """随机整帧置 0（mask 丢失/曝光失败）：按 batch 内每帧独立决定是否丢弃。

    镜像 depth 的 RandomDepthFrameDropAug——mask 帧被丢弃时置全 0（该帧无前景），
    让模型学到「mask 缺失时仍要输出合理动作」。作用于 [N,C,H,W] 0/1 mask。
    """

    def __init__(self, prob=0.02):
        self.prob = float(prob)

    def __call__(self, x):
        if self.prob <= 0:
            return x
        B = x.shape[0]
        drop = (torch.rand(B, 1, 1, 1, device=x.device, dtype=x.dtype) < self.prob).to(dtype=x.dtype)
        return x * (1.0 - drop)


class MaskAugPickOne:
    """每样本随机选一种 enabled op（不再是顺序组合）。

    morph op（无 prob 属性）共享剩余概率；带 prob 的 op（noise/frame_drop）以其 prob
    作为选中权重。这样配置里的 frame_drop prob=0.02 仍是「2% 样本丢帧」，而不会在候选
    op 里被均等选中。作用于 [N,C,H,W] 0/1 mask，返回 shape 不变。
    """

    def __init__(self, ops):
        self.ops = list(ops)
        self.weights = self._weights()

    def _weights(self):
        if not self.ops:
            return []
        det = [i for i, o in enumerate(self.ops) if not hasattr(o, "prob")]
        prob_ops = [(i, float(o.prob)) for i, o in enumerate(self.ops) if hasattr(o, "prob")]
        reserve = min(1.0, sum(p for _, p in prob_ops))
        w = [0.0] * len(self.ops)
        if det:
            share = max(0.0, 1.0 - reserve) / len(det)
            for i in det:
                w[i] = share
        for i, p in prob_ops:
            w[i] = p
        s = sum(w)
        if s <= 0:
            return [1.0 / len(self.ops)] * len(self.ops)
        return [x / s for x in w]

    def __call__(self, x):
        if not self.ops:
            return x
        pick = torch.multinomial(torch.tensor(self.weights), 1).item()
        return self.ops[pick](x)

    def __len__(self):
        return len(self.ops)


_MASK_AUG_ORDER = ("dilate", "erode", "opening", "closing", "edge_erode", "noise", "frame_drop")



def _uniform(low, high, device=None, dtype=torch.float32):
    """Sample a float uniformly in [low, high]. Scalars or length-2 tuples supported."""
    if isinstance(low, (tuple, list)):
        low = float(low[0])
    if isinstance(high, (tuple, list)):
        high = float(high[1])
    if low == high:
        return float(low)
    return float(low + (high - low) * torch.rand((), device=device, dtype=dtype).item())
