"""MiVOLO v2 (Kuprashevich, Tolstykh, 2023–2024): возраст и пол по лицу (и фигуре), вход 384×384.

Сеть — VOLO-D1 из timm со своим входом на два снимка (лицо и фигура) и перекрёстным вниманием
между ними. Код модели переписан по исходникам авторов (github.com/WildChlamydia/MiVOLO,
коммит 37475e3, Apache-2.0: ``mivolo/model/mivolo_model.py``, ``cross_bottleneck_attn.py``,
``data/misc.py``) под timm 1.x: пакет авторов требует timm 0.8 и torch 2.5 и сломал бы остальные
модели. Изменено только то, чего требует новая timm: аргументы VOLO — по именам (в timm 1.x
добавился ``pos_drop_rate``, позиционная передача сдвигала бы параметры), голова — без
``_fds_forward`` (он только для обучения). Веса — ``model.safetensors`` с Hugging Face
(iitolstykh/mivolo_v2), без исполнения кода.

Выход сети — 3 числа: первые два — пол (male, female; softmax), третье — возраст в нормированной
шкале: ``возраст = x × (122 − 0) + 61``. Нет фигуры — её вход нулевой (как у авторов: так
сеть обучалась на лицах без найденного тела).
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from .base import FaceContext, Prediction

MIN_AGE, MAX_AGE, AVG_AGE = 0.0, 122.0, 61.0
INPUT = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _build(torch: Any) -> Any:
    """VOLO-D1 384 с двумя входами — как ``mivolo_d1_384`` авторов (6 каналов: лицо и фигура)."""
    from timm.layers import Mlp, trunc_normal_
    from timm.layers.bottleneck_attn import PosEmbedRel
    from timm.layers.helpers import make_divisible
    from timm.models.volo import VOLO

    nn = torch.nn

    class CrossBottleneckAttn(nn.Module):
        """Взаимное внимание «лицо ↔ фигура» (cross_bottleneck_attn.py авторов)."""

        def __init__(self, dim: int, dim_out: int, feat_size: tuple[int, int], num_heads: int = 1) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.dim_head_qk = make_divisible(dim_out, divisor=8) // num_heads
            self.dim_head_v = dim_out // num_heads
            self.dim_out_qk = num_heads * self.dim_head_qk
            self.dim_out_v = num_heads * self.dim_head_v
            self.scale = self.dim_head_qk ** -0.5
            self.qkv_f = nn.Conv2d(dim, self.dim_out_qk * 2 + self.dim_out_v, 1, bias=False)
            self.qkv_p = nn.Conv2d(dim, self.dim_out_qk * 2 + self.dim_out_v, 1, bias=False)
            self.pos_embed = PosEmbedRel(feat_size, dim_head=self.dim_head_qk, scale=self.scale)
            self.norm = nn.LayerNorm([self.dim_out_v * 2, *feat_size])
            self.mlp = Mlp(in_features=self.dim_out_v * 2, hidden_features=int(dim * 4), act_layer=nn.GELU,
                           out_features=dim_out, drop=0, use_conv=True)
            self.pool = nn.Identity()

        def _qkv(self, x: Any, conv: Any) -> tuple[Any, Any, Any]:
            b = x.shape[0]
            q, k, v = torch.split(conv(x), [self.dim_out_qk, self.dim_out_qk, self.dim_out_v], dim=1)
            return (q.reshape(b * self.num_heads, self.dim_head_qk, -1).transpose(-1, -2),
                    k.reshape(b * self.num_heads, self.dim_head_qk, -1),
                    v.reshape(b * self.num_heads, self.dim_head_v, -1).transpose(-1, -2))

        def _attn(self, q: Any, k: Any, v: Any, b: int, h: int, w: int) -> Any:
            attn = ((q @ k) * self.scale + self.pos_embed(q)).softmax(dim=-1)
            return (attn @ v).transpose(-1, -2).reshape(b, self.dim_out_v, h, w)

        def forward(self, x: Any) -> Any:
            b, c, h, w = x.shape
            q_f, k_f, v_f = self._qkv(x[:, :c // 2], self.qkv_f)
            q_p, k_p, v_p = self._qkv(x[:, c // 2:], self.qkv_p)
            out = torch.cat((self._attn(q_f, k_p, v_p, b, h, w), self._attn(q_p, k_f, v_f, b, h, w)), dim=1)
            return self.pool(self.mlp(self.norm(out)))

    def stem(hidden: int) -> Any:
        return nn.Sequential(
            nn.Conv2d(3, hidden, kernel_size=7, stride=2, padding=3, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(True),
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1, bias=False), nn.BatchNorm2d(hidden),
            nn.ReLU(True),
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1, bias=False), nn.BatchNorm2d(hidden),
            nn.ReLU(True))

    class PatchEmbed(nn.Module):
        """Два «стебля» (лицо, фигура) → перекрёстное внимание → токены VOLO."""

        def __init__(self, img_size: int, patch_size: int, hidden: int, embed: int) -> None:
            super().__init__()
            self.conv = True
            self.conv1, self.conv2 = stem(hidden), stem(hidden)
            k = patch_size // 2
            self.proj1 = nn.Conv2d(hidden, embed, kernel_size=k, stride=k)
            self.proj2 = nn.Conv2d(hidden, embed, kernel_size=k, stride=k)
            side = (img_size + 1) // 2 // k
            self.map = CrossBottleneckAttn(embed, dim_out=embed, feat_size=(side, side), num_heads=1)

        def forward(self, x: Any) -> Any:
            return self.map(torch.cat([self.proj1(self.conv1(x[:, :3])), self.proj2(self.conv2(x[:, 3:]))], dim=1))

    class MiVolo(VOLO):
        def __init__(self) -> None:
            super().__init__(layers=[4, 4, 8, 2], img_size=INPUT, in_chans=6, num_classes=3,
                             embed_dims=[192, 384, 384, 384], num_heads=[6, 12, 12, 12])
            self.patch_embed = PatchEmbed(INPUT, 8, 64, 192)
            trunc_normal_(self.pos_embed, std=0.02)

        def forward_features(self, x: Any) -> Any:
            x = self.patch_embed(x).permute(0, 2, 3, 1)
            x = self.forward_tokens(x)
            if self.post_network is not None:
                x = self.forward_cls(x)
            return self.norm(x)

        def forward(self, x: Any) -> Any:
            x = self.forward_features(x)
            out = self.head(x[:, 0])
            if self.aux_head is not None:
                out = out + 0.5 * self.aux_head(x[:, 1:]).max(1)[0]
            return out

    return MiVolo()


def letterbox(img: np.ndarray, size: int = INPUT) -> np.ndarray:
    """Вписать в квадрат с чёрными полями, как ``class_letterbox`` авторов."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def to_input(bgr: Optional[np.ndarray]) -> np.ndarray:
    """BGR → нормированный RGB 3×384×384; ``None`` (фигуры нет) — нули после нормировки, как у авторов."""
    if bgr is None:
        return ((np.zeros((INPUT, INPUT, 3), np.float32) - MEAN) / STD).transpose(2, 0, 1)
    rgb = cv2.cvtColor(letterbox(bgr), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


class MiVolo:
    """Возраст и пол по кропу лица; ``margin`` — поле вокруг рамки детектора (доля её размера)."""

    name = "mivolo"
    attributes = ("gender", "age_estimate", "age_group")
    MARGIN = 0.2  # рамка детектора — брови…подбородок; авторы учили на рамках чуть шире

    def __init__(self, model_path: str, *, margin: float = MARGIN, flip: bool = False) -> None:
        import torch
        from safetensors.torch import load_file

        torch.set_grad_enabled(False)
        net = _build(torch)
        state = {k.removeprefix("mivolo.model."): v.float() for k, v in load_file(model_path).items()}
        net.load_state_dict(state, strict=True)
        net.eval()
        self._torch, self._net = torch, net
        self.margin, self.flip = margin, flip
        self.version = f"mivolo_v2_384/face/m{margin:g}" + ("/flip" if flip else "")

    def face_crop(self, ctx: FaceContext) -> Optional[np.ndarray]:
        crop, _ = ctx.crop(margin=self.margin)
        return None if crop.size == 0 or min(crop.shape[:2]) < 8 else crop

    def raw(self, faces: list[np.ndarray]) -> np.ndarray:
        """Пачка кропов лиц → (N, 3): логиты пола (male, female) и нормированный возраст."""
        body = to_input(None)
        x = np.stack([np.concatenate([to_input(f), body]) for f in faces]).astype(np.float32)
        with self._torch.no_grad():
            return self._net(self._torch.from_numpy(x)).numpy().astype(np.float64)

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        from .attributes import age_group_scores

        crop = self.face_crop(ctx)
        if crop is None:
            return [Prediction(a, null_reason="face_too_small") for a in self.attributes]
        out = self.raw([crop, crop[:, ::-1]] if self.flip else [crop]).mean(axis=0)
        e = np.exp(out[:2] - out[:2].max())
        male, female = e / e.sum()
        age = float(np.clip(out[2] * (MAX_AGE - MIN_AGE) + AVG_AGE, 0.0, 110.0))
        return [
            Prediction.categorical("gender", {"male": float(male), "female": float(female)}),
            Prediction.numeric("age_estimate", age, 0.8),
            Prediction.categorical("age_group", age_group_scores(age)),
        ]
