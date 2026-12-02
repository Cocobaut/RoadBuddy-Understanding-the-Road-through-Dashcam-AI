"""
RoadBuddy AI - Phase 1 Custom PyTorch Model Architectures & Regex Post-Processing
=================================================================================
1. CLRNet (ResNet18 + FPN + Cross Layer Refinement Head) for Lane & Ego-Offset
2. DBNet (ResNet50/18 + FPN SegDetector + Vatti Polygon Unclip PostProcessor)
3. Regex Post-processing for Vietnamese Traffic Signs (Speed, Weight/Dimension, Time)
4. Traffic Sign Category Mapping (QCVN 41:2019/BGTVT)
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import resnet18

try:
    import pyclipper
    from shapely.geometry import Polygon
    HAS_POLYGON_LIBS = True
except ImportError:
    HAS_POLYGON_LIBS = False


# ==============================================================================
# 1. CLRNET ARCHITECTURE (PERCEPTION BRANCH 2 - LANE & EGO-OFFSET)
# ==============================================================================
class CLRNetFPN(nn.Module):
    """Feature Pyramid Network connecting C2, C3, C4 from ResNet18."""

    def __init__(self, in_channels: List[int] = [64, 128, 256, 512], out_channels: int = 64):
        super().__init__()
        self.lateral3 = nn.Conv2d(in_channels[2], out_channels, 1)
        self.lateral4 = nn.Conv2d(in_channels[3], out_channels, 1)
        self.smooth3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, c2: torch.Tensor, c3: torch.Tensor, c4: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p4 = self.lateral4(c4)
        p3 = self.lateral3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p4 = self.smooth4(p4)
        p3 = self.smooth3(p3)
        return p3, p4


class CLRHead(nn.Module):
    """Cross Layer Refinement Head predicting 4 lane existence logits and 72 X-coordinates."""

    def __init__(self, num_points: int = 72, max_lanes: int = 4, feat_dim: int = 64, dropout_rate: float = 0.2):
        super().__init__()
        self.num_points = num_points
        self.max_lanes = max_lanes

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_prior = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, max_lanes * (1 + num_points)),
        )

        self.refine_conv = nn.Sequential(
            nn.Conv2d(feat_dim, feat_dim, 3, padding=1),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_rate),
        )
        self.fc_refine = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, max_lanes * (1 + num_points)),
        )

    def forward(self, p3: torch.Tensor, p4: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = p4.shape[0]
        f4 = self.pool(p4).view(b, -1)
        out1 = self.fc_prior(f4).view(b, self.max_lanes, 1 + self.num_points)
        cls1 = out1[:, :, 0]
        coords1 = out1[:, :, 1:]

        f3 = self.refine_conv(p3)
        f3_pooled = self.pool(f3).view(b, -1)
        delta = self.fc_refine(f3_pooled).view(b, self.max_lanes, 1 + self.num_points)

        cls_final = torch.clamp(cls1 + delta[:, :, 0], min=-20.0, max=20.0)
        coords_raw = torch.clamp(coords1 + delta[:, :, 1:], min=-20.0, max=20.0)
        coords_final = torch.sigmoid(coords_raw)

        return {"cls_logits": cls_final, "coords": coords_final}


class CLRNet(nn.Module):
    """Complete CLRNet Model (ResNet18 Backbone + FPN + CLRHead)."""

    def __init__(self, num_points: int = 72, max_lanes: int = 4, dropout_rate: float = 0.2):
        super().__init__()
        base = resnet18(weights=None)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool

        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.fpn = CLRNetFPN(in_channels=[64, 128, 256, 512], out_channels=64)
        self.head = CLRHead(num_points=num_points, max_lanes=max_lanes, feat_dim=64, dropout_rate=dropout_rate)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        p3, p4 = self.fpn(c2, c3, c4)
        return self.head(p3, p4)


# ==============================================================================
# 2. DBNET ARCHITECTURE (TASK 1.3 OCR - TEXT DETECTION)
# ==============================================================================
class ResNetBackbone(nn.Module):
    """Multi-scale C2, C3, C4, C5 feature extractor from ResNet50 or ResNet18."""

    def __init__(self, name: str = "resnet50", pretrained: bool = False):
        super().__init__()
        if name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            self.channels = [256, 512, 1024, 2048]
        elif name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            self.channels = [64, 128, 256, 512]
        else:
            raise ValueError(f"Unsupported DBNet backbone: {name}")

        self.conv1 = net.conv1
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


class SegDetector(nn.Module):
    """FPN Neck + Differentiable Binarization Head for DBNet."""

    def __init__(
        self,
        in_channels: List[int],
        inner_channels: int = 256,
        k: int = 50,
        thresh_min: float = 0.3,
        thresh_max: float = 0.7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.k = k
        self.thresh_min = thresh_min
        self.thresh_max = thresh_max

        c2_ch, c3_ch, c4_ch, c5_ch = in_channels

        self.in5 = nn.Conv2d(c5_ch, inner_channels, kernel_size=1, bias=False)
        self.in4 = nn.Conv2d(c4_ch, inner_channels, kernel_size=1, bias=False)
        self.in3 = nn.Conv2d(c3_ch, inner_channels, kernel_size=1, bias=False)
        self.in2 = nn.Conv2d(c2_ch, inner_channels, kernel_size=1, bias=False)

        self.out5 = nn.Conv2d(inner_channels, inner_channels // 4, kernel_size=3, padding=1, bias=False)
        self.out4 = nn.Conv2d(inner_channels, inner_channels // 4, kernel_size=3, padding=1, bias=False)
        self.out3 = nn.Conv2d(inner_channels, inner_channels // 4, kernel_size=3, padding=1, bias=False)
        self.out2 = nn.Conv2d(inner_channels, inner_channels // 4, kernel_size=3, padding=1, bias=False)

        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

        self.prob_head = nn.Sequential(
            nn.Conv2d(inner_channels, inner_channels // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(inner_channels // 4),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity(),
            nn.ConvTranspose2d(inner_channels // 4, inner_channels // 4, kernel_size=2, stride=2),
            nn.BatchNorm2d(inner_channels // 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(inner_channels // 4, 1, kernel_size=2, stride=2),
            nn.Sigmoid(),
        )

        self.thresh_head = nn.Sequential(
            nn.Conv2d(inner_channels, inner_channels // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(inner_channels // 4),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity(),
            nn.ConvTranspose2d(inner_channels // 4, inner_channels // 4, kernel_size=2, stride=2),
            nn.BatchNorm2d(inner_channels // 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(inner_channels // 4, 1, kernel_size=2, stride=2),
            nn.Sigmoid(),
        )

    def forward(self, features: Tuple[torch.Tensor, ...], is_training: bool = False):
        c2, c3, c4, c5 = features

        p5 = self.in5(c5)
        p4 = self.in4(c4) + F.interpolate(p5, scale_factor=2, mode="nearest")
        p3 = self.in3(c3) + F.interpolate(p4, scale_factor=2, mode="nearest")
        p2 = self.in2(c2) + F.interpolate(p3, scale_factor=2, mode="nearest")

        s5 = F.interpolate(self.out5(p5), scale_factor=8, mode="bilinear", align_corners=False)
        s4 = F.interpolate(self.out4(p4), scale_factor=4, mode="bilinear", align_corners=False)
        s3 = F.interpolate(self.out3(p3), scale_factor=2, mode="bilinear", align_corners=False)
        s2 = self.out2(p2)

        fuse = torch.cat([s2, s3, s4, s5], dim=1)
        fuse = self.dropout(fuse)
        prob_map = self.prob_head(fuse)

        if is_training:
            thresh_raw = self.thresh_head(fuse)
            thresh_map = self.thresh_min + thresh_raw * (self.thresh_max - self.thresh_min)
            binary_map = 1.0 / (1.0 + torch.exp(-self.k * (prob_map - thresh_map)))
            return prob_map, thresh_map, binary_map
        return prob_map


class DBNet(nn.Module):
    """Complete DBNet Text Detector."""

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained: bool = False,
        inner_channels: int = 256,
        k: int = 50,
        thresh_min: float = 0.3,
        thresh_max: float = 0.7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = ResNetBackbone(name=backbone_name, pretrained=pretrained)
        self.detector = SegDetector(
            self.backbone.channels,
            inner_channels=inner_channels,
            k=k,
            thresh_min=thresh_min,
            thresh_max=thresh_max,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor, is_training: bool = False):
        features = self.backbone(x)
        return self.detector(features, is_training=is_training)


class DBPostProcessor:
    """Decodes DBNet Probability Map into Bounding Polygons and Confidence Scores."""

    def __init__(
        self,
        thresh: float = 0.3,
        box_thresh: float = 0.5,
        max_candidates: int = 100,
        unclip_ratio: float = 1.5,
        min_size: int = 3,
    ):
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.max_candidates = max_candidates
        self.unclip_ratio = unclip_ratio
        self.min_size = min_size

    def unclip(self, box: np.ndarray, unclip_ratio: float) -> np.ndarray:
        if not HAS_POLYGON_LIBS:
            return np.array([box])
        poly = Polygon(box)
        if poly.length <= 1e-6 or poly.area <= 1e-6:
            return np.array([box])
        distance = poly.area * unclip_ratio / (poly.length + 1e-6)
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(box.astype(int).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = offset.Execute(distance)
        return np.array(expanded, dtype=object) if expanded else np.array([])

    def box_score_fast(self, bitmap: np.ndarray, _box: np.ndarray) -> float:
        h, w = bitmap.shape[:2]
        box = _box.copy()
        xmin = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1))
        xmax = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
        ymin = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1))
        ymax = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        box[:, 0] = box[:, 0] - xmin
        box[:, 1] = box[:, 1] - ymin
        cv2.fillPoly(mask, [box.reshape(-1, 1, 2).astype(np.int32)], 1)
        return float(cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0])

    def __call__(self, prob_map: np.ndarray, orig_shape: Tuple[int, int]) -> Tuple[List[np.ndarray], List[float]]:
        orig_h, orig_w = orig_shape
        h, w = prob_map.shape[:2]
        bitmap = (prob_map > self.thresh).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        boxes: List[np.ndarray] = []
        scores: List[float] = []
        scale_x = orig_w / float(w)
        scale_y = orig_h / float(h)

        for contour in contours[: self.max_candidates]:
            if contour.shape[0] < 4:
                continue
            box = contour.reshape(-1, 2)
            score = self.box_score_fast(prob_map, box)
            if score < self.box_thresh:
                continue
            expanded = self.unclip(box, self.unclip_ratio)
            if len(expanded) == 0:
                continue
            exp_poly = np.array(expanded[0], dtype=np.float32).reshape(-1, 2)
            if exp_poly.shape[0] < 4:
                continue

            exp_poly[:, 0] = np.clip(exp_poly[:, 0] * scale_x, 0, orig_w - 1)
            exp_poly[:, 1] = np.clip(exp_poly[:, 1] * scale_y, 0, orig_h - 1)
            boxes.append(exp_poly.astype(np.int32))
            scores.append(score)

        return boxes, scores


# ==============================================================================
# 3. REGEX POST-PROCESSING FOR OCR TEXT (SECTION 1.3.3 OF SPECIFICATION.PDF)
# ==============================================================================
REGEX_SPEED_LIMIT = re.compile(r"(?i)\b(tối đa|tối thiểu)?\s*(\d{2,3})\s*(km/h|kmh|km)?\b")
REGEX_DIMENSION_LIMIT = re.compile(r"(?i)(\d+(?:[\.,]\d+)?)\s*(t|m|tấn|mét)\b")
REGEX_TIME_WINDOW = re.compile(r"(?i)(\d{1,2})\s*[h:]?\s*(\d{2})?\s*-\s*(\d{1,2})\s*[h:]?\s*(\d{2})?")


def parse_ocr_regex_attributes(ocr_text: str) -> List[Dict[str, Any]]:
    """
    Applies the three Regex Post-processing patterns from Specification Section 1.3.3:
      1. Speed Limit: r"(?i)\\b(tối đa|tối thiểu)?\\s*(\\d{2,3})\\s*(km/h)?\\b"
      2. Weight / Height Limit: r"(\\d+(\\.\\d+)?)\\s*(t|m|tấn|mét)"
      3. Prohibited Time Window: r"(\\d{1,2})h?(\\d{2})?\\s*-\\s*(\\d{1,2})h?(\\d{2})?"
    """
    if not ocr_text or not ocr_text.strip():
        return []

    text = ocr_text.strip()
    parsed_rules: List[Dict[str, Any]] = []

    # 1. Time Window Check first (so hours like 6h-22h aren't mistaken for weight/speed)
    for m in REGEX_TIME_WINDOW.finditer(text):
        h1, m1, h2, m2 = m.group(1), m.group(2) or "00", m.group(3), m.group(4) or "00"
        if 0 <= int(h1) <= 24 and 0 <= int(h2) <= 24:
            parsed_rules.append(
                {
                    "type": "time_restriction",
                    "start_time": f"{int(h1):02d}:{m1}",
                    "end_time": f"{int(h2):02d}:{m2}",
                    "raw_match": m.group(0),
                }
            )

    # 2. Weight / Dimension Limit Check
    for m in REGEX_DIMENSION_LIMIT.finditer(text):
        val_str = m.group(1).replace(",", ".")
        unit_raw = m.group(2).lower()
        unit = "T" if unit_raw in ("t", "tấn") else "m"
        try:
            val = float(val_str)
            if val.is_integer():
                val = int(val)
            parsed_rules.append({"type": "dimension_limit", "val": val, "unit": unit})
        except ValueError:
            pass

    # 3. Speed Limit Check (typical Vietnamese speed limits: 20 - 120 km/h)
    for m in REGEX_SPEED_LIMIT.finditer(text):
        prefix = (m.group(1) or "").lower()
        val_int = int(m.group(2))
        has_kmh = bool(m.group(3))
        if (20 <= val_int <= 120 and val_int % 5 == 0) or has_kmh or prefix:
            limit_subtype = "min_speed_limit" if "tối thiểu" in prefix else "speed_limit"
            parsed_rules.append({"type": limit_subtype, "val": val_int, "unit": "km/h"})

    return parsed_rules


# ==============================================================================
# 4. SIGN CODE & SEMANTIC CLASS NORMALIZATION (QCVN 41:2019/BGTVT)
# ==============================================================================
SIGN_CODE_REGEX = re.compile(r"\b(DP\.\d+[a-z0-9]*|IE\.\d+[a-z0-9]*|[PWRI S B]\.\d+[a-z0-9]*)\b", re.IGNORECASE)


def extract_clean_sign_code(raw_name: str) -> str:
    """
    Extracts standardized QCVN 41:2019 sign code (e.g., 'P.123a', 'W.205a', 'R.301c', 'I.407a')
    from either YOLO class names or DINOv2 Wikipedia folder names.
    """
    if not raw_name:
        return "UNKNOWN"
    decoded = unquote(raw_name).strip()
    if "_" in decoded:
        prefix = decoded.split("_")[0]
        if SIGN_CODE_REGEX.match(prefix):
            return prefix
    match = SIGN_CODE_REGEX.search(decoded)
    if match:
        return match.group(1)
    return decoded


def map_sign_code_to_semantic_class(code: str, default_type: str = "traffic_sign") -> str:
    """
    Maps QCVN 41:2019 sign prefix to Specification semantic class names:
      - P.* -> prohibitory_sign
      - W.* -> warning_sign
      - R.* -> mandatory_sign
      - I.*, IE.*, DP.*, B.* -> indication_sign
      - S.* -> auxiliary_sign
      - green/red/yellow -> traffic_light
    """
    if not code:
        return default_type
    c = code.upper().strip()
    if c in ("GREEN", "RED", "YELLOW") or default_type == "traffic_light":
        return "traffic_light"
    if c.startswith("P."):
        return "prohibitory_sign"
    if c.startswith("W."):
        return "warning_sign"
    if c.startswith("R."):
        return "mandatory_sign"
    if c.startswith(("I.", "IE.", "DP.", "B.")):
        return "indication_sign"
    if c.startswith("S."):
        return "auxiliary_sign"
    return default_type
