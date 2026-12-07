from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch import nn
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.ops import roi_align
from tqdm.auto import tqdm


LANDMARK_SYMBOLS = "A ANS B Me N Or Pog PNS Pn R S Ar Co Gn Go Po LPM LIT LMT UPM UIA UIT UMT LIA Li Ls N\` Pog\` Sn".split()
TARGET_MODE = "consensus"
INPUT_SIZE = 512
BATCH_SIZE = 2
NUM_WORKERS = 2
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15

LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 2.0

NUM_STEPS = 6
BEAM_WIDTH = 6
BRANCH_FACTOR = 5
PATCH_SIZE = 3
ROI_RADIUS = 2.5
MERGE_RADIUS_PX = 6.0
TERMINAL_RADIUS_PX = 2.5
MAX_STEP_SIZE = 0.10
STEP_DECAY = 0.72
SOFTMIN_TAU = 0.02
HIDDEN_DIM = 192
USE_PRETRAINED = True

SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch() -> torch.device:
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def require_local_files() -> None:
    if not DATA_ROOT.exists():
        raise FileNotFoundError(DATA_ROOT)
    if not MACHINE_CSV.exists():
        raise FileNotFoundError(MACHINE_CSV)
    if USE_PRETRAINED and not LOCAL_RESNET50_WEIGHTS.exists():
        raise FileNotFoundError(LOCAL_RESNET50_WEIGHTS)


def get_landmark_metadata(data_root: Path) -> tuple[list[str], list[str]]:
    sample_json = next(
        (
            data_root
            / "train"
            / "Annotations"
            / "Cephalometric Landmarks"
            / "Senior Orthodontists"
        ).glob("*.json")
    )
    sample = json.loads(sample_json.read_text())
    return [lm["symbol"] for lm in sample["landmarks"]], [lm["title"] for lm in sample["landmarks"]]


def load_annotation(json_path: Path, landmark_order: list[str]) -> np.ndarray:
    payload = json.loads(json_path.read_text())
    lookup = {landmark["symbol"]: landmark["value"] for landmark in payload["landmarks"]}
    coords = np.zeros((len(landmark_order), 2), dtype=np.float32)
    for idx, symbol in enumerate(landmark_order):
        coords[idx, 0] = float(lookup[symbol]["x"])
        coords[idx, 1] = float(lookup[symbol]["y"])
    return coords


def resolve_target(record: dict[str, Any], mode: str = TARGET_MODE) -> np.ndarray:
    if mode == "junior":
        return record["coords_junior"].copy()
    if mode == "senior":
        return record["coords_senior"].copy()
    if mode == "consensus":
        return ((record["coords_junior"] + record["coords_senior"]) / 2.0).astype(np.float32)
    raise ValueError(f"Unsupported target mode: {mode}")


def build_records(data_root: Path, landmark_symbols: list[str]) -> dict[str, list[dict[str, Any]]]:
    machine_df = pd.read_csv(MACHINE_CSV)
    machine_map = machine_df.set_index("cephalogram_id").to_dict(orient="index")
    records_by_split: dict[str, list[dict[str, Any]]] = {}

    for split in ["train", "valid", "test"]:
        image_dir = data_root / split / "Cephalograms"
        junior_dir = data_root / split / "Annotations" / "Cephalometric Landmarks" / "Junior Orthodontists"
        senior_dir = data_root / split / "Annotations" / "Cephalometric Landmarks" / "Senior Orthodontists"
        cvm_dir = data_root / split / "Annotations" / "CVM Stages"
        records = []

        for image_path in sorted(image_dir.glob("*")):
            if not image_path.is_file():
                continue
            ceph_id = image_path.stem
            with Image.open(image_path) as image:
                width, height = image.size
            cvm_payload = json.loads((cvm_dir / f"{ceph_id}.json").read_text())
            machine_payload = machine_map[ceph_id]
            records.append(
                {
                    "split": split,
                    "ceph_id": ceph_id,
                    "image_path": image_path,
                    "image_suffix": image_path.suffix.lower(),
                    "coords_junior": load_annotation(junior_dir / f"{ceph_id}.json", landmark_symbols),
                    "coords_senior": load_annotation(senior_dir / f"{ceph_id}.json", landmark_symbols),
                    "orig_size": np.asarray([width, height], dtype=np.float32),
                    "pixel_size": float(machine_payload["pixel_size"]),
                    "machine": machine_payload["machine"],
                    "cvm_stage": int(cvm_payload["cvm_stage"]["value"]),
                }
            )
        records_by_split[split] = records
    return records_by_split


def apply_intensity_augmentation(image: Image.Image) -> Image.Image:
    if random.random() < 0.80:
        image = TF.adjust_contrast(image, random.uniform(0.85, 1.15))
    if random.random() < 0.80:
        image = TF.adjust_brightness(image, random.uniform(0.90, 1.10))
    if random.random() < 0.25:
        image = TF.gaussian_blur(image, kernel_size=3)
    return image


def letterbox_resize(image: Image.Image, target_size: int) -> tuple[Image.Image, float, np.ndarray]:
    width, height = image.size
    scale = min(target_size / width, target_size / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    pad_left = (target_size - new_width) // 2
    pad_top = (target_size - new_height) // 2
    pad_right = target_size - new_width - pad_left
    pad_bottom = target_size - new_height - pad_top
    padded = ImageOps.expand(resized, border=(pad_left, pad_top, pad_right, pad_bottom), fill=0)
    return padded, float(scale), np.asarray([pad_left, pad_top], dtype=np.float32)


class AarizGDEEDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], train: bool) -> None:
        self.records = records
        self.train = train

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        with Image.open(record["image_path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        if self.train:
            image = apply_intensity_augmentation(image)
        image, scale, pad = letterbox_resize(image, INPUT_SIZE)
        image_tensor = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)

        target_original = resolve_target(record)
        target_resized = target_original.copy()
        target_resized[:, 0] = target_resized[:, 0] * scale + pad[0]
        target_resized[:, 1] = target_resized[:, 1] * scale + pad[1]
        target_norm = target_resized / float(INPUT_SIZE)

        return {
            "image": image_tensor,
            "target_norm": torch.tensor(target_norm, dtype=torch.float32),
            "target_original": torch.tensor(target_original, dtype=torch.float32),
            "scale": torch.tensor(scale, dtype=torch.float32),
            "pad": torch.tensor(pad, dtype=torch.float32),
            "orig_size": torch.tensor(record["orig_size"], dtype=torch.float32),
            "pixel_size": torch.tensor(record["pixel_size"], dtype=torch.float32),
            "ceph_id": record["ceph_id"],
            "image_path": str(record["image_path"]),
        }


class ResNetBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        backbone = models.resnet50(weights=None)
        if USE_PRETRAINED:
            state_dict = torch.load(LOCAL_RESNET50_WEIGHTS, map_location="cpu", weights_only=True)
            backbone.load_state_dict(state_dict, strict=True)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.layer1(x)
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c3, c4, c5


class FeaturePyramid(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj_c3 = nn.Conv2d(512, HIDDEN_DIM, kernel_size=1)
        self.proj_c4 = nn.Conv2d(1024, HIDDEN_DIM, kernel_size=1)
        self.proj_c5 = nn.Conv2d(2048, HIDDEN_DIM, kernel_size=1)
        self.out = nn.Sequential(
            nn.Conv2d(HIDDEN_DIM * 3, HIDDEN_DIM, kernel_size=3, padding=1),
            nn.BatchNorm2d(HIDDEN_DIM),
            nn.GELU(),
            nn.Conv2d(HIDDEN_DIM, HIDDEN_DIM, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, features: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        c3, c4, c5 = features
        target_size = c3.shape[-2:]
        f3 = self.proj_c3(c3)
        f4 = F.interpolate(self.proj_c4(c4), size=target_size, mode="bilinear", align_corners=False)
        f5 = F.interpolate(self.proj_c5(c5), size=target_size, mode="bilinear", align_corners=False)
        return self.out(torch.cat([f3, f4, f5], dim=1))


class NeighborhoodEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(HIDDEN_DIM, HIDDEN_DIM, kernel_size=1),
            nn.GELU(),
            nn.Flatten(start_dim=1),
            nn.Linear(HIDDEN_DIM * PATCH_SIZE * PATCH_SIZE, HIDDEN_DIM),
            nn.LayerNorm(HIDDEN_DIM),
            nn.GELU(),
        )

    def forward(self, feature_map: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        batch_size, _, feat_h, feat_w = feature_map.shape
        _, num_landmarks, num_nodes, _ = positions.shape
        flat_positions = positions.reshape(batch_size * num_landmarks * num_nodes, 2)
        batch_indices = torch.arange(batch_size, device=feature_map.device).repeat_interleave(num_landmarks * num_nodes).float()

        centers_x = flat_positions[:, 0] * float(feat_w - 1)
        centers_y = flat_positions[:, 1] * float(feat_h - 1)
        x1 = (centers_x - ROI_RADIUS).clamp(0.0, max(float(feat_w - 2), 0.0))
        y1 = (centers_y - ROI_RADIUS).clamp(0.0, max(float(feat_h - 2), 0.0))
        x2 = (centers_x + ROI_RADIUS).clamp(1.0, max(float(feat_w - 1), 1.0))
        y2 = (centers_y + ROI_RADIUS).clamp(1.0, max(float(feat_h - 1), 1.0))
        x2 = torch.maximum(x2, x1 + 1.0)
        y2 = torch.maximum(y2, y1 + 1.0)

        boxes = torch.stack([batch_indices, x1, y1, x2, y2], dim=1)
        patches = roi_align(feature_map, boxes, output_size=PATCH_SIZE, spatial_scale=1.0, aligned=True)
        descriptors = self.proj(patches)
        return descriptors.view(batch_size, num_landmarks, num_nodes, -1)


def make_branch_offsets() -> torch.Tensor:
    offsets = [[0.0, 0.0]]
    extra = BRANCH_FACTOR - 1
    for idx in range(extra):
        angle = 2.0 * math.pi * idx / max(extra, 1)
        offsets.append([math.cos(angle), math.sin(angle)])
    return torch.tensor(offsets, dtype=torch.float32)


def fuse_and_select_nodes(
    positions: torch.Tensor,
    states: torch.Tensor,
    scores: torch.Tensor,
    stop_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, num_landmarks, num_candidates, _ = positions.shape
    device = positions.device
    merge_radius = MERGE_RADIUS_PX / float(INPUT_SIZE)

    fused_positions = []
    fused_states = []
    fused_scores = []
    fused_stops = []
    for batch_idx in range(batch_size):
        lp, ls, lsc, lst = [], [], [], []
        for landmark_idx in range(num_landmarks):
            pos = positions[batch_idx, landmark_idx]
            state = states[batch_idx, landmark_idx]
            score = scores[batch_idx, landmark_idx]
            stop = stop_logits[batch_idx, landmark_idx]
            order = torch.argsort(score, descending=True)
            pos, state, score, stop = pos[order], state[order], score[order], stop[order]
            used = torch.zeros(num_candidates, dtype=torch.bool, device=device)
            out_pos, out_state, out_score, out_stop = [], [], [], []
            for candidate_idx in range(num_candidates):
                if used[candidate_idx]:
                    continue
                dist = torch.linalg.vector_norm(pos - pos[candidate_idx], dim=-1)
                cluster = (dist <= merge_radius) & (~used)
                weights = torch.softmax(score[cluster], dim=0)
                out_pos.append((weights[:, None] * pos[cluster]).sum(dim=0))
                out_state.append((weights[:, None] * state[cluster]).sum(dim=0))
                out_score.append(torch.logsumexp(score[cluster], dim=0))
                out_stop.append((weights * stop[cluster]).sum(dim=0))
                used = used | cluster
                if len(out_pos) >= BEAM_WIDTH:
                    break
            while len(out_pos) < BEAM_WIDTH:
                out_pos.append(out_pos[-1].clone())
                out_state.append(out_state[-1].clone())
                out_score.append(out_score[-1].clone() - 1.0)
                out_stop.append(out_stop[-1].clone())
            lp.append(torch.stack(out_pos[:BEAM_WIDTH], dim=0))
            ls.append(torch.stack(out_state[:BEAM_WIDTH], dim=0))
            lsc.append(torch.stack(out_score[:BEAM_WIDTH], dim=0))
            lst.append(torch.stack(out_stop[:BEAM_WIDTH], dim=0))
        fused_positions.append(torch.stack(lp, dim=0))
        fused_states.append(torch.stack(ls, dim=0))
        fused_scores.append(torch.stack(lsc, dim=0))
        fused_stops.append(torch.stack(lst, dim=0))
    return torch.stack(fused_positions), torch.stack(fused_states), torch.stack(fused_scores), torch.stack(fused_stops)


class GDEELandmarkModel(nn.Module):
    def __init__(self, num_landmarks: int) -> None:
        super().__init__()
        self.num_landmarks = num_landmarks
        self.backbone = ResNetBackbone()
        self.fpn = FeaturePyramid()
        self.neighborhood = NeighborhoodEncoder()
        self.query_embed = nn.Parameter(torch.randn(num_landmarks, HIDDEN_DIM) * 0.02)
        self.init_proj = nn.Sequential(nn.Linear(HIDDEN_DIM * 2, HIDDEN_DIM), nn.LayerNorm(HIDDEN_DIM), nn.GELU())
        self.node_update = nn.GRUCell(HIDDEN_DIM * 3, HIDDEN_DIM)
        self.child_proj = nn.Sequential(nn.Linear(HIDDEN_DIM * 4, HIDDEN_DIM), nn.LayerNorm(HIDDEN_DIM), nn.GELU())
        self.delta_head = nn.Sequential(nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.GELU(), nn.Linear(HIDDEN_DIM, 2))
        self.scale_head = nn.Sequential(nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.GELU(), nn.Linear(HIDDEN_DIM, 1))
        self.score_head = nn.Sequential(nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.GELU(), nn.Linear(HIDDEN_DIM, 1))
        self.stop_head = nn.Sequential(nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.GELU(), nn.Linear(HIDDEN_DIM, 1))
        self.register_buffer("branch_offsets", make_branch_offsets(), persistent=False)

    def forward(self, images: torch.Tensor) -> dict[str, Any]:
        feature_map = self.fpn(self.backbone(images))
        batch_size = images.shape[0]
        global_feat = F.adaptive_avg_pool2d(feature_map, 1).flatten(1)
        queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)
        positions = torch.full((batch_size, self.num_landmarks, 1, 2), 0.5, dtype=feature_map.dtype, device=images.device)
        hidden = self.init_proj(torch.cat([queries, global_feat.unsqueeze(1).expand(-1, self.num_landmarks, -1)], dim=-1)).unsqueeze(2)
        scores = torch.zeros(batch_size, self.num_landmarks, 1, dtype=feature_map.dtype, device=images.device)
        stop_logits = torch.zeros_like(scores)
        steps = []

        for step_idx in range(NUM_STEPS):
            num_nodes = positions.shape[2]
            node_desc = self.neighborhood(feature_map, positions)
            query_rep = queries.unsqueeze(2).expand(-1, -1, num_nodes, -1)
            global_rep = global_feat.unsqueeze(1).unsqueeze(2).expand(-1, self.num_landmarks, num_nodes, -1)
            update_input = torch.cat([node_desc, query_rep, global_rep], dim=-1)
            hidden = self.node_update(update_input.reshape(-1, update_input.shape[-1]), hidden.reshape(-1, hidden.shape[-1]))
            hidden = hidden.view(batch_size, self.num_landmarks, num_nodes, HIDDEN_DIM)

            step_scale = MAX_STEP_SIZE * (STEP_DECAY ** step_idx)
            delta = torch.tanh(self.delta_head(hidden)) * step_scale
            sigma = (F.softplus(self.scale_head(hidden)) + 1e-3) * step_scale
            base = (positions + delta).clamp(0.0, 1.0)
            child_positions = base.unsqueeze(3) + sigma.unsqueeze(3) * self.branch_offsets.view(1, 1, 1, BRANCH_FACTOR, 2)
            child_positions = child_positions.clamp(0.0, 1.0).view(batch_size, self.num_landmarks, num_nodes * BRANCH_FACTOR, 2)
            child_desc = self.neighborhood(feature_map, child_positions)
            parent_hidden = hidden.unsqueeze(3).expand(-1, -1, -1, BRANCH_FACTOR, -1).reshape(batch_size, self.num_landmarks, num_nodes * BRANCH_FACTOR, HIDDEN_DIM)
            query_rep = queries.unsqueeze(2).expand(-1, -1, num_nodes * BRANCH_FACTOR, -1)
            global_rep = global_feat.unsqueeze(1).unsqueeze(2).expand(-1, self.num_landmarks, num_nodes * BRANCH_FACTOR, -1)
            child_state = self.child_proj(torch.cat([child_desc, parent_hidden, query_rep, global_rep], dim=-1))
            parent_score = scores.unsqueeze(-1).expand(-1, -1, -1, BRANCH_FACTOR).reshape(batch_size, self.num_landmarks, num_nodes * BRANCH_FACTOR)
            child_scores = self.score_head(child_state).squeeze(-1) + parent_score
            child_stop = self.stop_head(child_state).squeeze(-1)
            positions, hidden, scores, stop_logits = fuse_and_select_nodes(child_positions, child_state, child_scores, child_stop)
            steps.append({"positions": positions, "scores": scores, "stop_logits": stop_logits})

        final_weights = torch.softmax(scores + 0.25 * stop_logits, dim=-1)
        pred_norm = (final_weights.unsqueeze(-1) * positions).sum(dim=2)
        return {"pred_norm": pred_norm, "final_positions": positions, "final_scores": scores, "final_stop_logits": stop_logits, "steps": steps}


def predictions_to_original(pred_norm: torch.Tensor, scales: torch.Tensor, pads: torch.Tensor, orig_sizes: torch.Tensor) -> torch.Tensor:
    pred_px = pred_norm.clamp(0.0, 1.0) * float(INPUT_SIZE)
    pred_original = pred_px.clone()
    pred_original[..., 0] = (pred_px[..., 0] - pads[:, 0].unsqueeze(1)) / scales.unsqueeze(1)
    pred_original[..., 1] = (pred_px[..., 1] - pads[:, 1].unsqueeze(1)) / scales.unsqueeze(1)
    pred_original[..., 0] = pred_original[..., 0].clamp(0.0)
    pred_original[..., 1] = pred_original[..., 1].clamp(0.0)
    pred_original[..., 0] = torch.minimum(pred_original[..., 0], (orig_sizes[:, 0] - 1.0).unsqueeze(1))
    pred_original[..., 1] = torch.minimum(pred_original[..., 1], (orig_sizes[:, 1] - 1.0).unsqueeze(1))
    return pred_original


class GDEELoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.terminal_radius = TERMINAL_RADIUS_PX / float(INPUT_SIZE)

    def forward(self, outputs: dict[str, Any], target_norm: torch.Tensor) -> dict[str, torch.Tensor]:
        coord_loss = F.smooth_l1_loss(outputs["pred_norm"], target_norm, beta=0.01)
        final_distances = torch.linalg.vector_norm(outputs["final_positions"] - target_norm.unsqueeze(2), dim=-1)
        final_weights = torch.softmax(outputs["final_scores"], dim=-1)
        expected_distance_loss = (final_weights * final_distances).sum(dim=-1).mean()
        path_losses, stop_losses = [], []
        for step in outputs["steps"]:
            distances = torch.linalg.vector_norm(step["positions"] - target_norm.unsqueeze(2), dim=-1)
            path_losses.append((-SOFTMIN_TAU * torch.logsumexp(-distances / SOFTMIN_TAU, dim=-1)).mean())
            labels = (distances <= self.terminal_radius).float()
            stop_losses.append(F.binary_cross_entropy_with_logits(step["stop_logits"], labels))
        path_loss = torch.stack(path_losses).mean()
        stop_loss = torch.stack(stop_losses).mean()
        loss = coord_loss + 0.35 * path_loss + 0.20 * expected_distance_loss + 0.10 * stop_loss
        return {
            "loss": loss,
            "coord_loss": coord_loss.detach(),
            "path_loss": path_loss.detach(),
            "expected_distance_loss": expected_distance_loss.detach(),
            "stop_loss": stop_loss.detach(),
        }


def summarize_errors(errors_px: torch.Tensor, pixel_sizes: torch.Tensor, orig_sizes: torch.Tensor, symbols: list[str], titles: list[str]) -> tuple[dict[str, float], pd.DataFrame]:
    errors_mm = errors_px * pixel_sizes.unsqueeze(1)
    diagonals = torch.linalg.vector_norm(orig_sizes, dim=1).unsqueeze(1).clamp_min(1.0)
    nme = errors_px / diagonals
    summary = {
        "mre_px": float(errors_px.mean().item()),
        "mre_mm": float(errors_mm.mean().item()),
        "nme": float(nme.mean().item()),
        "sdr_2mm": float((errors_mm <= 2.0).float().mean().item()),
        "sdr_2_5mm": float((errors_mm <= 2.5).float().mean().item()),
        "sdr_3mm": float((errors_mm <= 3.0).float().mean().item()),
        "sdr_4mm": float((errors_mm <= 4.0).float().mean().item()),
    }
    per_landmark = pd.DataFrame(
        {"symbol": symbols, "title": titles, "mre_px": errors_px.mean(dim=0).numpy(), "mre_mm": errors_mm.mean(dim=0).numpy()}
    ).sort_values("mre_mm", ascending=False)
    return summary, per_landmark


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: GDEELoss, device: torch.device, symbols: list[str], titles: list[str]):
    model.eval()
    totals = Counter()
    all_errors, all_pixel_sizes, all_orig_sizes = [], [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        target_norm = batch["target_norm"].to(device, non_blocking=True)
        outputs = model(images)
        losses = criterion(outputs, target_norm)
        batch_size = images.shape[0]
        for key, value in losses.items():
            totals[key] += float(value.item()) * batch_size
        totals["n_samples"] += batch_size

        pred_original = predictions_to_original(outputs["pred_norm"].detach().cpu(), batch["scale"], batch["pad"], batch["orig_size"])
        errors_px = torch.linalg.vector_norm(pred_original - batch["target_original"], dim=-1)
        all_errors.append(errors_px)
        all_pixel_sizes.append(batch["pixel_size"])
        all_orig_sizes.append(batch["orig_size"])
    metrics, per_landmark = summarize_errors(torch.cat(all_errors), torch.cat(all_pixel_sizes), torch.cat(all_orig_sizes), symbols, titles)
    n_samples = max(totals["n_samples"], 1)
    metrics.update({key: value / n_samples for key, value in totals.items() if key != "n_samples"})
    return metrics, per_landmark


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: GDEELoss, optimizer: torch.optim.Optimizer, scaler: GradScaler, device: torch.device) -> dict[str, float]:
    model.train()
    totals = Counter()
    amp_enabled = device.type == "cuda"
    for batch in tqdm(loader, desc="train", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        target_norm = batch["target_norm"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda" if amp_enabled else device.type, dtype=torch.float16, enabled=amp_enabled):
            losses = criterion(model(images), target_norm)
        scaler.scale(losses["loss"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()
        batch_size = images.shape[0]
        for key, value in losses.items():
            totals[key] += float(value.item()) * batch_size
        totals["n_samples"] += batch_size
    return {key: value / max(totals["n_samples"], 1) for key, value in totals.items() if key != "n_samples"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or evaluate GDEE on Aariz.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pixel-spacing-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backbone-weights", type=Path)
    mode.add_argument("--evaluate-weights", type=Path)
    args = parser.parse_args()

    global DATA_ROOT, MACHINE_CSV, LOCAL_RESNET50_WEIGHTS, OUTPUT_DIR, USE_PRETRAINED
    DATA_ROOT = args.data_root
    MACHINE_CSV = args.pixel_spacing_csv or DATA_ROOT / "cephalogram_machine_mappings.csv"
    LOCAL_RESNET50_WEIGHTS = args.backbone_weights
    OUTPUT_DIR = args.output_dir
    USE_PRETRAINED = args.evaluate_weights is None
    require_local_files()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    seed_everything(SEED)
    device = configure_torch()
    pin_memory = device.type == "cuda"

    symbols, titles = get_landmark_metadata(DATA_ROOT)
    records = build_records(DATA_ROOT, symbols)
    if symbols != LANDMARK_SYMBOLS:
        raise ValueError("Unexpected landmark order. Use the official Aariz annotations.")

    train_loader = DataLoader(AarizGDEEDataset(records["train"], train=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=pin_memory)
    valid_loader = DataLoader(AarizGDEEDataset(records["valid"], train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory)
    test_loader = DataLoader(AarizGDEEDataset(records["test"], train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory)

    model = GDEELandmarkModel(num_landmarks=len(symbols)).to(device)
    criterion = GDEELoss()
    if args.evaluate_weights is not None:
        state = torch.load(args.evaluate_weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        save_metrics(model, valid_loader, criterion, device, symbols, titles, "validation")
        save_metrics(model, test_loader, criterion, device, symbols, titles, "test")
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)
    scaler = GradScaler(enabled=device.type == "cuda")

    best_metric = float("inf")
    best_epoch = 0
    best_state = None
    best_valid_metrics: dict[str, float] = {}
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        valid_metrics, _ = evaluate(model, valid_loader, criterion, device, symbols, titles)
        scheduler.step(valid_metrics["mre_mm"])
        row = {"epoch": epoch, "seconds": time.perf_counter() - start, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"valid_{k}": v for k, v in valid_metrics.items()}}
        history.append(row)
        print(f"epoch={epoch:03d} train_loss={train_metrics['loss']:.4f} valid_mre_mm={valid_metrics['mre_mm']:.4f}")

        if valid_metrics["mre_mm"] < best_metric:
            best_metric = valid_metrics["mre_mm"]
            best_epoch = epoch
            best_valid_metrics = dict(valid_metrics)
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break

    history_df = pd.DataFrame(history)
    history_df.to_csv(OUTPUT_DIR / "history.csv", index=False)
    if best_state is not None:
        model.load_state_dict(best_state)

    save_metrics(model, test_loader, criterion, device, symbols, titles, "test")
    pd.DataFrame([best_valid_metrics]).to_csv(OUTPUT_DIR / "validation_metrics.csv", index=False)
    torch.save(best_state, OUTPUT_DIR / "weights.pt")
    (OUTPUT_DIR / "run.json").write_text(json.dumps({"seed": SEED, "best_epoch": best_epoch,
                                                       "landmark_symbols": symbols}, indent=2))


def save_metrics(model, loader, criterion, device, symbols, titles, split):
    summary, per_landmark = evaluate(model, loader, criterion, device, symbols, titles)
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / f"{split}_metrics.csv", index=False)
    per_landmark.to_csv(OUTPUT_DIR / f"{split}_per_landmark.csv", index=False)


if __name__ == "__main__":
    main()
