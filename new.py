"""
=============================================================================
  Scalable and Robust Deep Learning Models for Space Debris Detection
  YOLOv5 + PSO (Particle Swarm Optimization) Hyperparameter Tuning
=============================================================================
Dataset structure expected:
  - image/          : folder containing images named 0.jpg, 1.jpg, ...
  - train.csv       : columns → ImageID, bboxes (list of [x1,y1,x2,y2])
=============================================================================
"""

import os
import ast
import random
import copy
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────
# 0. CONFIGURATION
# ─────────────────────────────────────────────────────────────────
CFG = dict(
    IMAGE_DIR    = "image",          # folder with your images
    CSV_PATH     = "train.csv",      # annotations CSV
    IMG_SIZE     = 416,              # YOLO input size
    NUM_CLASSES  = 1,                # space debris = 1 class
    VAL_SPLIT    = 0.15,
    TEST_SPLIT   = 0.10,
    SEED         = 42,
    DEVICE       = "cuda" if torch.cuda.is_available() else "cpu",

    # ── Baseline training ──
    BASELINE_LR      = 1e-3,
    BASELINE_BS      = 16,
    BASELINE_EPOCHS  = 20,
    BASELINE_MOMENTUM= 0.9,
    BASELINE_WD      = 1e-4,

    # ── PSO settings ──
    N_PARTICLES  = 10,
    N_ITER       = 15,
    W            = 0.5,   # inertia weight
    C1           = 1.5,   # cognitive (personal best)
    C2           = 1.5,   # social    (global  best)

    # ── Hyperparameter search bounds ──
    # [lr, batch_size, epochs, momentum, weight_decay]
    LB = [1e-5,  4,  5, 0.80, 1e-5],
    UB = [1e-2, 32, 30, 0.99, 1e-2],

    OUTPUT_DIR = "outputs",
)
os.makedirs(CFG["OUTPUT_DIR"], exist_ok=True)
random.seed(CFG["SEED"])
np.random.seed(CFG["SEED"])
torch.manual_seed(CFG["SEED"])


# ─────────────────────────────────────────────────────────────────
# 1. DATASET & DATA LOADING
# ─────────────────────────────────────────────────────────────────
class DebrisDataset(Dataset):
    """
    Loads space debris images + bounding boxes from CSV.
    CSV format: ImageID (int), bboxes (list of [x1,y1,x2,y2])
    Returns image tensor + target dict compatible with Faster-RCNN / YOLO style.
    """
    def __init__(self, df, img_dir, img_size=416, augment=False):
        self.df       = df.reset_index(drop=True)
        self.img_dir  = img_dir
        self.img_size = img_size
        self.augment  = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row     = self.df.iloc[idx]
        img_id  = int(row["ImageID"])
        bboxes  = ast.literal_eval(row["bboxes"]) if isinstance(row["bboxes"], str) else row["bboxes"]

        # ── Load image (try common extensions) ──
        img = None
        for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            path = os.path.join(self.img_dir, f"{img_id}{ext}")
            if os.path.exists(path):
                img = Image.open(path).convert("RGB")
                break

        if img is None:
            # Fallback: blank image (for testing without the actual images)
            img = Image.new("RGB", (self.img_size, self.img_size), color=(20, 20, 40))

        orig_w, orig_h = img.size
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)

        # ── Scale bboxes to new size ──
        sx = self.img_size / max(orig_w, 1)
        sy = self.img_size / max(orig_h, 1)
        scaled_boxes = []
        for box in bboxes:
            x1, y1, x2, y2 = box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy
            x1, x2 = min(x1,x2), max(x1,x2)
            y1, y2 = min(y1,y2), max(y1,y2)
            x2 = min(x2, self.img_size)
            y2 = min(y2, self.img_size)
            if x2-x1 > 2 and y2-y1 > 2:
                scaled_boxes.append([x1, y1, x2, y2])

        # ── Augmentation ──
        if self.augment:
            img, scaled_boxes = self._augment(img, scaled_boxes)

        # ── To tensor ──
        img_tensor = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std =[0.229, 0.224, 0.225]),
        ])(img)

        if len(scaled_boxes) == 0:
            boxes  = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,),   dtype=torch.int64)
        else:
            boxes  = torch.tensor(scaled_boxes, dtype=torch.float32)
            labels = torch.ones(len(scaled_boxes), dtype=torch.int64)

        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor([img_id])}
        return img_tensor, target

    def _augment(self, img, boxes):
        """Random horizontal flip + brightness/contrast jitter."""
        if random.random() > 0.5:
            img = TF.hflip(img)
            w   = self.img_size
            boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]
        img = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)(img)
        return img, boxes


def collate_fn(batch):
    return tuple(zip(*batch))


def build_dataloaders(cfg):
    df = pd.read_csv(cfg["CSV_PATH"],nrows=503)
    print(f"[Dataset] Total samples: {len(df)}")

    train_df, tmp_df = train_test_split(df, test_size=cfg["VAL_SPLIT"]+cfg["TEST_SPLIT"],
                                        random_state=cfg["SEED"])
    val_df,  test_df = train_test_split(tmp_df, test_size=cfg["TEST_SPLIT"]/(cfg["VAL_SPLIT"]+cfg["TEST_SPLIT"]),
                                        random_state=cfg["SEED"])
    print(f"[Dataset] Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    train_ds = DebrisDataset(train_df, cfg["IMAGE_DIR"], cfg["IMG_SIZE"], augment=True)
    val_ds   = DebrisDataset(val_df,   cfg["IMAGE_DIR"], cfg["IMG_SIZE"], augment=False)
    test_ds  = DebrisDataset(test_df,  cfg["IMAGE_DIR"], cfg["IMG_SIZE"], augment=False)

    return train_ds, val_ds, test_ds, train_df, val_df, test_df


# ─────────────────────────────────────────────────────────────────
# 2. YOLO-STYLE MODEL  (Lightweight custom backbone)
# ─────────────────────────────────────────────────────────────────
class ConvBnRelu(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.1, inplace=True),
        )
    def forward(self, x): return self.block(x)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cv1 = ConvBnRelu(c, c//2, 1, 1, 0)
        self.cv2 = ConvBnRelu(c//2, c, 3, 1, 1)
    def forward(self, x): return x + self.cv2(self.cv1(x))


class YOLOBackbone(nn.Module):
    """Darknet-inspired backbone: 5 downsampling stages."""
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(ConvBnRelu(3,  32), ConvBnRelu(32,  64, 3, 2))
        self.stage2 = nn.Sequential(ResBlock(64),  ConvBnRelu(64, 128, 3, 2))
        self.stage3 = nn.Sequential(*[ResBlock(128) for _ in range(2)],
                                     ConvBnRelu(128, 256, 3, 2))
        self.stage4 = nn.Sequential(*[ResBlock(256) for _ in range(4)],
                                     ConvBnRelu(256, 512, 3, 2))
        self.stage5 = nn.Sequential(*[ResBlock(512) for _ in range(4)],
                                     ConvBnRelu(512, 1024, 3, 2))

    def forward(self, x):
        x = self.stage1(x)   # /2
        x = self.stage2(x)   # /4
        p3 = self.stage3(x)  # /8   → small-scale
        p4 = self.stage4(p3) # /16  → medium-scale
        p5 = self.stage5(p4) # /32  → large-scale
        return p3, p4, p5


class DetectionHead(nn.Module):
    """Single-scale detection head → (B, num_anchors*(5+nc), H, W)."""
    def __init__(self, in_c, num_anchors=3, num_classes=1):
        super().__init__()
        out = num_anchors * (5 + num_classes)
        self.conv = nn.Sequential(
            ConvBnRelu(in_c, in_c//2, 1, 1, 0),
            ConvBnRelu(in_c//2, in_c, 3, 1, 1),
            nn.Conv2d(in_c, out, 1),
        )
    def forward(self, x): return self.conv(x)


class YOLODebrisDetector(nn.Module):
    """
    Multi-scale YOLO detector for space debris.
    Three detection heads (small / medium / large objects).
    """
    NUM_ANCHORS = 3

    def __init__(self, num_classes=1, img_size=416):
        super().__init__()
        self.num_classes = num_classes
        self.img_size    = img_size

        self.backbone = YOLOBackbone()

        # Neck: simple upsampling path
        self.neck_p5 = ConvBnRelu(1024, 512, 1, 1, 0)
        self.neck_p4 = ConvBnRelu(512+512, 256, 1, 1, 0)
        self.neck_p3 = ConvBnRelu(256+256, 128, 1, 1, 0)

        # Heads
        self.head_large  = DetectionHead(512, self.NUM_ANCHORS, num_classes)   # /32
        self.head_medium = DetectionHead(256, self.NUM_ANCHORS, num_classes)   # /16
        self.head_small  = DetectionHead(128, self.NUM_ANCHORS, num_classes)   # /8

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        p3, p4, p5 = self.backbone(x)

        # Neck
        f5  = self.neck_p5(p5)                                   # 13×13
        f4  = self.neck_p4(torch.cat([
                  nn.functional.interpolate(f5, scale_factor=2, mode='nearest'),
                  p4], dim=1))                                    # 26×26
        f3  = self.neck_p3(torch.cat([
                  nn.functional.interpolate(f4, scale_factor=2, mode='nearest'),
                  p3], dim=1))                                    # 52×52

        out_large  = self.head_large(f5)
        out_medium = self.head_medium(f4)
        out_small  = self.head_small(f3)

        return out_large, out_medium, out_small   # raw logits


# ─────────────────────────────────────────────────────────────────
# 3. LOSS FUNCTION
# ─────────────────────────────────────────────────────────────────
class YOLOLoss(nn.Module):
    """
    Simplified YOLO loss:
      - Objectness  : BCE
      - Box         : MSE on (cx,cy,w,h) normalised to grid cell
      - Class       : BCE
    Anchors are placed at grid centres; ground-truth is assigned to
    the closest anchor per scale.
    """
    ANCHORS = {
        'large' : [(116,90),(156,198),(373,326)],
        'medium': [( 30,61),( 62,45),( 59,119)],
        'small' : [( 10,13),( 16,30),( 33,23)],
    }

    def __init__(self, num_classes=1, img_size=416):
        super().__init__()
        self.nc       = num_classes
        self.img_size = img_size
        self.bce      = nn.BCEWithLogitsLoss()
        self.mse      = nn.MSELoss()

    def forward(self, preds, targets):
        """
        preds   : (out_large, out_medium, out_small)
        targets : list of dicts with 'boxes' and 'labels'
        """
        total_loss = torch.tensor(0., requires_grad=True, device=preds[0].device)
        for pred, scale in zip(preds, ['large', 'medium', 'small']):
            loss = self._scale_loss(pred, targets, scale)
            total_loss = total_loss + loss
        return total_loss

    def _scale_loss(self, pred, targets, scale):
        B, C, H, W = pred.shape
        na   = 3          # num anchors
        nc   = self.nc
        stride = self.img_size // H

        # Reshape → (B, na, H, W, 5+nc)
        pred = pred.view(B, na, 5+nc, H, W).permute(0,1,3,4,2).contiguous()

        obj_loss  = torch.tensor(0., device=pred.device)
        box_loss  = torch.tensor(0., device=pred.device)
        cls_loss  = torch.tensor(0., device=pred.device)
        n_obj = 0

        for b in range(B):
            gt_boxes = targets[b]["boxes"]   # (N,4) x1y1x2y2
            if len(gt_boxes) == 0:
                continue
            # Convert gt to cx,cy,w,h normalised to feature-map
            gt_cx = ((gt_boxes[:,0]+gt_boxes[:,2])/2) / stride
            gt_cy = ((gt_boxes[:,1]+gt_boxes[:,3])/2) / stride
            gt_w  = (gt_boxes[:,2]-gt_boxes[:,0])     / stride
            gt_h  = (gt_boxes[:,3]-gt_boxes[:,1])     / stride

            for n in range(len(gt_boxes)):
                gx, gy = gt_cx[n].long().clamp(0,W-1), gt_cy[n].long().clamp(0,H-1)
                # Assign to anchor 0 (simplified; real YOLO uses IoU matching)
                pred_cell = pred[b, 0, gy, gx]   # (5+nc,)

                # Objectness
                obj_target = torch.ones(1, device=pred.device)
                obj_loss  = obj_loss + self.bce(pred_cell[4:5], obj_target)

                # Box
                tx = gt_cx[n] - gx.float()
                ty = gt_cy[n] - gy.float()
                tw = torch.log(gt_w[n].clamp(min=1e-6))
                th = torch.log(gt_h[n].clamp(min=1e-6))
                box_target = torch.stack([tx,ty,tw,th])
                box_loss = box_loss + self.mse(pred_cell[:4], box_target.to(pred.device))

                # Class
                cls_target = torch.zeros(nc, device=pred.device)
                cls_target[0] = 1.0
                cls_loss = cls_loss + self.bce(pred_cell[5:5+nc], cls_target)
                n_obj += 1

        if n_obj > 0:
            return (obj_loss + box_loss + cls_loss) / n_obj
        return torch.tensor(0., device=pred.device)


# ─────────────────────────────────────────────────────────────────
# 4. METRICS
# ─────────────────────────────────────────────────────────────────
def compute_iou(box1, box2):
    """IoU between two boxes [x1,y1,x2,y2]."""
    xi1 = max(box1[0], box2[0]); yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2]); yi2 = min(box1[3], box2[3])
    inter = max(0, xi2-xi1) * max(0, yi2-yi1)
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = area1 + area2 - inter + 1e-6
    return inter / union


def evaluate(model, dataloader, criterion, device, iou_thresh=0.5):
    """Returns avg_loss, precision, recall, f1."""
    model.eval()
    total_loss = 0.0
    tp = fp = fn = 0

    with torch.no_grad():
        for imgs, targets in dataloader:
            imgs_t = torch.stack(imgs).to(device)
            preds  = model(imgs_t)
            loss   = criterion(preds, targets)
            total_loss += loss.item()

            # Decode predictions (simplified: use objectness score)
            for b, tgt in enumerate(targets):
                gt_boxes = tgt["boxes"].numpy()
                pred_large = preds[0][b]   # (C, H, W) where C = na*(5+nc)

                # Flatten all predictions, pick top-k by objectness
                C, H, W = pred_large.shape
                na = 3
                nc = CFG["NUM_CLASSES"]
                pred_r   = pred_large.view(na, 5+nc, H, W)
                obj_map  = torch.sigmoid(pred_r[0, 4]).cpu().numpy()
                pred_boxes_b = []

                stride = CFG["IMG_SIZE"] // H
                ys, xs = np.where(obj_map > 0.4)
                for y, x in zip(ys, xs):
                    cx = (x + 0.5) * stride; cy = (y + 0.5) * stride
                    w  = stride * 2;           h = stride * 2
                    pred_boxes_b.append([cx-w/2, cy-h/2, cx+w/2, cy+h/2])

                matched_gt = set()
                for pb in pred_boxes_b:
                    best_iou, best_j = 0, -1
                    for j, gb in enumerate(gt_boxes):
                        iou = compute_iou(pb, gb)
                        if iou > best_iou:
                            best_iou, best_j = iou, j
                    if best_iou >= iou_thresh and best_j not in matched_gt:
                        tp += 1; matched_gt.add(best_j)
                    else:
                        fp += 1
                fn += len(gt_boxes) - len(matched_gt)

    avg_loss  = total_loss / max(len(dataloader), 1)
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2*precision*recall / max(precision+recall, 1e-6)
    return avg_loss, precision, recall, f1


# ─────────────────────────────────────────────────────────────────
# 5. TRAINING LOOP
# ─────────────────────────────────────────────────────────────────
def train_model(train_ds, val_ds, hparams, device, verbose=True):
    """
    hparams = [lr, batch_size, epochs, momentum, weight_decay]
    Returns val_loss of best epoch (used as PSO fitness).
    """
    lr, bs, epochs, momentum, wd = hparams
    bs     = max(1, int(round(bs)))
    epochs = max(1, int(round(epochs)))

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=bs, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)

    model     = YOLODebrisDetector(CFG["NUM_CLASSES"], CFG["IMG_SIZE"]).to(device)
    criterion = YOLOLoss(CFG["NUM_CLASSES"], CFG["IMG_SIZE"]).to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float('inf')
    best_state    = None
    history       = {"train_loss": [], "val_loss": [], "val_f1": []}

    for ep in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        for imgs, targets in train_loader:
            imgs_t = torch.stack(imgs).to(device)
            optimizer.zero_grad()
            preds = model(imgs_t)
            loss  = criterion(preds, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()

        train_loss = running_loss / max(len(train_loader), 1)
        val_loss, val_prec, val_rec, val_f1 = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = copy.deepcopy(model.state_dict())

        if verbose:
            print(f"  Epoch [{ep:3d}/{epochs}] | train_loss={train_loss:.4f} | "
                  f"val_loss={val_loss:.4f} | P={val_prec:.3f} R={val_rec:.3f} F1={val_f1:.3f}")

    model.load_state_dict(best_state)
    return model, best_val_loss, history


# ─────────────────────────────────────────────────────────────────
# 6. PSO OPTIMISER
# ─────────────────────────────────────────────────────────────────
class Particle:
    def __init__(self, lb, ub):
        self.lb  = np.array(lb, dtype=float)
        self.ub  = np.array(ub, dtype=float)
        dim      = len(lb)
        self.pos = self.lb + np.random.rand(dim) * (self.ub - self.lb)
        self.vel = np.random.uniform(-1, 1, dim) * (self.ub - self.lb) * 0.1
        self.best_pos  = self.pos.copy()
        self.best_cost = float('inf')

    def clip(self):
        self.pos = np.clip(self.pos, self.lb, self.ub)


def pso_optimize(train_ds, val_ds, cfg, device):
    """Run PSO to find best hyperparameters. Returns best_hparams, pso_history."""
    lb, ub = cfg["LB"], cfg["UB"]
    particles  = [Particle(lb, ub) for _ in range(cfg["N_PARTICLES"])]
    gbest_pos  = None
    gbest_cost = float('inf')
    pso_hist   = []

    print("\n" + "="*60)
    print("  PSO HYPERPARAMETER OPTIMIZATION")
    print("="*60)

    for iteration in range(1, cfg["N_ITER"]+1):
        t0 = time.time()
        print(f"\n[PSO Iter {iteration}/{cfg['N_ITER']}]")
        iter_best = float('inf')

        for pi, p in enumerate(particles):
            hparams = p.pos.tolist()
            lr, bs, epochs, momentum, wd = hparams
            print(f"  Particle {pi+1:02d}: lr={lr:.5f} bs={int(bs):2d} "
                  f"ep={int(epochs):2d} mom={momentum:.3f} wd={wd:.6f}", end=" → ")
            _, val_loss, _ = train_model(train_ds, val_ds, hparams, device, verbose=False)
            cost = val_loss
            print(f"val_loss={cost:.4f}")

            # Update personal best
            if cost < p.best_cost:
                p.best_cost = cost
                p.best_pos  = p.pos.copy()

            # Update global best
            if cost < gbest_cost:
                gbest_cost = cost
                gbest_pos  = p.pos.copy()
            iter_best = min(iter_best, cost)

        # Update velocities & positions
        for p in particles:
            r1, r2 = np.random.rand(len(lb)), np.random.rand(len(lb))
            p.vel = (cfg["W"]  * p.vel
                   + cfg["C1"] * r1 * (p.best_pos - p.pos)
                   + cfg["C2"] * r2 * (gbest_pos  - p.pos))
            p.pos += p.vel
            p.clip()

        pso_hist.append(gbest_cost)
        elapsed = time.time() - t0
        print(f"  ✓ Iter best={iter_best:.4f} | Global best={gbest_cost:.4f} | {elapsed:.1f}s")

    print(f"\n[PSO] Finished. Best val_loss={gbest_cost:.4f}")
    print(f"[PSO] Best hparams: lr={gbest_pos[0]:.5f} bs={int(gbest_pos[1])} "
          f"ep={int(gbest_pos[2])} mom={gbest_pos[3]:.3f} wd={gbest_pos[4]:.6f}")
    return gbest_pos.tolist(), pso_hist


# ─────────────────────────────────────────────────────────────────
# 7. VISUALISATION HELPERS
# ─────────────────────────────────────────────────────────────────
def plot_training_curves(baseline_hist, optimised_hist, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Space Debris Detection – Training Curves", fontsize=14, fontweight='bold')

    for ax, key, title in zip(axes,
                               ["val_loss", "val_f1"],
                               ["Validation Loss", "Validation F1-Score"]):
        ax.plot(baseline_hist[key],  label="Baseline",   linewidth=2)
        ax.plot(optimised_hist[key], label="PSO-Tuned",  linewidth=2, linestyle='--')
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved training curves → {save_path}")


def plot_pso_convergence(pso_hist, save_path):
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(pso_hist)+1), pso_hist, marker='o', linewidth=2, color='steelblue')
    plt.title("PSO Convergence – Global Best Val Loss", fontsize=13, fontweight='bold')
    plt.xlabel("PSO Iteration"); plt.ylabel("Best Validation Loss")
    plt.grid(True, alpha=0.4); plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved PSO convergence → {save_path}")


def visualise_detections(model, dataset, device, n=6, save_path=None):
    """Draw predicted bounding boxes on sample images."""
    model.eval()
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    fig.suptitle("Space Debris Detection – Sample Predictions", fontsize=13, fontweight='bold')

    indices = random.sample(range(len(dataset)), min(n, len(dataset)))
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    for ax, idx in zip(axes, indices):
        img_tensor, target = dataset[idx]
        with torch.no_grad():
            preds = model(img_tensor.unsqueeze(0).to(device))

        # De-normalise image
        img_np = img_tensor.permute(1,2,0).numpy()
        img_np = np.clip(img_np * std + mean, 0, 1)
        ax.imshow(img_np)

        # Draw GT boxes in green
        for box in target["boxes"].numpy():
            x1,y1,x2,y2 = box
            rect = patches.Rectangle((x1,y1), x2-x1, y2-y1,
                                      linewidth=2, edgecolor='lime', facecolor='none')
            ax.add_patch(rect)

        # Draw predicted boxes in red (simplified: top objectness cells)
        pred_large = preds[0][0]
        H = pred_large.shape[2]; stride = CFG["IMG_SIZE"] // H
        obj_map = torch.sigmoid(pred_large.view(3, 5+CFG["NUM_CLASSES"], H, -1)[0, 4]).cpu().numpy()
        ys, xs  = np.where(obj_map > 0.35)
        for y, x in zip(ys, xs):
            cx = (x+0.5)*stride; cy = (y+0.5)*stride; hw = stride
            rect = patches.Rectangle((cx-hw, cy-hw), hw*2, hw*2,
                                      linewidth=1.5, edgecolor='red', facecolor='none',
                                      linestyle='--')
            ax.add_patch(rect)

        ax.set_title(f"ID {target['image_id'].item()} | GT:{len(target['boxes'])} boxes",
                     fontsize=9)
        ax.axis('off')

    # Legend
    from matplotlib.lines import Line2D
    legend = [Line2D([0],[0],color='lime',lw=2,label='Ground Truth'),
              Line2D([0],[0],color='red', lw=2,linestyle='--',label='Predicted')]
    fig.legend(handles=legend, loc='lower center', ncol=2, fontsize=10)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[Plot] Saved detections → {save_path}")
    else:
        plt.show()


# ─────────────────────────────────────────────────────────────────
# 8. FULL PIPELINE
# ─────────────────────────────────────────────────────────────────
def main():
    print("="*60)
    print("  SPACE DEBRIS DETECTION  |  YOLOv5 + PSO")
    print(f"  Device : {CFG['DEVICE']}")
    print("="*60)

    device = torch.device(CFG["DEVICE"])

    # ── Build datasets ──────────────────────────────────────────
    train_ds, val_ds, test_ds, *_ = build_dataloaders(CFG)

    # ── Step 1: Baseline training ───────────────────────────────
    print("\n" + "─"*60)
    print("  STEP 1 — BASELINE TRAINING (default hyperparams)")
    print("─"*60)
    baseline_hparams = [
        CFG["BASELINE_LR"],
        CFG["BASELINE_BS"],
        CFG["BASELINE_EPOCHS"],
        CFG["BASELINE_MOMENTUM"],
        CFG["BASELINE_WD"],
    ]
    baseline_model, baseline_val_loss, baseline_hist = train_model(
        train_ds, val_ds, baseline_hparams, device, verbose=True
    )
    torch.save(baseline_model.state_dict(),
               os.path.join(CFG["OUTPUT_DIR"], "baseline_model.pth"))
    print(f"\n[Baseline] Best val_loss = {baseline_val_loss:.4f}")

    # ── Step 2: PSO optimisation ────────────────────────────────
    print("\n" + "─"*60)
    print("  STEP 2 — PSO HYPERPARAMETER OPTIMISATION")
    print("─"*60)
    best_hparams, pso_hist = pso_optimize(train_ds, val_ds, CFG, device)

    # ── Step 3: Train with optimised hparams ────────────────────
    print("\n" + "─"*60)
    print("  STEP 3 — TRAINING WITH PSO-OPTIMISED HYPERPARAMS")
    print("─"*60)
    optimised_model, opt_val_loss, opt_hist = train_model(
        train_ds, val_ds, best_hparams, device, verbose=True
    )
    torch.save(optimised_model.state_dict(),
               os.path.join(CFG["OUTPUT_DIR"], "optimised_model.pth"))
    print(f"\n[Optimised] Best val_loss = {opt_val_loss:.4f}")

    # ── Step 4: Final evaluation on test set ────────────────────
    print("\n" + "─"*60)
    print("  STEP 4 — TEST SET EVALUATION")
    print("─"*60)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False,
                             collate_fn=collate_fn, num_workers=0)
    criterion   = YOLOLoss(CFG["NUM_CLASSES"], CFG["IMG_SIZE"]).to(device)

    base_test_loss, base_prec, base_rec, base_f1 = evaluate(
        baseline_model, test_loader, criterion, device)
    opt_test_loss, opt_prec, opt_rec, opt_f1 = evaluate(
        optimised_model, test_loader, criterion, device)

    print("\n┌─────────────────────────────────────────────────────┐")
    print("│              FINAL RESULTS COMPARISON               │")
    print("├──────────────┬──────────────────┬───────────────────┤")
    print("│   Metric     │   Baseline       │   PSO-Optimised   │")
    print("├──────────────┼──────────────────┼───────────────────┤")
    print(f"│  Test Loss   │   {base_test_loss:8.4f}     │   {opt_test_loss:8.4f}        │")
    print(f"│  Precision   │   {base_prec:8.4f}     │   {opt_prec:8.4f}        │")
    print(f"│  Recall      │   {base_rec:8.4f}     │   {opt_rec:8.4f}        │")
    print(f"│  F1-Score    │   {base_f1:8.4f}     │   {opt_f1:8.4f}        │")
    print("└──────────────┴──────────────────┴───────────────────┘")

    improvement = ((base_f1 - opt_f1) / max(base_f1, 1e-6)) * -100
    print(f"\n  F1 improvement from PSO: {improvement:+.1f}%")

    # ── Step 5: Save plots ──────────────────────────────────────
    plot_training_curves(baseline_hist, opt_hist,
                         os.path.join(CFG["OUTPUT_DIR"], "training_curves.png"))
    plot_pso_convergence(pso_hist,
                         os.path.join(CFG["OUTPUT_DIR"], "pso_convergence.png"))
    visualise_detections(optimised_model, test_ds, device, n=6,
                         save_path=os.path.join(CFG["OUTPUT_DIR"], "detections.png"))

    # ── Step 6: Save results summary ────────────────────────────
    results = {
        "baseline": {
            "lr": CFG["BASELINE_LR"], "batch_size": CFG["BASELINE_BS"],
            "epochs": CFG["BASELINE_EPOCHS"], "test_loss": base_test_loss,
            "precision": base_prec, "recall": base_rec, "f1": base_f1,
        },
        "pso_optimised": {
            "lr": best_hparams[0], "batch_size": int(best_hparams[1]),
            "epochs": int(best_hparams[2]), "momentum": best_hparams[3],
            "weight_decay": best_hparams[4], "test_loss": opt_test_loss,
            "precision": opt_prec, "recall": opt_rec, "f1": opt_f1,
        },
        "pso_convergence": pso_hist,
    }
    import json
    with open(os.path.join(CFG["OUTPUT_DIR"], "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Summary] Results saved → {CFG['OUTPUT_DIR']}/results.json")
    print("\n✓ Pipeline complete!")


# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()