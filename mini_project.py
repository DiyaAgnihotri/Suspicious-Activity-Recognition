#!/usr/bin/env python
# coding: utf-8

# In[4]:


# train_stage2_enhanced.py
# =============================================================================
# FIX FOR OPENMP ERROR (Windows)
# =============================================================================
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'

import sys
sys.path.append(r'D:\anamoly')

# =============================================================================
# IMPORTS
# =============================================================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import random
from collections import Counter

# make sure supervised_anomaly is in your PYTHONPATH (you had this earlier)
from supervised_anomaly import CLASS_NAMES, CLASS_MAPPING, SEVERITY_MAPPING
print("✓ Imported supervised_anomaly")
print("Classes →", CLASS_NAMES)

torch.set_num_threads(4)

# =============================================================================
# IMPROVED ARCHITECTURE WITH BETTER CAPACITY
# =============================================================================
import torch.nn.functional as F
from torchvision import models

# -----------------------------
# Enhanced Motion Encoder
# -----------------------------
class MotionEncoder(nn.Module):
    def __init__(self, motion_dim=30, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(motion_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )

    def forward(self, motion_features):
        # motion_features: [B, S, D]
        B, S, D = motion_features.shape
        x = motion_features.reshape(B * S, D)
        x = self.net(x)
        return x.view(B, S, -1)

# -----------------------------
# Cross-Modal Fusion
# -----------------------------
class CrossModalFusion(nn.Module):
    def __init__(self, spatial_dim=512, motion_dim=128):
        super().__init__()
        self.spatial_proj = nn.Linear(spatial_dim, 256)
        self.motion_proj = nn.Linear(motion_dim, 256)
        self.fusion = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, spatial_dim)
        )
        self.gate = nn.Sequential(
            nn.Linear(spatial_dim * 2, spatial_dim),
            nn.Sigmoid()
        )

    def forward(self, spatial_feat, motion_feat):
        # spatial_feat: [B, S, spatial_dim]
        # motion_feat: [B, S, motion_dim]
        sp = self.spatial_proj(spatial_feat)
        mo = self.motion_proj(motion_feat)

        fused = torch.cat([sp, mo], dim=-1)  # [B,S,512]
        fused = self.fusion(fused)           # [B,S,spatial_dim]

        gate_input = torch.cat([spatial_feat, fused], dim=-1)  # [B,S,2*spatial_dim]
        gate = self.gate(gate_input)                          # [B,S,spatial_dim]

        return spatial_feat * gate + fused * (1 - gate)       # [B,S,spatial_dim]

# -----------------------------
# Temporal Attention (lightweight alternative to RNN)
# -----------------------------
class TemporalAttention(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        # x: [B, S, D]
        weights = self.attention(x)  # [B, S, 1]
        weights = F.softmax(weights, dim=1)
        attended = (x * weights).sum(dim=1)  # [B, D]
        return attended

# -----------------------------
# Enhanced Main Model
# -----------------------------
class ImprovedClassifier(nn.Module):
    def __init__(self, num_classes=7, seq_len=8, dropout=0.4):
        super().__init__()

        # ResNet18 - good balance of speed and accuracy
        resnet = models.resnet18(pretrained=True)
        # remove final pooling and fc; keep up to layer4
        self.spatial_encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)
        spatial_dim = 512

        # Freeze early layers only
        for i, child in enumerate(self.spatial_encoder.children()):
            if i < 6:  # Freeze first 6 layers (adjust if needed)
                for param in child.parameters():
                    param.requires_grad = False

        self.motion_encoder = MotionEncoder(hidden_dim=128)
        self.fusion = CrossModalFusion(spatial_dim=spatial_dim, motion_dim=128)
        self.temporal_attention = TemporalAttention(dim=spatial_dim)

        # Enhanced classifier with residual connections
        self.classifier = nn.Sequential(
            nn.Linear(spatial_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

        self.severity_head = nn.Sequential(
            nn.Linear(spatial_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3)
        )

        self.confidence_head = nn.Sequential(
            nn.Linear(spatial_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, frames, motion_features):
        # frames: [B, S, C, H, W] , motion_features: [B, S, D]
        B, S, C, H, W = frames.shape

        # Spatial features
        x = frames.view(B * S, C, H, W)
        spatial = self.spatial_encoder(x)                        # [B*S, 512, h, w]
        spatial = self.spatial_pool(spatial).view(B, S, -1)     # [B, S, 512]

        # Motion features
        motion = self.motion_encoder(motion_features)           # [B, S, 128]

        # Fusion
        fused = self.fusion(spatial, motion)                   # [B, S, 512]

        # Temporal aggregation
        pooled = self.temporal_attention(fused)                # [B, 512]

        return {
            "logits": self.classifier(pooled),
            "severity": self.severity_head(pooled),
            "confidence": self.confidence_head(pooled)
        }

# =============================================================================
# ENHANCED DATASET WITH BETTER AUGMENTATION
# =============================================================================
class EnhancedDataset(Dataset):
    def __init__(self, data_list, seq_len=8, augment=False):
        self.data_list = data_list
        self.seq_len = seq_len
        self.augment = augment

        if augment:
            self.transform = T.Compose([
                T.Resize((256, 256)),
                T.RandomCrop((224, 224)),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
                T.RandomGrayscale(p=0.1),
                T.ToTensor(),
                T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
            ])
        else:
            self.transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
            ])

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]

        # Load frames (use first seq_len frames or sample)
        frames = []
        paths = item["frames"][:self.seq_len]
        for p in paths:
            try:
                img = Image.open(p).convert("RGB")
                frames.append(self.transform(img))
            except Exception:
                frames.append(torch.zeros(3, 224, 224))

        # pad if too short
        while len(frames) < self.seq_len:
            frames.append(frames[-1])
        frames = torch.stack(frames)  # [S, C, H, W]

        # Load motion (per-frame 30d -> ensure shape [S, D])
        motion = np.array(item.get("motion_features", []), dtype=np.float32)
        if motion.ndim == 1:
            motion = np.tile(motion, (self.seq_len, 1))
        if len(motion) < self.seq_len:
            pad = np.zeros((self.seq_len - len(motion), motion.shape[1]))
            motion = np.vstack([motion, pad])
        motion = motion[:self.seq_len]

        # Normalize motion features per-sample
        if motion.std() > 1e-6:
            motion = (motion - motion.mean()) / (motion.std() + 1e-6)
        motion = torch.tensor(motion, dtype=torch.float32)  # [S, D]

        return {
            "frames": frames,                      # [S, C, H, W]
            "motion_features": motion,             # [S, D]
            "label": torch.tensor(item["label"], dtype=torch.long),
            "severity": torch.tensor(item["severity"], dtype=torch.long)
        }

# =============================================================================
# IMPROVED LOSS WITH CLASS WEIGHTING
# =============================================================================
class WeightedMultiTaskLoss(nn.Module):
    def __init__(self, class_weights=None, alpha=1.0, beta=0.4, gamma=0.2):
        super().__init__()
        # label_smoothing used for classification stability
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
        self.ce_sev = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.mse = nn.MSELoss()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma

    def forward(self, outputs, targets):
        class_loss = self.ce(outputs["logits"], targets["label"])
        sev_loss = self.ce_sev(outputs["severity"], targets["severity"])

        probs = torch.softmax(outputs["logits"], dim=1)
        target_conf = torch.max(probs, dim=1)[0].detach()  # [B]
        conf_loss = self.mse(outputs["confidence"].squeeze(), target_conf)

        total = self.alpha * class_loss + self.beta * sev_loss + self.gamma * conf_loss
        return total, {
            "total": total.item(),
            "class": class_loss.item(),
            "severity": sev_loss.item(),
            "confidence": conf_loss.item()
        }

# =============================================================================
# TRAINING / VALIDATION
# =============================================================================
def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"[TRAIN] Epoch {epoch+1}")
    for batch in pbar:
        frames = batch["frames"].to(device)                # [B, S, C, H, W] after collate
        motion = batch["motion_features"].to(device)       # [B, S, D]
        labels = batch["label"].to(device)
        severity = batch["severity"].to(device)

        optimizer.zero_grad()

        outputs = model(frames, motion)
        loss, ld = criterion(outputs, {"label": labels, "severity": severity})

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += ld["total"]
        _, pred = outputs["logits"].max(1)
        total += labels.size(0)
        correct += (pred == labels).sum().item()

        pbar.set_postfix(loss=f"{ld['total']:.3f}", acc=f"{100*correct/total:.1f}%")

    return {"loss": total_loss / len(loader), "accuracy": 100 * correct / total}

def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        pbar = tqdm(loader, desc="[VAL]")
        for batch in pbar:
            frames = batch["frames"].to(device)
            motion = batch["motion_features"].to(device)
            labels = batch["label"].to(device)
            severity = batch["severity"].to(device)

            outputs = model(frames, motion)
            loss, ld = criterion(outputs, {"label": labels, "severity": severity})

            total_loss += ld["total"]
            _, pred = outputs["logits"].max(1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix(acc=f"{100*correct/total:.1f}%")

    # Per-class accuracy
    per_class_acc = {}
    if len(all_labels) > 0:
        for cls in sorted(set(all_labels)):
            mask = np.array(all_labels) == cls
            if mask.sum() > 0:
                per_class_acc[cls] = 100 * (np.array(all_preds)[mask] == cls).sum() / mask.sum()

    return {
        "loss": total_loss / len(loader),
        "accuracy": 100 * correct / total if total > 0 else 0.0,
        "per_class_acc": per_class_acc
    }

# =============================================================================
# MAIN TRAIN FUNCTION
# =============================================================================
def train_stage2():
    print("="*70)
    print("ENHANCED CPU TRAINING FOR 95%+ ACCURACY")
    print("="*70)

    CONFIG = {
        "data_json": r"D:\anamoly\dataset\ucf_clips.json",
        "save_dir": r"D:\anamoly\trained_models\stage2_enhanced",
        "num_epochs": 40,
        "batch_size": 12,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "num_workers": 0,
        "device": "cpu",   # change to 'cuda' if GPU is available
        "seq_len": 8,
        "num_classes": 7,
        "patience": 10
    }

    for k, v in CONFIG.items():
        print(f"{k:15} = {v}")

    # --------------------------
    # LOAD DATA
    # --------------------------
    data_json = Path(CONFIG["data_json"])
    splits_dir = data_json.parent / "splits"
    train_json = splits_dir / "train.json"
    val_json = splits_dir / "val.json"

    if not data_json.exists():
        raise FileNotFoundError(f"Data JSON not found: {data_json}")
    if not train_json.exists() or not val_json.exists():
        raise FileNotFoundError(f"Split JSONs not found: {train_json} or {val_json}")

    train = json.load(open(train_json))
    val = json.load(open(val_json))

    print(f"\nTrain={len(train)}, Val={len(val)}")

    # Calculate class weights for imbalanced data
    train_labels = [item["label"] for item in train]
    class_counts = Counter(train_labels)
    total_samples = len(train_labels)
    # avoid division by zero
    class_weights = torch.FloatTensor([
        total_samples / ( (class_counts[i] if i in class_counts else 1) * len(class_counts) )
        for i in range(CONFIG["num_classes"])
    ])
    print(f"\nClass weights: {class_weights.numpy()}")

    train_ds = EnhancedDataset(train, CONFIG["seq_len"], augment=True)
    val_ds = EnhancedDataset(val, CONFIG["seq_len"], augment=False)

    # collate: need to stack frames along batch dimension properly
    def collate_fn(batch):
        # each item: dict with frames [S,C,H,W], motion [S,D], label, severity
        frames = torch.stack([b["frames"] for b in batch], dim=0)           # [B,S,C,H,W]
        motions = torch.stack([b["motion_features"] for b in batch], dim=0) # [B,S,D]
        labels = torch.stack([b["label"] for b in batch], dim=0)
        sevs = torch.stack([b["severity"] for b in batch], dim=0)
        return {"frames": frames, "motion_features": motions, "label": labels, "severity": sevs}

    train_loader = DataLoader(
        train_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        collate_fn=collate_fn,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        collate_fn=collate_fn,
        pin_memory=False
    )

    print(f"Batches per epoch: Train={len(train_loader)}, Val={len(val_loader)}")

    # --------------------------
    # MODEL + OPTIM
    # --------------------------
    device = torch.device(CONFIG["device"])
    model = ImprovedClassifier(CONFIG["num_classes"]).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {trainable:,}")

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"]
    )

    # Warmup + cosine schedule
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6
    )

    criterion = WeightedMultiTaskLoss(class_weights=class_weights.to(device))

    # --------------------------
    # TRAIN LOOP
    # --------------------------
    save_dir = Path(CONFIG["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    patience_counter = 0
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print("\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70 + "\n")

    for epoch in range(CONFIG["num_epochs"]):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{CONFIG['num_epochs']} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        print(f"{'='*70}")

        train_m = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_m = validate(model, val_loader, criterion, device)
        scheduler.step()

        hist["train_loss"].append(train_m["loss"])
        hist["train_acc"].append(train_m["accuracy"])
        hist["val_loss"].append(val_m["loss"])
        hist["val_acc"].append(val_m["accuracy"])

        print(f"\n📊 Train: Loss={train_m['loss']:.4f}, Acc={train_m['accuracy']:.2f}%")
        print(f"📊 Val  : Loss={val_m['loss']:.4f}, Acc={val_m['accuracy']:.2f}%")

        # Print per-class accuracy
        print("\nPer-class accuracy:")
        for cls, acc in val_m["per_class_acc"].items():
            class_name = CLASS_NAMES.get(cls, f"Class_{cls}")
            print(f"  {class_name:15}: {acc:.1f}%")

        if val_m["accuracy"] > best_acc:
            best_acc = val_m["accuracy"]
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': best_acc,
            }, save_dir / "best_model.pth")
            print(f"✅ NEW BEST MODEL! Accuracy: {best_acc:.2f}%")
        else:
            patience_counter += 1
            print(f"⏳ Patience: {patience_counter}/{CONFIG['patience']}")

        # Early stopping
        if patience_counter >= CONFIG['patience']:
            print(f"\n⚠️ Early stopping triggered at epoch {epoch+1}")
            break

        # Target reached
        if val_m["accuracy"] >= 95.0:
            print(f"\n🎯 Target accuracy (95%) reached!")
            break

    # --------------------------
    # PLOT CURVES
    # --------------------------
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(hist["train_loss"], label='Train', marker='o', markersize=4)
    plt.plot(hist["val_loss"], label='Val', marker='o', markersize=4)
    plt.title("Loss", fontsize=14, fontweight='bold')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(hist["train_acc"], label='Train', marker='o', markersize=4)
    plt.plot(hist["val_acc"], label='Val', marker='o', markersize=4)
    plt.axhline(y=95, color='r', linestyle='--', linewidth=2, label='Target 95%')
    plt.title("Accuracy", fontsize=14, fontweight='bold')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "training_curves.png", dpi=150, bbox_inches='tight')
    print(f"\n📈 Training curves saved to: {save_dir/'training_curves.png'}")
    plt.show()

    print(f"\n{'='*70}")
    print(f"✅ TRAINING COMPLETE!")
    print(f"🏆 Best Validation Accuracy: {best_acc:.2f}%")
    print(f"💾 Model saved to: {save_dir/'best_model.pth'}")
    print(f"{'='*70}\n")

    return model, hist

# =============================================================================
# RUN
# =============================================================================
if __name__ == "__main__":
    import time
    start = time.time()
    train_stage2()
    elapsed = time.time() - start
    print(f"\n⏱️  Total training time: {elapsed/60:.1f} minutes ({elapsed/3600:.2f} hours)")


# In[ ]:





# In[ ]:





# In[8]:


# ======================= finetune_stage2_fixed.py ===========================
import os, json, random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as T
from torchvision import models


# ============================================================================
# CONFIG
# ============================================================================
CHECKPOINT_PATH = r"D:\anamoly\trained_models\stage2_enhanced\best_model.pth"
SPLITS_DIR = Path(r"D:\anamoly\dataset\splits")
SAVE_DIR = Path(r"D:\anamoly\trained_models\stage2_enhanced")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FINETUNE_EPOCHS = 10
BATCH_SIZE = 8
LR = 5e-5
WEIGHT_DECAY = 1e-6
PATIENCE = 5
SEQ_LEN = 8
NUM_CLASSES = 7
OVERSAMPLE_FACTOR = 4
MOTION_NOISE_STD = 0.02


# ============================================================================
# SEED
# ============================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed(42)


# ============================================================================
# SAFE DATASET (never crashes)
# ============================================================================
class EnhancedDatasetShort(Dataset):
    def __init__(self, data_list, seq_len=8, augment=False):
        self.data_list = data_list
        self.seq_len = seq_len
        self.augment = augment

        self.transform = T.Compose([
            T.Resize((224,224)),
            T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

        self.dummy_frame = torch.zeros(3,224,224)

    def safe_load(self, path):
        try:
            img = Image.open(path).convert("RGB")
            return self.transform(img)
        except:
            return self.dummy_frame.clone()

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]

        frame_paths = item.get("frames", [])
        frames = [self.safe_load(p) for p in frame_paths[:self.seq_len]]

        if len(frames) == 0:
            frames = [self.dummy_frame.clone() for _ in range(self.seq_len)]

        while len(frames) < self.seq_len:
            frames.append(frames[-1].clone())

        frames = torch.stack(frames)

        # motion
        motion = np.array(item.get("motion_features", []), dtype=np.float32)

        if motion.ndim == 1:
            motion = np.tile(motion, (self.seq_len, 1))

        if len(motion) < self.seq_len:
            pad = np.zeros((self.seq_len - len(motion), motion.shape[1]))
            motion = np.vstack([motion, pad])

        motion = motion[:self.seq_len]

        if motion.std() > 1e-6:
            motion = (motion - motion.mean()) / (motion.std() + 1e-6)

        if self.augment:
            motion += np.random.normal(0, MOTION_NOISE_STD, motion.shape)

        motion = torch.tensor(motion, dtype=torch.float32)

        return {
            "frames": frames,
            "motion_features": motion,
            "label": torch.tensor(item["label"]),
            "severity": torch.tensor(item["severity"])
        }


# ============================================================================
# MODEL — EXACT SAME ARCHITECTURE AS TRAINED MODEL
# ============================================================================
class MotionEncoder(nn.Module):
    def __init__(self, motion_dim=30, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(motion_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )

    def forward(self, mf):
        B,S,D = mf.shape
        x = mf.view(B*S, D)
        x = self.net(x)
        return x.view(B, S, -1)


class CrossModalFusion(nn.Module):
    def __init__(self, spatial_dim=512, motion_dim=128):
        super().__init__()
        self.spatial_proj = nn.Linear(spatial_dim, 256)
        self.motion_proj = nn.Linear(motion_dim, 256)
        self.fusion = nn.Sequential(
            nn.Linear(512,256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, spatial_dim)
        )
        self.gate = nn.Sequential(
            nn.Linear(spatial_dim*2, spatial_dim),
            nn.Sigmoid()
        )

    def forward(self, sp, mo):
        sp2 = self.spatial_proj(sp)
        mo2 = self.motion_proj(mo)
        fused = self.fusion(torch.cat([sp2,mo2], dim=-1))
        gate  = self.gate(torch.cat([sp, fused], dim=-1))
        return sp * gate + fused * (1 - gate)


class TemporalAttention(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim,128),
            nn.Tanh(),
            nn.Linear(128,1)
        )

    def forward(self, x):
        w = F.softmax(self.attention(x), dim=1)
        return (x * w).sum(dim=1)


class ImprovedClassifierSmall(nn.Module):
    def __init__(self, num_classes=7, dropout=0.4):
        super().__init__()
        resnet = models.resnet18(pretrained=True)
        self.spatial_encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)

        # freeze early layers
        for i, child in enumerate(self.spatial_encoder.children()):
            if i < 6:
                for p in child.parameters(): p.requires_grad = False

        spatial_dim = 512

        self.motion_encoder = MotionEncoder(hidden_dim=128)
        self.fusion = CrossModalFusion(spatial_dim, 128)
        self.temporal_attention = TemporalAttention(dim=spatial_dim)

        # EXACT NAMES AS ORIGINAL MODEL
        self.classifier = nn.Sequential(
            nn.Linear(spatial_dim,512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512,256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256,num_classes)
        )

        self.severity_head = nn.Sequential(
            nn.Linear(spatial_dim,128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128,3)
        )

        self.confidence_head = nn.Sequential(
            nn.Linear(spatial_dim,64),
            nn.ReLU(),
            nn.Linear(64,1),
            nn.Sigmoid()
        )

    def forward(self, frames, motion):
        B,S,C,H,W = frames.shape
        x = frames.view(B*S, C, H, W)
        sp = self.spatial_pool(self.spatial_encoder(x)).view(B,S,512)

        mo = self.motion_encoder(motion)
        fused = self.fusion(sp, mo)
        pooled = self.temporal_attention(fused)

        return {
            "logits": self.classifier(pooled),
            "severity": self.severity_head(pooled),
            "confidence": self.confidence_head(pooled)
        }


# ============================================================================
# FOCAL LOSS
# ============================================================================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, input, target):
        ce = F.cross_entropy(input, target, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1-pt)**self.gamma) * ce
        return loss.mean()


# ============================================================================
# COLLATE
# ============================================================================
def collate_fn(batch):
    return {
        "frames": torch.stack([b["frames"] for b in batch]),
        "motion_features": torch.stack([b["motion_features"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "severity": torch.stack([b["severity"] for b in batch])
    }


# ============================================================================
# LOAD DATA
# ============================================================================
train_list = json.load(open(SPLITS_DIR/"train.json"))
val_list = json.load(open(SPLITS_DIR/"val.json"))

print("Train samples:", len(train_list), " | Val samples:", len(val_list))

labels = [x["label"] for x in train_list]
counts = Counter(labels)
median_count = np.median(list(counts.values()))

base_weights = torch.tensor(
    [(len(labels)/(counts[i] if counts[i]>0 else 1)) for i in range(NUM_CLASSES)],
    dtype=torch.float32
).to(DEVICE)

sample_weights = [
    base_weights[item["label"]] * (OVERSAMPLE_FACTOR if counts[item["label"]] < median_count else 1)
    for item in train_list
]

sampler = WeightedRandomSampler(weights=torch.DoubleTensor(sample_weights),
                                num_samples=len(sample_weights),
                                replacement=True)

train_ds = EnhancedDatasetShort(train_list, augment=True)
val_ds = EnhancedDatasetShort(val_list, augment=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          sampler=sampler, collate_fn=collate_fn)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE,
                        shuffle=False, collate_fn=collate_fn)


# ============================================================================
# LOAD MODEL
# ============================================================================
model = ImprovedClassifierSmall(num_classes=NUM_CLASSES).to(DEVICE)
ck = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
model.load_state_dict(ck["model_state_dict"])
print("Loaded model:", CHECKPOINT_PATH)


# ============================================================================
# OPTIMIZER
# ============================================================================
focal = FocalLoss(gamma=2.0, weight=base_weights)
mse = nn.MSELoss()

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR, weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2, verbose=True
)


# ============================================================================
# TRAINING LOOP
# ============================================================================
best_val = 0
patience_counter = 0

for epoch in range(FINETUNE_EPOCHS):
    print(f"\n========== Finetune Epoch {epoch+1}/{FINETUNE_EPOCHS} ==========")

    model.train()
    train_correct = 0
    train_total = 0
    train_loss = 0

    pbar = tqdm(train_loader, desc="TRAIN")
    for batch in pbar:
        frames = batch["frames"].to(DEVICE)
        motion = batch["motion_features"].to(DEVICE)
        labels = batch["label"].to(DEVICE)
        sevs = batch["severity"].to(DEVICE)

        optimizer.zero_grad()
        out = model(frames, motion)

        main = focal(out["logits"], labels)
        sev_loss = F.cross_entropy(out["severity"], sevs)

        probs = F.softmax(out["logits"], dim=1)
        targ_conf = probs.max(1)[0].detach()
        conf_loss = mse(out["confidence"].squeeze(), targ_conf)

        loss = main + 0.4*sev_loss + 0.2*conf_loss
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        preds = out["logits"].argmax(1)
        train_total += labels.size(0)
        train_correct += (preds == labels).sum().item()

        pbar.set_postfix(
            acc=100*train_correct/train_total,
            loss=train_loss/(train_total/BATCH_SIZE)
        )

    # ------------------ VALIDATION ------------------
    model.eval()
    val_total = 0
    val_correct = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="VAL")
        for batch in pbar:
            frames = batch["frames"].to(DEVICE)
            motion = batch["motion_features"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            out = model(frames, motion)
            preds = out["logits"].argmax(1)

            val_total += labels.size(0)
            val_correct += (preds == labels).sum().item()

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            pbar.set_postfix(acc=100*val_correct/val_total)

    val_acc = 100 * val_correct / val_total
    print(f"Epoch {epoch+1} | Val Acc = {val_acc:.2f}%")

    # scheduler
    scheduler.step(val_acc)

    if val_acc > best_val:
        best_val = val_acc
        patience_counter = 0
        torch.save({"model_state_dict": model.state_dict(), "val_acc": best_val},
                   SAVE_DIR/"best_finetuned.pth")
        print("*** Saved new BEST model!")
    else:
        patience_counter += 1
        print(f"Patience {patience_counter}/{PATIENCE}")

    if patience_counter >= PATIENCE:
        print("EARLY STOPPING triggered.")
        break


# ============================================================================
# FINAL REPORT
# ============================================================================
from sklearn.metrics import classification_report

print("\n================ FINAL REPORT ================")
print("Best finetuned val accuracy:", best_val)
print(classification_report(all_labels, all_preds, digits=4))
print("Saved model:", SAVE_DIR/"best_finetuned.pth")


# In[2]:


# ================================================================
#   COMPLETE TESTING + GRAD-CAM + MOTION-BBOX VIDEO EXPLAINER
#   Works with your finetuned: ImprovedClassifierSmall
#   Output: Explained video + .clips.json metadata
# ================================================================

import os, json, time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import torchvision.transforms as T

# -------------------------------------------------------------
# USER PATHS  (EDIT IF NEEDED)
# -------------------------------------------------------------
MODEL_PATH   = r"D:\anamoly\trained_models\stage2_enhanced\best_finetuned.pth"
INPUT_VIDEO  = r"D:\anamoly\ucf-crime\RoadAccidents\RoadAccidents046_x264.mp4"
OUTPUT_VIDEO = r"D:\anamoly\videos\mini_project_explained.mp4"

SEQ_LEN = 8
STRIDE = 8
FRAME_SIZE = (224, 224)  # height, width
FPS_OUT = 25
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = {
    0:"Fighting",1:"Arson",2:"Robbery",
    3:"Explosion",4:"Accident",5:"Shooting",6:"Vandalism"
}

# -------------------------------------------------------------
# MOTION FEATURES (same format as training)
# -------------------------------------------------------------
def extract_motion_features(prev_gray, curr_gray):
    try:
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            0.5,3,15,3,5,1.2,0
        )
        mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
        feats = [
            np.mean(mag), np.std(mag), np.max(mag),
            np.percentile(mag,90), np.percentile(mag,50), np.percentile(mag,10),
            np.mean(ang), np.std(ang)
        ]
        feats.append(np.sum(np.abs(ang - np.pi)) / max(ang.size,1))
        high_mask = mag > np.percentile(mag,75)
        feats.append(np.std(ang[high_mask]) if np.any(high_mask) else 0.0)
        feats.extend([np.percentile(ang,25), np.percentile(ang,75)])
        feats.extend([
            np.percentile(mag,75), np.percentile(mag,25),
            np.sum(mag > np.percentile(mag,95)) / mag.size,
            np.sum(mag > 2*np.mean(mag)) / mag.size,
            np.mean(mag[mag > np.mean(mag)]) if np.any(mag > np.mean(mag)) else 0,
            np.max(mag) / (np.mean(mag) + 1e-8),
            np.sum(mag > 3*np.std(mag)) / mag.size,
            np.std(mag) * np.mean(mag)
        ])
        while len(feats) < 30:
            feats.append(0.0)
        return np.array(feats[:30], dtype=np.float32), mag

    except:
        return np.zeros(30, dtype=np.float32), np.zeros(FRAME_SIZE[::-1], dtype=np.float32)

# -------------------------------------------------------------
# MOTION BOUNDING BOX DETECTION
# -------------------------------------------------------------
def motion_bbox_from_mag(mag, pct=90):
    thr = np.percentile(mag, pct)
    mask = (mag > thr).astype(np.uint8)*255
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 150: return None
    return cv2.boundingRect(c)

# -------------------------------------------------------------
# MODEL (Exact same as finetuned code)
# -------------------------------------------------------------
class MotionEncoder(nn.Module):
    def __init__(self, motion_dim=30, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(motion_dim,128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128,hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
    def forward(self, mf):
        B,S,D = mf.shape
        x = mf.view(B*S,D)
        x = self.net(x)
        return x.view(B,S,-1)

class CrossModalFusion(nn.Module):
    def __init__(self, spatial_dim=512, motion_dim=128):
        super().__init__()
        self.spatial_proj = nn.Linear(spatial_dim,256)
        self.motion_proj  = nn.Linear(motion_dim,256)
        self.fusion = nn.Sequential(
            nn.Linear(512,256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256,spatial_dim)
        )
        self.gate = nn.Sequential(
            nn.Linear(spatial_dim*2, spatial_dim),
            nn.Sigmoid()
        )
    def forward(self, sp, mo):
        sp2 = self.spatial_proj(sp)
        mo2 = self.motion_proj(mo)
        fused = self.fusion(torch.cat([sp2,mo2], dim=-1))
        gate  = self.gate(torch.cat([sp,fused], dim=-1))
        return sp*gate + fused*(1-gate)

class TemporalAttention(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim,128),
            nn.Tanh(),
            nn.Linear(128,1)
        )
    def forward(self,x):
        w = F.softmax(self.attention(x), dim=1)
        return (x*w).sum(dim=1)

class ImprovedClassifierSmall(nn.Module):
    def __init__(self, num_classes=7, dropout=0.4):
        super().__init__()
        resnet = models.resnet18(pretrained=True)
        self.spatial_encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)

        for i,child in enumerate(self.spatial_encoder.children()):
            if i < 6:
                for p in child.parameters(): p.requires_grad=False

        spatial_dim=512
        self.motion_encoder = MotionEncoder(hidden_dim=128)
        self.fusion = CrossModalFusion(spatial_dim,128)
        self.temporal_attention = TemporalAttention(spatial_dim)

        self.classifier = nn.Sequential(
            nn.Linear(spatial_dim,512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512,256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256,num_classes)
        )
        self.severity_head = nn.Sequential(
            nn.Linear(spatial_dim,128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128,3)
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(spatial_dim,64),
            nn.ReLU(),
            nn.Linear(64,1),
            nn.Sigmoid()
        )

    def forward(self, frames, motion):
        B,S,C,H,W = frames.shape
        x = frames.view(B*S, C,H,W)
        sp = self.spatial_pool(self.spatial_encoder(x)).view(B,S,512)
        mo = self.motion_encoder(motion)
        fused = self.fusion(sp,mo)
        pooled = self.temporal_attention(fused)
        return {
            "logits": self.classifier(pooled),
            "severity": self.severity_head(pooled),
            "confidence": self.confidence_head(pooled)
        }

# -------------------------------------------------------------
# GRAD-CAM
# -------------------------------------------------------------
class GradCAM:
    def __init__(self, module):
        self.module = module
        self.activ=None
        self.grad=None
        self.h_fwd = module.register_forward_hook(self._hook_fwd)
        self.h_bwd = module.register_backward_hook(self._hook_bwd)
    def _hook_fwd(self,m,i,o):
        self.activ = o.detach()
    def _hook_bwd(self,m,gi,go):
        self.grad = go[0].detach()
    def remove(self):
        self.h_fwd.remove(); self.h_bwd.remove()
    def compute(self, idx):
        A = self.activ[idx]
        G = self.grad[idx]
        w = G.mean(dim=(1,2))
        cam = (w[:,None,None] * A).sum(dim=0).cpu().numpy()
        cam = np.maximum(cam,0)
        cam = (cam - cam.min())/(cam.max()+1e-9)
        cam = cv2.resize((cam*255).astype(np.uint8), FRAME_SIZE[::-1])
        return cam.astype(np.float32)/255.0

# -------------------------------------------------------------
# TRANSFORM + HEATMAP
# -------------------------------------------------------------
transform = T.Compose([
    T.Resize(FRAME_SIZE),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def overlay_heatmap(img, cam, alpha=0.45):
    heat = (cam*255).astype(np.uint8)
    heatc = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    return cv2.addWeighted(heatc, alpha, img, 1-alpha, 0)

# -------------------------------------------------------------
# MAIN FUNCTION
# -------------------------------------------------------------
def run_video_explainer(video_in, video_out):

    print("Loading:", MODEL_PATH)
    ck = torch.load(MODEL_PATH, map_location=DEVICE)
    model = ImprovedClassifierSmall(7).to(DEVICE)

    state = ck.get("model_state_dict", ck)
    try:
        model.load_state_dict(state)
    except:
        cleaned = { (k[7:] if k.startswith("module.") else k):v for k,v in state.items() }
        model.load_state_dict(cleaned)

    model.eval()

    # find last conv
    last_conv = None
    for _,m in model.spatial_encoder.named_modules():
        if isinstance(m, nn.Conv2d): last_conv = m
    gradcam = GradCAM(last_conv)

    # read video
    cap = cv2.VideoCapture(str(video_in))
    frames=[]
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    cap.release()
    if len(frames)==0: raise RuntimeError("No frames read!")

    # preprocess
    resized = [cv2.resize(f, FRAME_SIZE[::-1]) for f in frames]
    grays   = [cv2.cvtColor(r, cv2.COLOR_BGR2GRAY) for r in resized]

    # motion pairs
    feats=[]
    mags=[]
    for i in range(1,len(grays)):
        ft, mg = extract_motion_features(grays[i-1], grays[i])
        feats.append(ft)
        mags.append(mg)

    H,W = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(video_out),
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS_OUT,(W,H))

    results=[]
    idx=0
    total = max(1,(len(frames)-SEQ_LEN)//STRIDE+1)
    pbar=tqdm(total=total, desc="Processing clips")

    while idx+SEQ_LEN <= len(frames):
        # build frames tensor
        clip = resized[idx:idx+SEQ_LEN]
        ts=[]
        for f in clip:
            pil = Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
            ts.append(transform(pil))
        frames_t = torch.stack(ts).unsqueeze(0).to(DEVICE)

        # build motion tensor
        ml=[np.zeros(30,np.float32)]
        for j in range(idx+1, idx+SEQ_LEN):
            if (j-1)<len(feats): ml.append(feats[j-1])
            else: ml.append(np.zeros(30,np.float32))
        m=np.array(ml,np.float32)
        if m.std()>1e-6: m = (m-m.mean())/(m.std()+1e-6)
        motion_t = torch.tensor(m).unsqueeze(0).to(DEVICE)

        # forward
        model.zero_grad()
        out = model(frames_t, motion_t)
        logits = out["logits"]
        pred = logits.argmax(1).item()
        prob = float(F.softmax(logits,1)[0,pred])

        # gradcam on center
        center = SEQ_LEN//2
        logits[0,pred].backward(retain_graph=True)
        cam = gradcam.compute(center)

        # motion bbox
        box=None
        pair_idx = idx + center - 1
        if 0 <= pair_idx < len(mags):
            box = motion_bbox_from_mag(mags[pair_idx])

        # draw visualization
        cf = frames[idx+center].copy()
        cam_up = cv2.resize((cam*255).astype(np.uint8),(cf.shape[1], cf.shape[0]))
        cam_norm = cam_up.astype(np.float32)/255.0
        vis = overlay_heatmap(cf, cam_norm)

        # draw motion box
        if box is not None:
            x,y,w,h = box
            sx = cf.shape[1]/FRAME_SIZE[0]
            sy = cf.shape[0]/FRAME_SIZE[1]
            X1=int(x*sx); Y1=int(y*sy)
            X2=int((x+w)*sx); Y2=int((y+h)*sy)
            cv2.rectangle(vis,(X1,Y1),(X2,Y2),(0,255,0),2)
            cv2.putText(vis,"Motion",(X1,Y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

        cv2.putText(
            vis,
            f"{CLASS_NAMES[pred]}  {prob*100:.1f}%",
            (10,35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,(0,0,255),2
        )

        for k in range(idx, idx+SEQ_LEN):
            if k < len(frames):
                writer.write(vis)

        results.append({
            "start": idx,
            "end": idx+SEQ_LEN-1,
            "center": idx+center,
            "pred": pred,
            "class": CLASS_NAMES[pred],
            "prob": prob
        })

        idx+=STRIDE
        pbar.update(1)

    pbar.close()
    writer.release()
    gradcam.remove()

    # Save JSON (FIXED)
    json_path = Path(video_out).with_suffix(".clips.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path,"w") as f:
        json.dump(results,f,indent=2)

    print("\nSaved explained video:", video_out)
    print("Saved JSON:", json_path)
    return results

# -------------------------------------------------------------
# RUN
# -------------------------------------------------------------
results = run_video_explainer(INPUT_VIDEO, OUTPUT_VIDEO)
results[:5]


# In[ ]:





# In[1]:


# ================================================================
# FINAL — FRAME-LEVEL ANOMALY MOMENT DETECTOR + GRAD-CAM EXPLAINER
# ================================================================
import os, json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import torchvision.transforms as T

# -----------------------------------------------------------
# USER CONFIG
# -----------------------------------------------------------
MODEL_PATH = r"D:\anamoly\trained_models\stage2_enhanced\best_finetuned.pth"
INPUT_VIDEO = r"D:\anamoly\ucf-crime\Fighting\Fighting049_x264.mp4"
OUTPUT_VIDEO = r"D:\anamoly\videos\moment_explained_fight.mp4"
EVENTS_JSON = r"D:\anamoly\videos\moment_explained.events_fight.json"

SEQ_LEN = 8
STRIDE = 8
FRAME_SIZE = (224,224)
FPS_OUT = 25

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = {0:"Fighting",1:"Arson",2:"Robbery",3:"Explosion",
               4:"Accident",5:"Shooting",6:"Vandalism"}


# -----------------------------------------------------------
# MOTION FEATURE EXTRACTOR (same as training)
# -----------------------------------------------------------
def extract_motion_features(prev_gray, curr_gray):
    try:
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None,
                pyr_scale=0.5, levels=3, winsize=15, iterations=3,
                poly_n=5, poly_sigma=1.2, flags=0)
        mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
        feats = [
            np.mean(mag), np.std(mag), np.max(mag),
            np.percentile(mag,90), np.percentile(mag,50), np.percentile(mag,10),
            np.mean(ang), np.std(ang)
        ]
        feats.append(np.sum(np.abs(ang - np.pi)) / max(ang.size,1))
        high_mask = mag > np.percentile(mag,75)
        feats.append(np.std(ang[high_mask]) if np.any(high_mask) else 0.0)
        feats.extend([np.percentile(ang,25), np.percentile(ang,75)])
        feats.extend([
            np.percentile(mag,75), np.percentile(mag,25),
            np.sum(mag > np.percentile(mag,95)) / max(mag.size,1),
            np.sum(mag > 2 * np.mean(mag)) / max(mag.size,1),
            np.mean(mag[mag > np.mean(mag)]) if np.any(mag > np.mean(mag)) else 0,
            np.max(mag) / (np.mean(mag) + 1e-8),
            np.sum(mag > 3 * np.std(mag)) / max(mag.size,1),
            np.std(mag) * np.mean(mag)
        ])
        while len(feats) < 30:
            feats.append(0.0)
        return np.array(feats[:30], dtype=np.float32), mag
    except:
        return np.zeros(30, dtype=np.float32), np.zeros(FRAME_SIZE[::-1], dtype=np.float32)

# -----------------------------------------------------------
# MOTION BBOX
# -----------------------------------------------------------
def motion_bbox_from_mag(mag, top_k_percent=90):
    thr = np.percentile(mag, top_k_percent)
    mask = (mag > thr).astype(np.uint8)*255
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 150: return None
    x,y,w,h = cv2.boundingRect(c)
    return (x,y,w,h)

# -----------------------------------------------------------
# MODEL ARCHITECTURE (same as finetuned model)
# -----------------------------------------------------------
# ==========================================================
# MODEL THAT EXACTLY MATCHES FINETUNED MODEL - DO NOT CHANGE
# ==========================================================
class MotionEncoder(nn.Module):
    def __init__(self, motion_dim=30, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(motion_dim,128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )

    def forward(self, mf):
        B,S,D = mf.shape
        x = mf.view(B*S, D)
        x = self.net(x)
        return x.view(B, S, -1)


class CrossModalFusion(nn.Module):
    def __init__(self, spatial_dim=512, motion_dim=128):
        super().__init__()
        self.spatial_proj = nn.Linear(spatial_dim,256)
        self.motion_proj  = nn.Linear(motion_dim,256)
        self.fusion = nn.Sequential(
            nn.Linear(512,256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, spatial_dim)
        )
        self.gate = nn.Sequential(
            nn.Linear(spatial_dim*2, spatial_dim),
            nn.Sigmoid()
        )

    def forward(self, sp, mo):
        sp2 = self.spatial_proj(sp)
        mo2 = self.motion_proj(mo)
        fused = self.fusion(torch.cat([sp2,mo2], dim=-1))
        gate  = self.gate(torch.cat([sp, fused], dim=-1))
        return sp * gate + fused * (1 - gate)


class TemporalAttention(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim,128),
            nn.Tanh(),
            nn.Linear(128,1)
        )

    def forward(self, x):
        w = F.softmax(self.attention(x), dim=1)
        return (x*w).sum(dim=1)


class ImprovedClassifierSmall(nn.Module):
    def __init__(self, num_classes=7, dropout=0.4):
        super().__init__()

        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.spatial_encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)

        # freeze first 6 layers just like training
        for i, child in enumerate(self.spatial_encoder.children()):
            if i < 6:
                for p in child.parameters():
                    p.requires_grad = False

        spatial_dim = 512

        self.motion_encoder = MotionEncoder(hidden_dim=128)
        self.fusion = CrossModalFusion(spatial_dim, 128)
        self.temporal_attention = TemporalAttention(dim=spatial_dim)

        # EXACT SAME HEAD NAMES AS TRAINING — DO NOT MODIFY
        self.classifier = nn.Sequential(
            nn.Linear(spatial_dim,512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512,256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256,num_classes)
        )

        self.severity_head = nn.Sequential(
            nn.Linear(spatial_dim,128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128,3)
        )

        # VERY IMPORTANT — correct name:
        self.confidence_head = nn.Sequential(
            nn.Linear(spatial_dim,64),
            nn.ReLU(),
            nn.Linear(64,1),
            nn.Sigmoid()
        )

    def forward(self, frames, motion):
        B,S,C,H,W = frames.shape

        x = frames.view(B*S,C,H,W)
        sp = self.spatial_pool(self.spatial_encoder(x)).view(B,S,512)

        mo = self.motion_encoder(motion)
        fused = self.fusion(sp, mo)
        pooled = self.temporal_attention(fused)

        return {
            "logits": self.classifier(pooled),
            "severity": self.severity_head(pooled),
            "confidence": self.confidence_head(pooled)
        }

# -----------------------------------------------------------
# GRAD-CAM
# -----------------------------------------------------------
class GradCAM:
    def __init__(self, module):
        self.module = module
        self.activ = None
        self.grad = None
        self.h1 = self.module.register_forward_hook(self.fwd)
        self.h2 = self.module.register_backward_hook(self.bwd)

    def fwd(self, m,i,o): self.activ = o.detach()
    def bwd(self, m,gi,go): self.grad = go[0].detach()

    def compute(self, idx):
        A = self.activ[idx]; G = self.grad[idx]
        w = G.mean(dim=(1,2))
        cam = (w[:,None,None] * A).sum(dim=0).cpu().numpy()
        cam = np.maximum(cam,0)
        cam = (cam - cam.min()) / (cam.max()+1e-9)
        return cam

    def remove(self):
        self.h1.remove()
        self.h2.remove()

# -----------------------------------------------------------
# TRANSFORM
# -----------------------------------------------------------
transform = T.Compose([
    T.Resize(FRAME_SIZE),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def overlay(cam, frame):
    heat = (cam*255).astype(np.uint8)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    frame = cv2.addWeighted(heat, 0.45, frame, 0.55, 0)
    return frame

# -----------------------------------------------------------
# MAIN PROCESS
# -----------------------------------------------------------
def run_detector(video_path, out_path, events_json):

    print("Loading:", MODEL_PATH)
    ck = torch.load(MODEL_PATH, map_location=DEVICE)
    model = ImprovedClassifierSmall().to(DEVICE)
    state = ck.get("model_state_dict", ck)
    model.load_state_dict(state)
    model.eval()

    # last conv
    last_conv = None
    for m in model.spatial_encoder.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    gradcam = GradCAM(last_conv)

    # read video
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, f = cap.read()
        if not ret: break
        frames.append(f)
    cap.release()

    if len(frames)==0:
        raise RuntimeError("No frames found!")

    # motion
    resized = [cv2.resize(f, FRAME_SIZE[::-1]) for f in frames]
    grays = [cv2.cvtColor(r, cv2.COLOR_BGR2GRAY) for r in resized]
    feats, mags = [], []
    for i in range(1, len(grays)):
        f1, m = extract_motion_features(grays[i-1], grays[i])
        feats.append(f1); mags.append(m)

    # output video
    H,W,_ = frames[0].shape
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS_OUT, (W,H))

    frame_predictions = [None]*len(frames)
    idx = 0

    total = max(1,(len(frames)-SEQ_LEN)//STRIDE + 1)
    pbar = tqdm(total=total, desc="Processing clips")

    while idx + SEQ_LEN <= len(frames):

        # build frame tensor
        clip = []
        for f in resized[idx:idx+SEQ_LEN]:
            pil = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            clip.append(transform(pil))
        clip_t = torch.stack(clip, dim=0).unsqueeze(0).to(DEVICE)

        # motion tensor
        mlist = [np.zeros(30)]
        for j in range(idx+1, idx+SEQ_LEN):
            if (j-1) < len(feats):
                mlist.append(feats[j-1])
            else:
                mlist.append(np.zeros(30))
        mnp = np.array(mlist, dtype=np.float32)
        if mnp.std()>1e-6: mnp = (mnp-mnp.mean())/(mnp.std()+1e-6)
        motion_t = torch.tensor(mnp).unsqueeze(0).to(DEVICE)

        # forward, GradCAM
        out = model(clip_t, motion_t)
        logits = out["logits"]
        pred = int(logits.argmax(1))
        prob = float(F.softmax(logits,1)[0,pred])

        logits[0,pred].backward(retain_graph=True)
        center = SEQ_LEN//2
        cam = gradcam.compute(center)
        cam_up = cv2.resize(cam, (W,H))

        # exact anomaly frame
        exact_frame = idx + center
        frame_predictions[exact_frame] = {
            "frame": exact_frame,
            "timestamp_sec": round(exact_frame/FPS_OUT,3),
            "class": CLASS_NAMES[pred],
            "prob": prob
        }

        # visualize
        vis = overlay(cam_up, frames[exact_frame].copy())
        cv2.putText(vis, f"{CLASS_NAMES[pred]} {prob*100:.1f}%",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1,(0,0,255),2)

        for k in range(idx, idx+SEQ_LEN):
            if k < len(frames): writer.write(vis)

        idx += STRIDE
        pbar.update(1)

    pbar.close()
    writer.release()
    gradcam.remove()

    # POST-PROCESSING — MERGE FRAMES INTO EVENTS
    events = []
    current = None

    for f,info in enumerate(frame_predictions):
        if info is not None:
            if current is None:
                current = {
                    "event_class": info["class"],
                    "start_frame": info["frame"],
                    "end_frame": info["frame"],
                    "max_prob": info["prob"]
                }
            else:
                if info["class"] == current["event_class"]:
                    current["end_frame"] = info["frame"]
                    current["max_prob"] = max(current["max_prob"], info["prob"])
                else:
                    events.append(current)
                    current = {
                        "event_class": info["class"],
                        "start_frame": info["frame"],
                        "end_frame": info["frame"],
                        "max_prob": info["prob"]
                    }

    if current: events.append(current)

    # convert frame → seconds
    for e in events:
        e["start_sec"] = round(e["start_frame"]/FPS_OUT,3)
        e["end_sec"]   = round(e["end_frame"]/FPS_OUT,3)

    # save
    with open(events_json, "w") as f:
        json.dump(events, f, indent=2)

    print("\nSaved explained video:", out_path)
    print("Saved events JSON:", events_json)
    return events

# RUN
events = run_detector(INPUT_VIDEO, OUTPUT_VIDEO, EVENTS_JSON)
events[:5]


# In[20]:


# ======================================
# PERFORMANCE METRICS (NO PROBS NEEDED)
# ======================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score
)

CLASS_NAMES = ["Fighting","Arson","Robbery","Explosion","Accident","Shooting","Vandalism"]

# --------------------------
# REQUIREMENTS:
# all_labels, all_preds
# --------------------------
y_true = np.array(all_labels)
y_pred = np.array(all_preds)

print("Shapes:", y_true.shape, y_pred.shape)

# =====================================
# CONFUSION MATRIX
# =====================================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10,7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES)
plt.title("Confusion Matrix", fontsize=18)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# =====================================
# CLASSIFICATION REPORT TABLE
# =====================================
print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

# =====================================
# OVERALL METRICS
# =====================================
print("\n===== OVERALL METRICS =====")
print(f"Accuracy:  {accuracy_score(y_true, y_pred)*100:.2f}%")
print(f"Precision: {precision_score(y_true, y_pred, average='weighted')*100:.2f}%")
print(f"Recall:    {recall_score(y_true, y_pred, average='weighted')*100:.2f}%")
print(f"F1 Score:  {f1_score(y_true, y_pred, average='weighted')*100:.2f}%")

# =====================================
# PER-CLASS ACCURACY
# =====================================
class_acc = cm.diagonal() / cm.sum(axis=1)

plt.figure(figsize=(10,5))
plt.bar(CLASS_NAMES, class_acc)
plt.ylim(0,1)
plt.title("Per-Class Accuracy", fontsize=18)
plt.ylabel("Accuracy")
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.show()

# =====================================
# CLASS SUPPORT
# =====================================
support = cm.sum(axis=1)

plt.figure(figsize=(10,5))
plt.bar(CLASS_NAMES, support, color="orange")
plt.title("Class Support (Validation Set)", fontsize=18)
plt.ylabel("Number of Samples")
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.show()


# In[3]:


import matplotlib.pyplot as plt

# ============================
# Manually extracted from your log
# ============================

# TRAIN LOSS (approx from your console, final value each epoch)
train_loss = [
    3.37,   # Epoch 1
    1.77,   # Epoch 2
    1.39,   # Epoch 3
    1.03,   # Epoch 4
    0.707,  # Epoch 5
    0.652,  # Epoch 6
    0.576,  # Epoch 7
    0.564,  # Epoch 8
    0.420,  # Epoch 9
    0.369   # Epoch 10
]

# TRAIN ACCURACY (from console)
train_acc = [
    93.0,   # Epoch 1
    95.6,   # Epoch 2
    96.0,   # Epoch 3
    97.1,   # Epoch 4
    97.8,   # Epoch 5
    97.9,   # Epoch 6
    98.0,   # Epoch 7
    98.1,   # Epoch 8
    98.7,   # Epoch 9
    98.7    # Epoch 10
]

# VALIDATION ACCURACY
val_acc = [
    97.40,  # Epoch 1
    96.70,  # Epoch 2
    97.22,  # Epoch 3
    97.57,  # Epoch 4
    97.74,  # Epoch 5
    98.26,  # Epoch 6
    98.44,  # Epoch 7
    98.44,  # Epoch 8
    97.74,  # Epoch 9
    98.09   # Epoch 10
]

epochs = list(range(1, 11))

# ============================
# PLOTTING
# ============================

plt.figure(figsize=(12, 5))

# LOSS CURVE
plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss, marker='o', label="Train Loss")
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()

# ACCURACY CURVE
plt.subplot(1, 2, 2)
plt.plot(epochs, train_acc, marker='o', label="Train Accuracy")
plt.plot(epochs, val_acc, marker='o', label="Validation Accuracy")
plt.title("Training & Validation Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()


# In[ ]:





# In[ ]:





# In[ ]:


# =============================================================================
# HYBRID STAGE 1 + STAGE 2 PIPELINE WITH ADVANCED VISUALIZATION
# Features: GradCAM, Motion Heatmaps, Detection Boxes, Beautiful UI
# =============================================================================
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '4'

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import torchvision.transforms as T
from torchvision import models
from PIL import Image
import cv2
import faiss
import pickle
from pathlib import Path
from tqdm import tqdm
import json
import time
from collections import deque
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# =============================================================================
# STAGE 2 MODEL ARCHITECTURE
# =============================================================================
class MotionEncoder(nn.Module):
    def __init__(self, motion_dim=30, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(motion_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU()
        )
    def forward(self, motion_features):
        B, S, D = motion_features.shape
        x = self.net(motion_features.reshape(B*S, D))
        return x.view(B, S, -1)

class CrossModalFusion(nn.Module):
    def __init__(self, spatial_dim=512, motion_dim=128):
        super().__init__()
        self.spatial_proj = nn.Linear(spatial_dim, 256)
        self.motion_proj = nn.Linear(motion_dim, 256)
        self.fusion = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, spatial_dim))
        self.gate = nn.Sequential(nn.Linear(spatial_dim * 2, spatial_dim), nn.Sigmoid())
    def forward(self, spatial_feat, motion_feat):
        sp, mo = self.spatial_proj(spatial_feat), self.motion_proj(motion_feat)
        fused = self.fusion(torch.cat([sp, mo], dim=-1))
        gate = self.gate(torch.cat([spatial_feat, fused], dim=-1))
        return spatial_feat * gate + fused * (1 - gate)

class TemporalAttention(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
    def forward(self, x):
        weights = F.softmax(self.attention(x), dim=1)
        return (x * weights).sum(dim=1), weights

class Stage2Classifier(nn.Module):
    def __init__(self, num_classes=7, dropout=0.4):
        super().__init__()
        resnet = models.resnet18(pretrained=False)
        self.spatial_encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)
        self.motion_encoder = MotionEncoder()
        self.fusion = CrossModalFusion()
        self.temporal_attention = TemporalAttention()
        self.classifier = nn.Sequential(
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        self.severity_head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 3))
        self.confidence_head = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
        
        # For GradCAM
        self.feature_maps = None
        self.gradients = None
        
    def activations_hook(self, grad):
        self.gradients = grad
        
    def forward(self, frames, motion_features, return_cam=False):
        B, S, C, H, W = frames.shape
        x = frames.view(B*S, C, H, W)
        
        # Get spatial features with hook for GradCAM
        spatial = self.spatial_encoder(x)
        
        if return_cam:
            self.feature_maps = spatial
            h = spatial.register_hook(self.activations_hook)
        
        spatial = self.spatial_pool(spatial).view(B, S, -1)
        fused = self.fusion(spatial, self.motion_encoder(motion_features))
        pooled, attn_weights = self.temporal_attention(fused)
        
        outputs = {
            "logits": self.classifier(pooled), 
            "severity": self.severity_head(pooled), 
            "confidence": self.confidence_head(pooled)
        }
        
        if return_cam:
            outputs['attention_weights'] = attn_weights
            
        return outputs
    
    def get_gradcam(self, class_idx):
        """Generate GradCAM heatmap"""
        if self.gradients is None or self.feature_maps is None:
            return None
        
        # Global average pooling of gradients
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        # Weight feature maps
        for i in range(self.feature_maps.shape[1]):
            self.feature_maps[:, i, :, :] *= pooled_gradients[i]
        
        # Average across channels
        heatmap = torch.mean(self.feature_maps, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        heatmap /= torch.max(heatmap)
        
        return heatmap.detach().cpu().numpy()

# =============================================================================
# CLASS NAMES
# =============================================================================
CLASS_NAMES = {
    0: 'Fighting', 1: 'Arson', 2: 'Robbery', 3: 'Explosion',
    4: 'Accident', 5: 'Shooting', 6: 'Vandalism', 7: 'Normal'
}

CLASS_COLORS = {
    'Fighting': (0, 0, 255), 'Arson': (0, 100, 255), 
    'Robbery': (0, 165, 255), 'Explosion': (0, 0, 200),
    'Accident': (0, 255, 255), 'Shooting': (128, 0, 128),
    'Vandalism': (255, 0, 255), 'Normal': (0, 255, 0)
}

# =============================================================================
# HYBRID PIPELINE WITH VISUALIZATION
# =============================================================================
class HybridAnomalyPipeline:
    """Advanced Hybrid Pipeline with Beautiful Visualizations"""
    
    def __init__(self, stage1_model_dir, stage2_model_path, device='cpu'):
        self.device = torch.device(device)
        
        print("="*80)
        print("🚀 HYBRID ANOMALY DETECTION PIPELINE")
        print("="*80)
        
        # Load Stage 1
        print("\n[STAGE 1] Loading Unsupervised Detector...")
        self.load_stage1(stage1_model_dir)
        
        # Load Stage 2
        print("\n[STAGE 2] Loading Supervised Classifier...")
        self.load_stage2(stage2_model_path)
        
        print("\n" + "="*80)
        print("✅ PIPELINE READY!")
        print("="*80)
    
    def load_stage1(self, model_dir):
        """Load Stage 1 components"""
        self.index = faiss.read_index(os.path.join(model_dir, "knn_index.index"))
        print(f"   ✓ FAISS index: {self.index.ntotal} samples")
        
        with open(os.path.join(model_dir, "scaler.pkl"), 'rb') as f:
            self.scaler = pickle.load(f)
        with open(os.path.join(model_dir, "pca.pkl"), 'rb') as f:
            self.pca = pickle.load(f)
        with open(os.path.join(model_dir, "motion_scaler.pkl"), 'rb') as f:
            self.motion_scaler = pickle.load(f)
        
        self.motion_stats = np.load(
            os.path.join(model_dir, "motion_statistics.npy"),
            allow_pickle=True
        ).item()
        
        with open(os.path.join(model_dir, "model_config.pkl"), 'rb') as f:
            self.config = pickle.load(f)
        
        self.vit_model = timm.create_model('vit_large_patch16_224', pretrained=True)
        self.vit_model.eval().to(self.device)
        
        self.stage1_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])
        
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.body_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_fullbody.xml'
        )
        
        print(f"   ✓ Stage 1 loaded")
    
    def load_stage2(self, model_path):
        """Load Stage 2 classifier"""
        self.stage2_model = Stage2Classifier(num_classes=7).to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.stage2_model.load_state_dict(checkpoint['model_state_dict'])
        self.stage2_model.eval()
        
        accuracy = checkpoint.get('accuracy', 0)
        print(f"   ✓ Stage 2 loaded (Accuracy: {accuracy:.2f}%)")
        
        self.stage2_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
        
        self.seq_len = 8
        self.frame_buffer = deque(maxlen=self.seq_len)
        self.motion_buffer = deque(maxlen=self.seq_len)
        self.recent_classifications = deque(maxlen=5)
        self.recent_anomalies = deque(maxlen=3)
    
    def compute_stage1_score(self, frame, prev_frame_gray, frame_gray):
        """Compute Stage 1 anomaly score with motion analysis"""
        try:
            # ViT features
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_pil = Image.fromarray(frame_rgb)
            img_tensor = self.stage1_transform(image_pil).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                features = self.vit_model.forward_features(img_tensor)
                vit_feat = features[:, 0, :].cpu().numpy()[0]
            
            # Optical flow
            flow = cv2.calcOpticalFlowFarneback(
                prev_frame_gray, frame_gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            
            # Human detection
            faces = self.face_cascade.detectMultiScale(frame_gray, 1.1, 4)
            bodies = self.body_cascade.detectMultiScale(frame_gray, 1.1, 4)
            
            human_mask = np.zeros_like(frame_gray, dtype=bool)
            for (x, y, w, h) in list(faces) + list(bodies):
                human_mask[y:y+h, x:x+w] = True
            
            if human_mask.sum() > 0:
                human_motion = mag[human_mask]
                bg_motion = mag[~human_mask]
            else:
                human_motion = mag.flatten()
                bg_motion = mag.flatten()
            
            # 30D motion features
            motion_feat = np.array([
                np.mean(mag), np.std(mag), np.max(mag),
                np.percentile(mag, 90), np.percentile(mag, 50), np.percentile(mag, 10),
                np.mean(ang), np.std(ang),
                np.sum(np.abs(ang - np.pi)) / ang.size,
                np.std(ang[mag > np.percentile(mag, 75)]) if np.any(mag > np.percentile(mag, 75)) else 0,
                np.percentile(ang, 25), np.percentile(ang, 75),
                np.mean(human_motion) if len(human_motion) > 0 else 0,
                np.std(human_motion) if len(human_motion) > 0 else 0,
                np.mean(bg_motion) if len(bg_motion) > 0 else 0,
                (np.mean(human_motion) / (np.mean(bg_motion) + 1e-8)) if len(bg_motion) > 0 else 1,
                human_mask.sum() / mag.size,
                len(faces) + len(bodies),
                np.std(np.mean(mag, axis=0)), np.std(np.mean(mag, axis=1)),
                np.mean(mag[:mag.shape[0]//2]) / (np.mean(mag[mag.shape[0]//2:]) + 1e-8),
                np.mean(mag[:, :mag.shape[1]//2]) / (np.mean(mag[:, mag.shape[1]//2:]) + 1e-8),
                np.percentile(mag, 75), np.percentile(mag, 25),
                np.sum(mag > np.percentile(mag, 95)) / mag.size,
                np.sum(mag > 2 * np.mean(mag)) / mag.size,
                np.mean(mag[mag > np.mean(mag)]) if np.any(mag > np.mean(mag)) else 0,
                np.max(mag) / (np.mean(mag) + 1e-8),
                np.sum(mag > 3 * np.std(mag)) / mag.size,
                np.std(mag) * np.mean(mag)
            ])
            
            # Appearance score
            vit_scaled = self.scaler.transform(vit_feat.reshape(1, -1))
            vit_pca = self.pca.transform(vit_scaled)
            vit_pca = np.ascontiguousarray(vit_pca.astype('float32'))
            faiss.normalize_L2(vit_pca)
            
            k = self.config['k']
            distances, _ = self.index.search(vit_pca, k)
            appearance_score = distances[0].mean()
            
            # Motion score
            motion_scaled = self.motion_scaler.transform(motion_feat.reshape(1, -1))[0]
            motion_deviations = np.abs(motion_scaled - self.motion_stats['mean']) / (self.motion_stats['std'] + 1e-8)
            motion_score = np.mean(motion_deviations)
            
            # Activity score
            activity_indicators = [
                motion_feat[0], motion_feat[2], motion_feat[12],
                motion_deviations[0], motion_deviations[12], motion_deviations[24]
            ]
            activity_score = np.mean(activity_indicators)
            
            # Combined score
            combined_score = (
                0.4 * appearance_score +
                0.3 * motion_score +
                0.3 * activity_score
            )
            
            return {
                'combined_score': float(combined_score),
                'appearance_score': float(appearance_score),
                'motion_score': float(motion_score),
                'activity_score': float(activity_score),
                'motion_features': motion_feat,
                'flow_magnitude': mag,
                'flow_angle': ang,
                'faces': faces,
                'bodies': bodies,
                'human_mask': human_mask
            }
        
        except Exception as e:
            return None
    
    def classify_with_gradcam(self):
        """Stage 2: Classify with GradCAM visualization"""
        if len(self.frame_buffer) < self.seq_len:
            return None
        
        try:
            frames = torch.stack(list(self.frame_buffer)).unsqueeze(0).to(self.device)
            frames.requires_grad = True
            
            motions = np.stack(list(self.motion_buffer))
            motions = (motions - motions.mean()) / (motions.std() + 1e-6)
            motions = torch.tensor(motions, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            # Forward pass with GradCAM
            self.stage2_model.zero_grad()
            outputs = self.stage2_model(frames, motions, return_cam=True)
            
            probs = F.softmax(outputs['logits'], dim=1)
            pred_class = probs.argmax(dim=1).item()
            confidence = probs.max(dim=1)[0].item()
            sev = F.softmax(outputs['severity'], dim=1).argmax(dim=1).item()
            
            # Backward pass for GradCAM
            self.stage2_model.zero_grad()
            outputs['logits'][0, pred_class].backward(retain_graph=True)
            
            # Get GradCAM heatmap
            gradcam_heatmap = self.stage2_model.get_gradcam(pred_class)
            
            classification = {
                'class_id': pred_class,
                'class_name': CLASS_NAMES.get(pred_class, 'Unknown'),
                'confidence': float(confidence),
                'severity': sev,
                'severity_name': ['Low', 'Medium', 'High'][sev],
                'probabilities': probs[0].detach().cpu().numpy(),
                'gradcam': gradcam_heatmap,
                'attention_weights': outputs.get('attention_weights')
            }
            
            # Voting
            self.recent_classifications.append(classification)
            
            if len(self.recent_classifications) >= 3:
                class_votes = {}
                for clf in self.recent_classifications:
                    class_name = clf['class_name']
                    if class_name not in class_votes:
                        class_votes[class_name] = {'count': 0, 'classification': clf}
                    class_votes[class_name]['count'] += 1
                
                majority = max(class_votes.items(), key=lambda x: x[1]['count'])
                return majority[1]['classification']
            else:
                return classification
        
        except Exception as e:
            print(f"Stage 2 error: {e}")
            return None
    
    def create_visualization(self, frame, stage1_data, is_anomaly, classification, frame_idx, fps, threshold):
        """Create beautiful 2x2 visualization"""
        h, w = frame.shape[:2]
        
        # Create canvas (2x2 grid)
        canvas = np.zeros((h*2, w*2, 3), dtype=np.uint8)
        
        # ========== TOP LEFT: Original with Detections ==========
        frame_viz = frame.copy()
        
        if stage1_data:
            # Draw human detections
            for (x, y, w_box, h_box) in stage1_data['faces']:
                cv2.rectangle(frame_viz, (x, y), (x+w_box, y+h_box), (0, 255, 0), 2)
                cv2.putText(frame_viz, "Face", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            
            for (x, y, w_box, h_box) in stage1_data['bodies']:
                cv2.rectangle(frame_viz, (x, y), (x+w_box, y+h_box), (255, 0, 0), 2)
                cv2.putText(frame_viz, "Body", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        # Status overlay
        if is_anomaly:
            cv2.rectangle(frame_viz, (0, 0), (w-1, h-1), (0, 0, 255), 5)
            status_color = (0, 0, 255)
            status_text = "⚠ ANOMALY"
        else:
            cv2.rectangle(frame_viz, (0, 0), (w-1, h-1), (0, 255, 0), 3)
            status_color = (0, 255, 0)
            status_text = "✓ NORMAL"
        
        cv2.rectangle(frame_viz, (0, 0), (w, 50), (0, 0, 0), -1)
        cv2.putText(frame_viz, status_text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        
        canvas[:h, :w] = frame_viz
        
        # ========== TOP RIGHT: Motion Heatmap ==========
        if stage1_data and stage1_data['flow_magnitude'] is not None:
            mag = stage1_data['flow_magnitude']
            mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
            mag_colored = cv2.applyColorMap(mag_norm.astype(np.uint8), cv2.COLORMAP_JET)
            mag_colored = cv2.resize(mag_colored, (w, h))
            
            # Add motion boxes for high activity regions
            thresh = np.percentile(mag, 90)
            high_motion = (mag > thresh).astype(np.uint8) * 255
            high_motion_resized = cv2.resize(high_motion, (w, h))
            contours, _ = cv2.findContours(high_motion_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours[:5]:  # Top 5 regions
                if cv2.contourArea(cnt) > 100:
                    x, y, w_box, h_box = cv2.boundingRect(cnt)
                    cv2.rectangle(mag_colored, (x, y), (x+w_box, y+h_box), (255, 255, 255), 2)
            
            cv2.rectangle(mag_colored, (0, 0), (w, 40), (0, 0, 0), -1)
            cv2.putText(mag_colored, "Motion Heatmap", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            mag_colored = np.zeros((h, w, 3), dtype=np.uint8)
        
        canvas[:h, w:] = mag_colored
        
        # ========== BOTTOM LEFT: GradCAM (if anomaly) ==========
        if is_anomaly and classification and classification.get('gradcam') is not None:
            try:
                # Get original frame for overlay
                frame_small = cv2.resize(frame, (224, 224))
                
                # Generate GradCAM overlay
                heatmap = classification['gradcam']
                
                # Handle different heatmap shapes
                if heatmap.ndim > 2:
                    heatmap = heatmap.squeeze()
                
                # Resize to match frame
                heatmap = cv2.resize(heatmap, (224, 224))
                
                # Normalize to 0-255
                heatmap = np.maximum(heatmap, 0)
                if heatmap.max() > 0:
                    heatmap = heatmap / heatmap.max()
                heatmap = np.uint8(255 * heatmap)
                
                # Ensure it's 2D single channel before colormap
                if heatmap.ndim != 2:
                    heatmap = heatmap[:, :, 0] if heatmap.ndim == 3 else heatmap.flatten()[:224*224].reshape(224, 224)
                
                # Apply colormap
                heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
                
                # Superimpose
                gradcam_overlay = cv2.addWeighted(frame_small, 0.6, heatmap_colored, 0.4, 0)
                gradcam_overlay = cv2.resize(gradcam_overlay, (w, h))
                
                cv2.rectangle(gradcam_overlay, (0, 0), (w, 40), (0, 0, 0), -1)
                cv2.putText(gradcam_overlay, "GradCAM: Focus Regions", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            except Exception as e:
                # Fallback if GradCAM fails
                gradcam_overlay = np.zeros((h, w, 3), dtype=np.uint8)
                cv2.putText(gradcam_overlay, "GradCAM processing...", (10, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        else:
            gradcam_overlay = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(gradcam_overlay, "GradCAM (activates on anomaly)", (10, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        
        canvas[h:, :w] = gradcam_overlay
        
        # ========== BOTTOM RIGHT: Info Panel ==========
        info_panel = np.zeros((h, w, 3), dtype=np.uint8)
        
        y_pos = 30
        cv2.putText(info_panel, "DETECTION PANEL", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        y_pos += 40
        cv2.putText(info_panel, f"Frame: {frame_idx} | Time: {frame_idx/fps:.1f}s", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Stage 1 scores
        y_pos += 30
        cv2.putText(info_panel, "[STAGE 1: UNSUPERVISED]", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 255), 1)
        
        if stage1_data:
            y_pos += 25
            score_color = (0, 0, 255) if is_anomaly else (0, 255, 0)
            cv2.putText(info_panel, f"Score: {stage1_data['combined_score']:.3f}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, score_color, 1)
            
            y_pos += 20
            cv2.putText(info_panel, f"Threshold: {threshold:.3f}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
            
            y_pos += 20
            cv2.putText(info_panel, f"Appearance: {stage1_data['appearance_score']:.3f}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
            
            y_pos += 18
            cv2.putText(info_panel, f"Motion: {stage1_data['motion_score']:.3f}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
            
            y_pos += 18
            cv2.putText(info_panel, f"Activity: {stage1_data['activity_score']:.3f}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
        
        # Stage 2 classification
        if is_anomaly and classification:
            y_pos += 40
            cv2.putText(info_panel, "[STAGE 2: CLASSIFICATION]", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
            
            y_pos += 30
            class_color = CLASS_COLORS.get(classification['class_name'], (255, 255, 255))
            cv2.putText(info_panel, f"Type: {classification['class_name']}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, class_color, 2)
            
            y_pos += 25
            cv2.putText(info_panel, f"Confidence: {classification['confidence']*100:.1f}%", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            y_pos += 20
            cv2.putText(info_panel, f"Severity: {classification['severity_name']}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Top predictions
            y_pos += 30
            cv2.putText(info_panel, "Top Predictions:", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 100), 1)
            
            probs = classification['probabilities']
            top_indices = np.argsort(probs)[-3:][::-1]
            
            for idx in top_indices:
                y_pos += 18
                class_name = CLASS_NAMES.get(idx, 'Unknown')
                prob = probs[idx] * 100
                cv2.putText(info_panel, f"{class_name}: {prob:.1f}%", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1)
        
        canvas[h:, w:] = info_panel
        
        return canvas
    
    def process_video(self, video_path, output_path, threshold_percentile=90, frame_skip=3):
        """Process video with hybrid pipeline and beautiful visualizations"""
        video_path = Path(video_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if not video_path.exists():
            print(f"❌ Video not found: {video_path}")
            return None
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"❌ Cannot open video: {video_path}")
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"\n{'='*80}")
        print(f"VIDEO: {video_path.name}")
        print(f"{'='*80}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Frames: {total_frames}")
        print(f"  Duration: {total_frames/fps:.2f}s")
        
        # PASS 1: Stage 1 Scanning
        print(f"\n{'='*80}")
        print("PASS 1: STAGE 1 ANOMALY SCANNING")
        print(f"{'='*80}")
        
        frame_idx = 0
        prev_gray = None
        all_scores = []
        frame_data = []
        
        pbar = tqdm(total=total_frames, desc="Stage 1 scanning")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if frame_idx % frame_skip == 0 and prev_gray is not None:
                score_data = self.compute_stage1_score(frame, prev_gray, gray)
                if score_data:
                    all_scores.append(score_data['combined_score'])
                    frame_data.append({
                        'frame_idx': frame_idx,
                        'timestamp': frame_idx / fps,
                        'score_data': score_data
                    })
            
            prev_gray = gray
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        
        if not all_scores:
            print("❌ No frames processed!")
            return None
        
        threshold = np.percentile(all_scores, threshold_percentile)
        suspicious_count = sum(1 for s in all_scores if s >= threshold)
        
        print(f"\n📊 Stage 1 Results:")
        print(f"   Threshold: {threshold:.4f} (top {100-threshold_percentile}%)")
        print(f"   Suspicious: {suspicious_count}/{len(all_scores)} frames ({100*suspicious_count/len(all_scores):.1f}%)")
        
        # PASS 2: Create Visualization
        print(f"\n{'='*80}")
        print("PASS 2: STAGE 2 CLASSIFICATION + VISUALIZATION")
        print(f"{'='*80}")
        
        cap = cv2.VideoCapture(str(video_path))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps/frame_skip, (width*2, height*2))
        
        frame_idx = 0
        processed_idx = 0
        current_classification = None
        anomaly_segments = []
        in_segment = False
        segment_start = None
        segment_classifications = []
        
        self.frame_buffer.clear()
        self.motion_buffer.clear()
        self.recent_classifications.clear()
        self.recent_anomalies.clear()
        
        pbar = tqdm(total=total_frames, desc="Creating visualization")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            is_anomaly = False
            stage1_data = None
            
            if processed_idx < len(frame_data):
                fd = frame_data[processed_idx]
                if fd['frame_idx'] == frame_idx:
                    stage1_data = fd['score_data']
                    is_anomaly_raw = stage1_data['combined_score'] >= threshold
                    
                    self.recent_anomalies.append(is_anomaly_raw)
                    is_anomaly = sum(self.recent_anomalies) >= 2
                    
                    # Add to Stage 2 buffer
                    small_frame = cv2.resize(frame, (224, 224))
                    pil_frame = Image.fromarray(cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB))
                    frame_tensor = self.stage2_transform(pil_frame)
                    
                    self.frame_buffer.append(frame_tensor)
                    self.motion_buffer.append(stage1_data['motion_features'])
                    
                    if is_anomaly:
                        classification = self.classify_with_gradcam()
                        if classification:
                            current_classification = classification
                            
                            if not in_segment:
                                in_segment = True
                                segment_start = frame_idx
                                segment_classifications = [classification]
                            else:
                                segment_classifications.append(classification)
                    else:
                        if in_segment:
                            if segment_classifications:
                                class_counts = {}
                                for clf in segment_classifications:
                                    cn = clf['class_name']
                                    if cn not in class_counts:
                                        class_counts[cn] = {'count': 0, 'clf': clf}
                                    class_counts[cn]['count'] += 1
                                
                                best_clf = max(class_counts.values(), key=lambda x: x['count'])['clf']
                                
                                anomaly_segments.append({
                                    'start_frame': segment_start,
                                    'end_frame': frame_idx - 1,
                                    'start_time': segment_start / fps,
                                    'end_time': (frame_idx - 1) / fps,
                                    'classification': {
                                        'class_id': best_clf['class_id'],
                                        'class_name': best_clf['class_name'],
                                        'confidence': best_clf['confidence'],
                                        'severity': best_clf['severity'],
                                        'severity_name': best_clf['severity_name']
                                    }
                                })
                            
                            in_segment = False
                            segment_start = None
                            segment_classifications = []
                            current_classification = None
                    
                    processed_idx += 1
            
            # Create visualization every processed frame
            if frame_idx % frame_skip == 0:
                viz_frame = self.create_visualization(
                    frame, stage1_data, is_anomaly, 
                    current_classification, frame_idx, fps, threshold
                )
                out.write(viz_frame)
            
            frame_idx += 1
            pbar.update(1)
        
        # Handle final segment
        if in_segment and segment_classifications:
            class_counts = {}
            for clf in segment_classifications:
                cn = clf['class_name']
                if cn not in class_counts:
                    class_counts[cn] = {'count': 0, 'clf': clf}
                class_counts[cn]['count'] += 1
            
            best_clf = max(class_counts.values(), key=lambda x: x['count'])['clf']
            
            anomaly_segments.append({
                'start_frame': segment_start,
                'end_frame': frame_idx - 1,
                'start_time': segment_start / fps,
                'end_time': (frame_idx - 1) / fps,
                'classification': {
                    'class_id': best_clf['class_id'],
                    'class_name': best_clf['class_name'],
                    'confidence': best_clf['confidence'],
                    'severity': best_clf['severity'],
                    'severity_name': best_clf['severity_name']
                }
            })
        
        pbar.close()
        cap.release()
        out.release()
        
        # Save results
        results = {
            'video': str(video_path),
            'output': str(output_path),
            'total_frames': total_frames,
            'processed_frames': len(frame_data),
            'threshold': float(threshold),
            'suspicious_frames': suspicious_count,
            'anomaly_segments': anomaly_segments
        }
        
        results_path = output_path.parent / f"{output_path.stem}_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Print summary
        print(f"\n{'='*80}")
        print("✅ PROCESSING COMPLETE!")
        print(f"{'='*80}")
        print(f"\n📹 Output: {output_path}")
        print(f"📄 Results: {results_path}")
        print(f"\n🚨 DETECTED {len(anomaly_segments)} ANOMALY SEGMENT(S):")
        
        for i, seg in enumerate(anomaly_segments, 1):
            cls = seg['classification']
            print(f"\n   Segment {i}:")
            print(f"     Time: {seg['start_time']:.1f}s - {seg['end_time']:.1f}s")
            print(f"     Duration: {seg['end_time'] - seg['start_time']:.1f}s")
            print(f"     Type: {cls['class_name']}")
            print(f"     Confidence: {cls['confidence']*100:.1f}%")
            print(f"     Severity: {cls['severity_name']}")
        
        return results

# =============================================================================
# MAIN
# =============================================================================
def main():
    print("\n" + "="*80)
    print("🚀 HYBRID ANOMALY DETECTION PIPELINE")
    print("="*80)
    print("\nFeatures:")
    print("  ✓ Stage 1: Unsupervised anomaly detection")
    print("  ✓ Stage 2: Supervised classification (activates on anomaly)")
    print("  ✓ GradCAM: Visual explanation of predictions")
    print("  ✓ Motion Heatmaps: High-activity region detection")
    print("  ✓ Detection Boxes: Human and motion tracking")
    print("  ✓ Beautiful 2x2 visualization layout")
    
    # Configuration
    STAGE1_MODEL_DIR = r"D:\anamoly\training_progress"
    STAGE2_MODEL_PATH = r"D:\anamoly\trained_models\stage2_final\best_overall_model.pth"
    VIDEO_PATH = r"D:\anamoly\ucf-crime\Fighting\Fighting013_x264.mp4"
    OUTPUT_PATH = r"D:\anamoly\hybrid_output\beautiful_viz.mp4"
    
    print(f"\n{'='*80}")
    print("CONFIGURATION")
    print(f"{'='*80}")
    print(f"  Stage 1 Model: {STAGE1_MODEL_DIR}")
    print(f"  Stage 2 Model: {STAGE2_MODEL_PATH}")
    print(f"  Input Video: {VIDEO_PATH}")
    print(f"  Output Video: {OUTPUT_PATH}")
    
    # Check paths
    if not Path(STAGE1_MODEL_DIR).exists():
        print(f"\n❌ Stage 1 model directory not found!")
        return
    
    if not Path(STAGE2_MODEL_PATH).exists():
        print(f"\n❌ Stage 2 model not found!")
        return
    
    if not Path(VIDEO_PATH).exists():
        print(f"\n❌ Video not found!")
        return
    
    # Settings
    print(f"\n⚙️ Detection Settings:")
    print(f"  1. Threshold: 90 (flag top 10%)")
    print(f"  2. Threshold: 85 (flag top 15%)")
    print(f"  3. Threshold: 80 (flag top 20%)")
    
    threshold_choice = input("\nSelect threshold [90]: ").strip()
    threshold_percentile = int(threshold_choice) if threshold_choice else 90
    threshold_percentile = max(70, min(95, threshold_percentile))
    
    frame_skip = input("Frame skip (1-10) [3]: ").strip()
    frame_skip = int(frame_skip) if frame_skip else 3
    frame_skip = max(1, min(10, frame_skip))
    
    print(f"\n▶️  Configuration:")
    print(f"   - Threshold: {threshold_percentile} (top {100-threshold_percentile}%)")
    print(f"   - Frame skip: {frame_skip}")
    print(f"   - Output: 2x2 grid with GradCAM + Motion + Detections")
    
    proceed = input("\nProceed? (y/n): ").lower().strip()
    if proceed != 'y':
        print("Cancelled.")
        return
    
    # Initialize pipeline
    start_time = time.time()
    
    pipeline = HybridAnomalyPipeline(
        stage1_model_dir=STAGE1_MODEL_DIR,
        stage2_model_path=STAGE2_MODEL_PATH,
        device='cpu'
    )
    
    # Process video
    results = pipeline.process_video(
        video_path=VIDEO_PATH,
        output_path=OUTPUT_PATH,
        threshold_percentile=threshold_percentile,
        frame_skip=frame_skip
    )
    
    elapsed = time.time() - start_time
    
    if results:
        print(f"\n⏱️  Total time: {elapsed/60:.1f} minutes")
        print(f"\n🎉 SUCCESS!")
        print(f"\n📊 Visualization Includes:")
        print(f"   ✓ Top-Left: Original with detection boxes")
        print(f"   ✓ Top-Right: Motion heatmap with activity boxes")
        print(f"   ✓ Bottom-Left: GradCAM focus regions (on anomaly)")
        print(f"   ✓ Bottom-Right: Real-time detection panel")
        print(f"\n🔊 Watch the output video to see the complete analysis!")
    else:
        print(f"\n❌ Processing failed!")

if __name__ == "__main__":
    main()

