#!/usr/bin/env python
# coding: utf-8

# In[10]:


# hybrid_pipeline_with_improved_stage2.py
# =============================================================================
# COMPLETE OPTIMIZED HYBRID PIPELINE - Stage 2 (ImprovedClassifierSmall) w/ Grad-CAM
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

# =============================================================================
# NEW STAGE 2: ImprovedClassifierSmall (from finetune_stage2_fixed.py) +
# Grad-CAM hooks (ResNet layer4)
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
        x = motion_features.reshape(B * S, D)
        x = self.net(x)
        return x.view(B, S, -1)

class CrossModalFusion(nn.Module):
    def __init__(self, spatial_dim=512, motion_dim=128):
        super().__init__()
        self.spatial_proj = nn.Linear(spatial_dim, 256)
        self.motion_proj = nn.Linear(motion_dim, 256)
        self.fusion = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, spatial_dim)
        )
        self.gate = nn.Sequential(nn.Linear(spatial_dim * 2, spatial_dim), nn.Sigmoid())

    def forward(self, spatial_feat, motion_feat):
        sp2 = self.spatial_proj(spatial_feat)
        mo2 = self.motion_proj(motion_feat)
        fused = self.fusion(torch.cat([sp2, mo2], dim=-1))
        gate = self.gate(torch.cat([spatial_feat, fused], dim=-1))
        return spatial_feat * gate + fused * (1 - gate)

class TemporalAttention(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x):
        weights = self.attention(x)  # [B,S,1]
        weights = F.softmax(weights, dim=1)
        attended = (x * weights).sum(dim=1)
        return attended

class ImprovedClassifierSmall(nn.Module):
    def __init__(self, num_classes=7, dropout=0.4):
        super().__init__()
        # ResNet18 backbone (pretrained)
        resnet = models.resnet18(pretrained=True)
        # keep up to layer4 (remove avgpool & fc)
        self.spatial_encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)

        # freeze early layers
        for i, child in enumerate(self.spatial_encoder.children()):
            if i < 6:
                for p in child.parameters():
                    p.requires_grad = False

        spatial_dim = 512
        self.motion_encoder = MotionEncoder(hidden_dim=128)
        self.fusion = CrossModalFusion(spatial_dim, 128)
        self.temporal_attention = TemporalAttention(dim=spatial_dim)

        # classifier heads (names kept same as training script)
        self.classifier = nn.Sequential(
            nn.Linear(spatial_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

        self.severity_head = nn.Sequential(nn.Linear(spatial_dim, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 3))
        self.confidence_head = nn.Sequential(nn.Linear(spatial_dim, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())

        # Grad-CAM helpers (not parameters)
        self.feature_maps = None
        self.gradients = None

    def activations_hook(self, grad):
        self.gradients = grad

    def forward(self, frames, motion, return_cam=False):
        """
        frames: [B, S, C, H, W]
        motion: [B, S, D]
        return_cam: if True, save feature maps and hook gradients for Grad-CAM
        """
        B, S, C, H, W = frames.shape
        # Flatten batch+seq for spatial encoder
        x = frames.view(B * S, C, H, W)                # [B*S, C, H, W]
        spatial = self.spatial_encoder(x)               # [B*S, 512, h, w]

        if return_cam:
            # Keep full-resolution convolutional feature maps for Grad-CAM
            # Register gradient hook on the tensor so we can capture gradients on backward
            self.feature_maps = spatial
            # ensure gradients will be captured: spatial is a tensor in computation graph
            self.feature_maps.register_hook(self.activations_hook)

        # Pool spatial -> [B, S, 512]
        spatial = self.spatial_pool(spatial).view(B, S, -1)

        # Motion
        motion_enc = self.motion_encoder(motion)        # [B, S, 128]

        # Fusion and temporal aggregation
        fused = self.fusion(spatial, motion_enc)        # [B, S, 512]
        pooled = self.temporal_attention(fused)         # [B, 512]

        return {
            "logits": self.classifier(pooled),
            "severity": self.severity_head(pooled),
            "confidence": self.confidence_head(pooled),
            "pooled_features": pooled  # useful for debugging / further uses
        }

    def get_gradcam(self):
        """
        Compute Grad-CAM heatmap from stored feature_maps and gradients.
        Returns: HxW numpy array normalized to [0,1] or None if unavailable.
        """
        if self.gradients is None or self.feature_maps is None:
            return None
        # gradients: same shape as feature_maps = [B*S, C, h, w]
        # For visualization we average over batch dimension (if B*S>1 we'll average)
        grads = self.gradients   # Tensor [B*S, C, h, w] or [B*S, C, h, w]? Hook gives same shape as tensor passed in
        fmap = self.feature_maps # Tensor [B*S, C, h, w]

        # Compute channel-wise mean of gradients: shape [C]
        pooled_gradients = torch.mean(grads, dim=[0, 2, 3])  # [C]
        # Multiply each channel in the feature map by the corresponding gradient importance
        # operate inplace on a copy to avoid modifying stored tensor used elsewhere
        fmap_copy = fmap.clone().detach()                     # [B*S, C, h, w]
        for i in range(pooled_gradients.shape[0]):
            fmap_copy[:, i, :, :] *= pooled_gradients[i]

        # Average channels and then average over batch dimension
        heatmap = torch.mean(fmap_copy, dim=1)                # [B*S, h, w]
        heatmap = torch.mean(heatmap, dim=0)                  # [h, w]
        heatmap = F.relu(heatmap)
        if torch.max(heatmap) == 0:
            return None
        heatmap /= (torch.max(heatmap) + 1e-8)
        return heatmap.detach().cpu().numpy()

# Keep your original CLASS_NAMES and COLORS (unchanged)
CLASS_NAMES = {0:'Fighting',1:'Arson',2:'Robbery',3:'Explosion',4:'Accident',5:'Shooting',6:'Vandalism',7:'Normal'}
CLASS_COLORS = {'Fighting':(0,0,255),'Arson':(0,100,255),'Robbery':(0,165,255),'Explosion':(0,0,200),
                'Accident':(0,255,255),'Shooting':(128,0,128),'Vandalism':(255,0,255),'Normal':(0,255,0)}

# =============================================================================
# OPTIMIZED PIPELINE (original, but load new Stage2)
# =============================================================================
class HybridAnomalyPipeline:
    def __init__(self, stage1_model_dir, stage2_model_path, device='cpu'):
        self.device = torch.device(device)
        print("="*80)
        print("🚀 OPTIMIZED HYBRID PIPELINE - Stage 2 (ImprovedClassifierSmall) w/ Grad-CAM")
        print("="*80)

        print("\n[STAGE 1] Loading...")
        self.load_stage1(stage1_model_dir)
        print("\n[STAGE 2] Loading...")
        self.load_stage2(stage2_model_path)

        self.pipeline_state = "NORMAL"
        self.anomaly_cooldown = 0
        self.cooldown_threshold = 5
        print("\n✅ READY!\n" + "="*80)

    def load_stage1(self, model_dir):
        self.index = faiss.read_index(os.path.join(model_dir, "knn_index.index"))
        with open(os.path.join(model_dir, "scaler.pkl"), 'rb') as f:
            self.scaler = pickle.load(f)
        with open(os.path.join(model_dir, "pca.pkl"), 'rb') as f:
            self.pca = pickle.load(f)
        with open(os.path.join(model_dir, "motion_scaler.pkl"), 'rb') as f:
            self.motion_scaler = pickle.load(f)
        self.motion_stats = np.load(os.path.join(model_dir, "motion_statistics.npy"), allow_pickle=True).item()
        with open(os.path.join(model_dir, "model_config.pkl"), 'rb') as f:
            self.config = pickle.load(f)

        self.vit_model = timm.create_model('vit_large_patch16_224', pretrained=True)
        self.vit_model.eval().to(self.device)
        self.stage1_transform = T.Compose([T.Resize((224,224)),T.ToTensor(),
                                           T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')
        print(f"   ✓ Stage 1 loaded ({self.index.ntotal} samples)")

    def load_stage2(self, model_path):
        # instantiate the exact architecture used in finetuning
        self.stage2_model = ImprovedClassifierSmall(num_classes=7).to(self.device)

        # load checkpoint saved by finetune script (best_finetuned.pth)
        checkpoint = torch.load(model_path, map_location=self.device)
        # checkpoint may have different keys; most finetune saved dict has "model_state_dict"
        if "model_state_dict" in checkpoint:
            self.stage2_model.load_state_dict(checkpoint["model_state_dict"])
        elif "state_dict" in checkpoint:
            self.stage2_model.load_state_dict(checkpoint["state_dict"])
        else:
            # try direct load (if file contains raw state dict)
            try:
                self.stage2_model.load_state_dict(checkpoint)
            except Exception as e:
                raise RuntimeError(f"Unable to load stage2 weights from {model_path}: {e}")

        self.stage2_model.eval()
        self.stage2_transform = T.Compose([T.Resize((224,224)),T.ToTensor(),
                                           T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
        self.seq_len = 8
        self.frame_buffer = deque(maxlen=self.seq_len)
        self.motion_buffer = deque(maxlen=self.seq_len)
        self.recent_classifications = deque(maxlen=5)
        print(f"   ✓ Stage 2 loaded (weights: {os.path.basename(model_path)})")

    def compute_stage1_score(self, frame, prev_gray, curr_gray):
        try:
            # ViT features
            img_tensor = self.stage1_transform(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(self.device)
            with torch.no_grad():
                vit_feat = self.vit_model.forward_features(img_tensor)[:, 0, :].cpu().numpy()[0]

            # Optical flow
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])

            # Human detection
            faces = self.face_cascade.detectMultiScale(curr_gray, 1.1, 4)
            bodies = self.body_cascade.detectMultiScale(curr_gray, 1.1, 4)
            human_mask = np.zeros_like(curr_gray, dtype=bool)
            for (x,y,w,h) in list(faces) + list(bodies):
                human_mask[y:y+h, x:x+w] = True

            human_motion = mag[human_mask] if human_mask.sum() > 0 else mag.flatten()
            bg_motion = mag[~human_mask] if human_mask.sum() > 0 else mag.flatten()

            # 30D motion features
            motion_feat = np.array([
                np.mean(mag), np.std(mag), np.max(mag), np.percentile(mag,90), np.percentile(mag,50), np.percentile(mag,10),
                np.mean(ang), np.std(ang), np.sum(np.abs(ang-np.pi))/ang.size,
                np.std(ang[mag>np.percentile(mag,75)]) if np.any(mag>np.percentile(mag,75)) else 0,
                np.percentile(ang,25), np.percentile(ang,75),
                np.mean(human_motion) if len(human_motion)>0 else 0, np.std(human_motion) if len(human_motion)>0 else 0,
                np.mean(bg_motion) if len(bg_motion)>0 else 0,
                (np.mean(human_motion)/(np.mean(bg_motion)+1e-8)) if len(bg_motion)>0 else 1,
                human_mask.sum()/mag.size, len(faces)+len(bodies),
                np.std(np.mean(mag,axis=0)), np.std(np.mean(mag,axis=1)),
                np.mean(mag[:mag.shape[0]//2])/(np.mean(mag[mag.shape[0]//2:])+1e-8),
                np.mean(mag[:,:mag.shape[1]//2])/(np.mean(mag[:,mag.shape[1]//2:])+1e-8),
                np.percentile(mag,75), np.percentile(mag,25), np.sum(mag>np.percentile(mag,95))/mag.size,
                np.sum(mag>2*np.mean(mag))/mag.size,
                np.mean(mag[mag>np.mean(mag)]) if np.any(mag>np.mean(mag)) else 0,
                np.max(mag)/(np.mean(mag)+1e-8), np.sum(mag>3*np.std(mag))/mag.size, np.std(mag)*np.mean(mag)
            ])

            # Scores
            vit_scaled = self.scaler.transform(vit_feat.reshape(1,-1))
            vit_pca = self.pca.transform(vit_scaled)
            vit_pca = np.ascontiguousarray(vit_pca.astype('float32'))
            faiss.normalize_L2(vit_pca)
            distances, _ = self.index.search(vit_pca, self.config['k'])
            appearance_score = distances[0].mean()

            motion_scaled = self.motion_scaler.transform(motion_feat.reshape(1,-1))[0]
            motion_deviations = np.abs(motion_scaled - self.motion_stats['mean'])/(self.motion_stats['std']+1e-8)
            motion_score = np.mean(motion_deviations)

            activity_score = np.mean([motion_feat[0],motion_feat[2],motion_feat[12],
                                      motion_deviations[0],motion_deviations[12],motion_deviations[24]])

            combined = 0.4*appearance_score + 0.3*motion_score + 0.3*activity_score

            return {'combined_score':float(combined),'appearance_score':float(appearance_score),
                    'motion_score':float(motion_score),'activity_score':float(activity_score),
                    'motion_features':motion_feat,'flow_magnitude':mag,'flow_angle':ang,
                    'faces':faces,'bodies':bodies,'human_mask':human_mask}
        except Exception as e:
            print(f"Stage1 compute error: {e}")
            return None

    def classify_with_gradcam(self):
        if len(self.frame_buffer) < self.seq_len:
            return None
        try:
            frames = torch.stack(list(self.frame_buffer)).unsqueeze(0).to(self.device)  # [1,S,C,H,W]
            # Request gradients for input so Grad-CAM can flow
            frames.requires_grad = True

            motions = np.stack(list(self.motion_buffer))
            motions = (motions - motions.mean())/(motions.std()+1e-6)
            motions = torch.tensor(motions, dtype=torch.float32).unsqueeze(0).to(self.device)  # [1,S,D]

            self.stage2_model.zero_grad()
            outputs = self.stage2_model(frames, motions, return_cam=True)
            probs = F.softmax(outputs['logits'], dim=1)
            pred_class = probs.argmax(dim=1).item()
            confidence = probs.max(dim=1)[0].item()
            sev = F.softmax(outputs['severity'], dim=1).argmax(dim=1).item()

            # Backprop on the predicted logit to populate gradients on feature maps
            outputs['logits'][0, pred_class].backward(retain_graph=True)
            gradcam = self.stage2_model.get_gradcam()

            classification = {'class_id':pred_class,'class_name':CLASS_NAMES.get(pred_class,'Unknown'),
                              'confidence':float(confidence),'severity':int(sev),
                              'severity_name':['Low','Medium','High'][sev] if 0<=sev<3 else 'Unknown',
                              'probabilities':probs[0].detach().cpu().numpy(),
                              'gradcam':gradcam,'attention_weights':None}

            self.recent_classifications.append(classification)
            if len(self.recent_classifications) >= 3:
                class_votes = {}
                for clf in self.recent_classifications:
                    cn = clf['class_name']
                    if cn not in class_votes:
                        class_votes[cn] = {'count':0,'classification':clf}
                    class_votes[cn]['count'] += 1
                return max(class_votes.items(), key=lambda x:x[1]['count'])[1]['classification']
            return classification
        except Exception as e:
            print(f"Stage 2 error: {e}")
            return None

    def update_pipeline_state(self, is_anomaly_raw):
        if is_anomaly_raw:
            if self.pipeline_state == "NORMAL":
                self.pipeline_state = "ANOMALY_DETECTED"
                print(f"\n⚠️  ANOMALY - Activating Stage 2")
            self.anomaly_cooldown = 0
        else:
            if self.pipeline_state != "NORMAL":
                self.anomaly_cooldown += 1
                if self.anomaly_cooldown >= self.cooldown_threshold:
                    self.pipeline_state = "NORMAL"
                    self.frame_buffer.clear()
                    self.motion_buffer.clear()
                    self.recent_classifications.clear()
                    print(f"\n✓ NORMAL - Stage 2 deactivated")
        return self.pipeline_state != "NORMAL"

    def create_visualization(self, frame, stage1_data, is_anomaly, classification, frame_idx, fps, threshold):
        h, w = frame.shape[:2]
        canvas = np.zeros((h*2, w*2, 3), dtype=np.uint8)

        # TOP LEFT: Original + detections
        frame_viz = frame.copy()
        if stage1_data:
            for (x,y,wb,hb) in stage1_data['faces']:
                cv2.rectangle(frame_viz,(x,y),(x+wb,y+hb),(0,255,0),2)
            for (x,y,wb,hb) in stage1_data['bodies']:
                cv2.rectangle(frame_viz,(x,y),(x+wb,y+hb),(255,0,0),2)

        if is_anomaly:
            cv2.rectangle(frame_viz,(0,0),(w-1,h-1),(0,0,255),5)
            status_text = f"ANOMALY [{self.pipeline_state}]"
            status_color = (0,0,255)
        else:
            cv2.rectangle(frame_viz,(0,0),(w-1,h-1),(0,255,0),3)
            status_text = "NORMAL [Stage 1 Only]"
            status_color = (0,255,0)
        cv2.rectangle(frame_viz,(0,0),(w,50),(0,0,0),-1)
        cv2.putText(frame_viz,status_text,(10,35),cv2.FONT_HERSHEY_SIMPLEX,0.6,status_color,2)
        canvas[:h,:w] = frame_viz

        # TOP RIGHT: Motion heatmap
        if stage1_data and stage1_data['flow_magnitude'] is not None:
            mag = stage1_data['flow_magnitude']
            mag_norm = cv2.normalize(mag,None,0,255,cv2.NORM_MINMAX)
            mag_colored = cv2.applyColorMap(mag_norm.astype(np.uint8),cv2.COLORMAP_JET)
            mag_colored = cv2.resize(mag_colored,(w,h))
            cv2.rectangle(mag_colored,(0,0),(w,40),(0,0,0),-1)
            cv2.putText(mag_colored,"Motion Heatmap",(10,28),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        else:
            mag_colored = np.zeros((h,w,3),dtype=np.uint8)
        canvas[:h,w:] = mag_colored

        # BOTTOM LEFT: GradCAM (only if anomaly)
        if is_anomaly and classification and classification.get('gradcam') is not None:
            try:
                frame_small = cv2.resize(frame,(224,224))
                heatmap = classification['gradcam']
                if heatmap.ndim > 2:
                    heatmap = heatmap.squeeze()
                heatmap = cv2.resize(heatmap,(224,224))
                heatmap = np.maximum(heatmap,0)
                if heatmap.max() > 0:
                    heatmap = heatmap/heatmap.max()
                heatmap = np.uint8(255*heatmap)
                if heatmap.ndim != 2:
                    heatmap = heatmap[:,:,0] if heatmap.ndim==3 else heatmap.flatten()[:224*224].reshape(224,224)
                heatmap_colored = cv2.applyColorMap(heatmap,cv2.COLORMAP_JET)
                gradcam_overlay = cv2.addWeighted(frame_small,0.6,heatmap_colored,0.4,0)
                gradcam_overlay = cv2.resize(gradcam_overlay,(w,h))
                cv2.rectangle(gradcam_overlay,(0,0),(w,40),(0,0,0),-1)
                cv2.putText(gradcam_overlay,"GradCAM",(10,28),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
            except:
                gradcam_overlay = np.zeros((h,w,3),dtype=np.uint8)
        else:
            gradcam_overlay = np.zeros((h,w,3),dtype=np.uint8)
            msg = "Stage 2 INACTIVE" if not is_anomaly else "Buffering..."
            cv2.putText(gradcam_overlay,msg,(10,h//2),cv2.FONT_HERSHEY_SIMPLEX,0.5,(100,100,100),1)
        canvas[h:,:w] = gradcam_overlay

        # BOTTOM RIGHT: Info panel
        info = np.zeros((h, w, 3), dtype=np.uint8)
        y = 40

        cv2.putText(info, "DETECTION PANEL", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 3)

        y += 45
        cv2.putText(info, f"Frame: {frame_idx}   Time: {frame_idx/fps:.1f}s",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.2, (200, 200, 200), 2)

        y += 40
        state_color = (255, 80, 80) if self.pipeline_state != "NORMAL" else (80, 255, 80)
        cv2.putText(info, f"State: {self.pipeline_state}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.23, state_color, 2)

        # Stage 1
        y += 50
        cv2.putText(info, "[ STAGE 1 ]", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 200, 255), 2)

        if stage1_data:
            y += 40
            score_color = (0, 0, 255) if is_anomaly else (0, 255, 0)
            cv2.putText(info, f"Score: {stage1_data['combined_score']:.3f}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, score_color, 2)

            y += 35
            cv2.putText(info, f"Threshold: {threshold:.3f}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 2)

        # Stage 2
        if is_anomaly and classification:
            y += 55
            cv2.putText(info, "[ STAGE 2 : ACTIVE ]", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 2)

            y += 45
            cls_color = CLASS_COLORS.get(classification['class_name'], (255,255,255))
            cv2.putText(info, f"Type: {classification['class_name']}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, cls_color, 3)

            y += 35
            cv2.putText(info, f"Confidence: {classification['confidence']*100:.1f}%",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            y += 35
            cv2.putText(info, f"Severity: {classification['severity_name']}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # Top predictions
            y += 50
            cv2.putText(info, "Top Predictions:", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,100), 2)

            probs = classification['probabilities']
            top_idx = np.argsort(probs)[-3:][::-1]
            for idx in top_idx:
                y += 35
                cv2.putText(info,
                            f"{CLASS_NAMES[idx]}: {probs[idx]*100:.1f}%",
                            (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (220,220,220), 2)

        canvas[h:, w:] = info
        return canvas

    def process_video(self, video_path, output_path, threshold_percentile=90, frame_skip=3):
        video_path = Path(video_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if not video_path.exists():
            print(f"❌ Video not found")
            return None

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"❌ Cannot open video")
            return None

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"\n{'='*80}")
        print(f"VIDEO: {video_path.name}")
        print(f"{'='*80}")
        print(f"Resolution: {width}x{height} | FPS: {fps:.2f} | Frames: {total_frames}")

        # PASS 1: Stage 1 scanning
        print(f"\n{'='*80}")
        print("PASS 1: STAGE 1 SCANNING")
        print(f"{'='*80}")

        frame_idx = 0
        prev_gray = None
        all_scores = []
        frame_data = []

        pbar = tqdm(total=total_frames, desc="Stage 1")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame_idx % frame_skip == 0 and prev_gray is not None:
                score_data = self.compute_stage1_score(frame, prev_gray, gray)
                if score_data:
                    all_scores.append(score_data['combined_score'])
                    frame_data.append({'frame_idx':frame_idx,'timestamp':frame_idx/fps,'score_data':score_data})
            prev_gray = gray
            frame_idx += 1
            pbar.update(1)
        pbar.close()
        cap.release()

        if not all_scores:
            print("❌ No frames processed")
            return None

        threshold = np.percentile(all_scores, threshold_percentile)
        suspicious_count = sum(1 for s in all_scores if s >= threshold)
        print(f"\n📊 Threshold: {threshold:.4f} | Suspicious: {suspicious_count}/{len(all_scores)} ({100*suspicious_count/len(all_scores):.1f}%)")

        # PASS 2: Visualization + Stage 2
        print(f"\n{'='*80}")
        print("PASS 2: VISUALIZATION + STAGE 2 (on anomalies)")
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
        self.pipeline_state = "NORMAL"
        self.anomaly_cooldown = 0

        pbar = tqdm(total=total_frames, desc="Creating output")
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
                    is_anomaly = self.update_pipeline_state(is_anomaly_raw)

                    # Add to Stage 2 buffer (ONLY if anomaly)
                    if is_anomaly:
                        small_frame = cv2.resize(frame, (224, 224))
                        pil_frame = Image.fromarray(cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB))
                        frame_tensor = self.stage2_transform(pil_frame)
                        self.frame_buffer.append(frame_tensor)
                        self.motion_buffer.append(stage1_data['motion_features'])

                        # Classify with Stage 2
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
                        # Normal frame - end segment if needed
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

            best_clf = max(class_counts.values(), key=lambda x: x[1]['count'] if isinstance(x, tuple) else x['count'])['clf'] if False else max(class_counts.values(), key=lambda x:x['count'])['clf']
            # The above line ensures compatibility with the structure
            best_clf = max(class_counts.values(), key=lambda x:x['count'])['clf']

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
    print("🚀 OPTIMIZED HYBRID ANOMALY DETECTION PIPELINE (IMPROVED STAGE 2)")
    print("="*80)
    print("\nFeatures:")
    print("  ✓ Stage 1: Runs continuously (unsupervised)")
    print("  ✓ Stage 2: Activates ONLY on anomalies (supervised, ImprovedClassifierSmall)")
    print("  ✓ GradCAM: Visual explanations from ResNet layer4 during anomalies")
    print("  ✓ Automatic deactivation: Returns to normal after 5 frames")

    # Configuration
    STAGE1_MODEL_DIR = r"D:\anamoly\training_progress"
    STAGE2_MODEL_PATH = r"D:\anamoly\trained_models\stage2_enhanced\best_finetuned.pth"
    VIDEO_PATH = r"D:\anamoly\ucf-crime\Fighting\Fighting020_x264.mp4"
    OUTPUT_PATH = r"D:\anamoly\hybrid_output\test_optimized_fight.mp4"

    print(f"\n{'='*80}")
    print("CONFIGURATION")
    print(f"{'='*80}")
    print(f"  Stage 1: {STAGE1_MODEL_DIR}")
    print(f"  Stage 2: {STAGE2_MODEL_PATH}")
    print(f"  Input: {VIDEO_PATH}")
    print(f"  Output: {OUTPUT_PATH}")

    # Check paths
    if not Path(STAGE1_MODEL_DIR).exists():
        print(f"\n❌ Stage 1 model directory not found!")
        return

    if not Path(STAGE2_MODEL_PATH).exists():
        print(f"\n❌ Stage 2 model not found! Expected: {STAGE2_MODEL_PATH}")
        return

    if not Path(VIDEO_PATH).exists():
        print(f"\n❌ Video not found! Expected: {VIDEO_PATH}")
        return

    # Settings
    print(f"\n⚙️ Detection Settings:")
    print(f"  1. Threshold: 90 (flag top 10% - strict)")
    print(f"  2. Threshold: 85 (flag top 15% - balanced)")
    print(f"  3. Threshold: 80 (flag top 20% - sensitive)")

    threshold_choice = input("\nSelect threshold [90]: ").strip()
    threshold_percentile = int(threshold_choice) if threshold_choice else 90
    threshold_percentile = max(70, min(95, threshold_percentile))

    frame_skip = input("Frame skip (1-10) [3]: ").strip()
    frame_skip = int(frame_skip) if frame_skip else 3
    frame_skip = max(1, min(10, frame_skip))

    print(f"\n▶️  Configuration:")
    print(f"   - Threshold: {threshold_percentile} (top {100-threshold_percentile}%)")
    print(f"   - Frame skip: {frame_skip}")
    print(f"   - Stage 2 activates: ONLY on anomalies")
    print(f"   - Cooldown: 5 frames to return to normal")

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
        print(f"\n📊 Pipeline Behavior:")
        print(f"   ✓ Stage 1 ran on ALL frames")
        print(f"   ✓ Stage 2 activated ONLY during {len(results['anomaly_segments'])} anomaly segments")
        print(f"   ✓ Automatic transitions: NORMAL ↔ ANOMALY_DETECTED")
        print(f"\n🔊 Watch the output video to see Stage 2 activation in real-time!")
    else:
        print(f"\n❌ Processing failed!")

if __name__ == "__main__":
    main()


# In[ ]:




