#!/usr/bin/env python
# coding: utf-8

# In[5]:


# FIX FOR OPENMP ERROR
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import torch
import timm
import torchvision.transforms as T
from PIL import Image
import cv2
import glob
from tqdm import tqdm
import pickle

"""
STEP 1: FEATURE EXTRACTION ONLY

Extracts features and saves them to disk.
If this completes, you NEVER need to run it again!

Output:
- vit_features.npy
- motion_features.npy
- extraction_info.pkl
"""

def extract_all_features(keyframe_base, output_dir, vit_model='large', device='cpu'):
    """
    Extract features from all videos and save to disk
    """
    print("="*80)
    print("STEP 1: FEATURE EXTRACTION")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if already done
    vit_path = os.path.join(output_dir, "vit_features.npy")
    motion_path = os.path.join(output_dir, "motion_features.npy")
    
    if os.path.exists(vit_path) and os.path.exists(motion_path):
        print("\n✅ Features already extracted!")
        print(f"   Found: {vit_path}")
        print(f"   Found: {motion_path}")
        
        proceed = input("\nRe-extract features? (y/n) [n]: ").strip().lower()
        if proceed != 'y':
            # Load and show info
            vit_feat = np.load(vit_path)
            motion_feat = np.load(motion_path)
            print(f"\n   Loaded ViT features: {vit_feat.shape}")
            print(f"   Loaded Motion features: {motion_feat.shape}")
            return vit_feat, motion_feat
    
    # Load ViT model
    print(f"\n[1/3] Loading ViT-{vit_model}...")
    
    if vit_model == 'huge':
        model_name = 'vit_huge_patch14_224'
    elif vit_model == 'large':
        model_name = 'vit_large_patch16_224'
    else:
        model_name = 'vit_base_patch16_224'
    
    model = timm.create_model(model_name, pretrained=True)
    model.eval().to(device)
    print(f"   ✓ {model_name} loaded")
    
    # Transform
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    
    # Human detectors
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    body_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_fullbody.xml'
    )
    
    # Extract features
    print(f"\n[2/3] Extracting features from videos...")
    
    video_folders = [f.path for f in os.scandir(keyframe_base) if f.is_dir()]
    print(f"   Found {len(video_folders)} videos")
    
    all_vit_features = []
    all_motion_features = []
    
    for vid_folder in tqdm(video_folders, desc="Processing"):
        img_files = sorted(glob.glob(os.path.join(vid_folder, "*.jpg")))
        
        if len(img_files) < 2:
            continue
        
        for i in range(len(img_files) - 1):
            try:
                # ViT features
                img = Image.open(img_files[i]).convert("RGB")
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    features = model.forward_features(img_tensor)
                    vit_feat = features[:, 0, :].cpu().numpy()[0]
                
                all_vit_features.append(vit_feat)
                
                # Motion features
                frame1 = cv2.imread(img_files[i], cv2.IMREAD_GRAYSCALE)
                frame2 = cv2.imread(img_files[i+1], cv2.IMREAD_GRAYSCALE)
                
                flow = cv2.calcOpticalFlowFarneback(
                    frame1, frame2, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                
                # Human detection
                faces = face_cascade.detectMultiScale(frame1, 1.1, 4)
                bodies = body_cascade.detectMultiScale(frame1, 1.1, 4)
                
                human_mask = np.zeros_like(frame1, dtype=bool)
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
                    np.std(ang[mag > np.percentile(mag, 75)]),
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
                    np.mean(mag[mag > np.mean(mag)]),
                    np.max(mag) / (np.mean(mag) + 1e-8),
                    np.sum(mag > 3 * np.std(mag)) / mag.size,
                    np.std(mag) * np.mean(mag)
                ])
                
                all_motion_features.append(motion_feat)
                
            except Exception as e:
                print(f"\n   ⚠ Error: {str(e)[:50]}")
                continue
    
    # Convert to arrays
    vit_features = np.array(all_vit_features, dtype='float32')
    motion_features = np.array(all_motion_features, dtype='float32')
    
    print(f"\n   ✓ ViT features: {vit_features.shape}")
    print(f"   ✓ Motion features: {motion_features.shape}")
    
    # Save to disk
    print(f"\n[3/3] Saving features to disk...")
    np.save(vit_path, vit_features)
    np.save(motion_path, motion_features)
    
    # Save info
    info = {
        'vit_model': vit_model,
        'n_samples': len(vit_features),
        'vit_dim': vit_features.shape[1],
        'motion_dim': motion_features.shape[1],
        'video_folders': len(video_folders)
    }
    
    with open(os.path.join(output_dir, "extraction_info.pkl"), 'wb') as f:
        pickle.dump(info, f)
    
    print(f"   ✓ Saved: {vit_path}")
    print(f"   ✓ Saved: {motion_path}")
    print(f"   ✓ Saved: extraction_info.pkl")
    
    print("\n" + "="*80)
    print("✅ STEP 1 COMPLETE!")
    print("="*80)
    print(f"\n   You can now run Step 2 (k-NN building)")
    print(f"   Features are saved - no need to re-extract!")
    
    return vit_features, motion_features


# ============================================
# MAIN
# ============================================

if __name__ == "__main__":
    
    print("\n" + "="*80)
    print("STEP 1: FEATURE EXTRACTION")
    print("="*80)
    
    KEYFRAME_BASE = r"D:\anamoly\keyframes_normal"
    OUTPUT_DIR = r"D:\anamoly\training_progress"
    
    print(f"\nConfiguration:")
    print(f"  Input: {KEYFRAME_BASE}")
    print(f"  Output: {OUTPUT_DIR}")
    
    print(f"\nViT Model:")
    print(f"  base  - Fastest (15 min)")
    print(f"  large - Best quality (1 hour) [RECOMMENDED]")
    print(f"  huge  - Highest quality (2 hours)")
    
    vit_choice = input("\nSelect [large]: ").strip().lower()
    if not vit_choice:
        vit_choice = 'large'
    
    proceed = input("\nProceed? (y/n): ").lower().strip()
    
    if proceed == 'y':
        vit_features, motion_features = extract_all_features(
            keyframe_base=KEYFRAME_BASE,
            output_dir=OUTPUT_DIR,
            vit_model=vit_choice,
            device='cpu'
        )
        
        print("\n🎉 Step 1 complete!")
        print("\n📝 Next: Run step2_build_index.py")
    else:
        print("\nCancelled.")


# In[6]:


# FIX FOR OPENMP ERROR
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import faiss
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from tqdm import tqdm

"""
STEP 2: BUILD k-NN INDEX

Uses saved features from Step 1.
Builds and saves k-NN index.

Input: vit_features.npy, motion_features.npy
Output: knn_index.index, scaler.pkl, pca.pkl, motion_scaler.pkl, motion_stats.npy
"""

def build_index(feature_dir, output_dir, compress_dim=128):
    """
    Build k-NN index from saved features
    """
    print("="*80)
    print("STEP 2: BUILD k-NN INDEX")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if already done
    index_path = os.path.join(output_dir, "knn_index.index")
    if os.path.exists(index_path):
        print("\n✅ Index already built!")
        proceed = input("\nRebuild index? (y/n) [n]: ").strip().lower()
        if proceed != 'y':
            print("   Skipping to Step 3...")
            return
    
    # Load features
    print(f"\n[1/5] Loading saved features...")
    vit_path = os.path.join(feature_dir, "vit_features.npy")
    motion_path = os.path.join(feature_dir, "motion_features.npy")
    
    if not os.path.exists(vit_path):
        print(f"\n❌ ERROR: {vit_path} not found!")
        print("   Please run Step 1 first!")
        return
    
    vit_features = np.load(vit_path)
    motion_features = np.load(motion_path)
    
    print(f"   ✓ ViT features: {vit_features.shape}")
    print(f"   ✓ Motion features: {motion_features.shape}")
    
    # Build k-NN index
    print(f"\n[2/5] Processing ViT features...")
    
    # Standardize
    print(f"   Standardizing...")
    scaler = StandardScaler()
    vit_scaled = scaler.fit_transform(vit_features)
    
    # PCA
    print(f"   PCA compression {vit_features.shape[1]}D → {compress_dim}D...")
    pca = PCA(n_components=compress_dim, whiten=True, random_state=42)
    vit_pca = pca.fit_transform(vit_scaled)
    
    explained_var = pca.explained_variance_ratio_.sum()
    print(f"   ✓ Preserved {explained_var*100:.2f}% variance")
    
    # Normalize for FAISS
    print(f"   Normalizing...")
    vit_pca = np.ascontiguousarray(vit_pca.astype('float32'))
    faiss.normalize_L2(vit_pca)
    
    # Build index
    print(f"\n[3/5] Building FAISS index...")
    d = vit_pca.shape[1]
    n = vit_pca.shape[0]
    
    print(f"   Creating Flat L2 index...")
    index = faiss.IndexFlatL2(d)
    
    print(f"   Adding {n} vectors...")
    index.add(vit_pca)
    
    print(f"   ✓ Index built with {n} samples")
    
    # Process motion features
    print(f"\n[4/5] Processing motion features...")
    motion_scaler = StandardScaler()
    motion_scaled = motion_scaler.fit_transform(motion_features)
    
    motion_stats = {
        'mean': np.mean(motion_scaled, axis=0),
        'std': np.std(motion_scaled, axis=0),
        'p90': np.percentile(motion_scaled, 90, axis=0),
        'p95': np.percentile(motion_scaled, 95, axis=0),
        'p99': np.percentile(motion_scaled, 99, axis=0),
        'raw_mean': np.mean(motion_features, axis=0),
        'raw_std': np.std(motion_features, axis=0),
    }
    
    print(f"   ✓ Motion statistics computed")
    
    # Save everything
    print(f"\n[5/5] Saving to disk...")
    
    faiss.write_index(index, os.path.join(output_dir, "knn_index.index"))
    print(f"   ✓ knn_index.index")
    
    with open(os.path.join(output_dir, "scaler.pkl"), 'wb') as f:
        pickle.dump(scaler, f)
    print(f"   ✓ scaler.pkl")
    
    with open(os.path.join(output_dir, "pca.pkl"), 'wb') as f:
        pickle.dump(pca, f)
    print(f"   ✓ pca.pkl")
    
    with open(os.path.join(output_dir, "motion_scaler.pkl"), 'wb') as f:
        pickle.dump(motion_scaler, f)
    print(f"   ✓ motion_scaler.pkl")
    
    np.save(os.path.join(output_dir, "motion_statistics.npy"), motion_stats)
    print(f"   ✓ motion_statistics.npy")
    
    # Save processed features for calibration
    np.save(os.path.join(output_dir, "vit_processed.npy"), vit_pca)
    print(f"   ✓ vit_processed.npy (for calibration)")
    
    print("\n" + "="*80)
    print("✅ STEP 2 COMPLETE!")
    print("="*80)
    print(f"\n   Index and scalers saved!")
    print(f"\n📝 Next: Run step3_calibrate.py")


# ============================================
# MAIN
# ============================================

if __name__ == "__main__":
    
    print("\n" + "="*80)
    print("STEP 2: BUILD k-NN INDEX")
    print("="*80)
    
    FEATURE_DIR = r"D:\anamoly\training_progress"
    OUTPUT_DIR = r"D:\anamoly\training_progress"
    
    print(f"\nConfiguration:")
    print(f"  Features from: {FEATURE_DIR}")
    print(f"  Output to: {OUTPUT_DIR}")
    
    proceed = input("\nProceed? (y/n): ").lower().strip()
    
    if proceed == 'y':
        build_index(
            feature_dir=FEATURE_DIR,
            output_dir=OUTPUT_DIR,
            compress_dim=128
        )
        
        print("\n🎉 Step 2 complete!")
        print("\n📝 Next: Run step3_calibrate.py")
    else:
        print("\nCancelled.")


# In[1]:


# FIX FOR OPENMP ERROR
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import faiss
import pickle
from tqdm import tqdm

"""
STEP 3: CALIBRATE THRESHOLDS

Final step - calibrates anomaly thresholds.
Creates final model ready for testing.

Input: All outputs from Step 2
Output: model_config.pkl (complete trained model)
"""

def calibrate_thresholds(model_dir, output_dir):
    """
    Calibrate anomaly detection thresholds
    """
    print("="*80)
    print("STEP 3: CALIBRATE THRESHOLDS")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if already done
    config_path = os.path.join(output_dir, "model_config.pkl")
    if os.path.exists(config_path):
        print("\n✅ Model already calibrated!")
        proceed = input("\nRecalibrate? (y/n) [n]: ").strip().lower()
        if proceed != 'y':
            print("   Model is ready for testing!")
            return
    
    # Load all components
    print(f"\n[1/3] Loading model components...")
    
    index = faiss.read_index(os.path.join(model_dir, "knn_index.index"))
    print(f"   ✓ FAISS index loaded")
    
    vit_processed = np.load(os.path.join(model_dir, "vit_processed.npy"))
    print(f"   ✓ Processed features: {vit_processed.shape}")
    
    motion_stats = np.load(os.path.join(model_dir, "motion_statistics.npy"), 
                          allow_pickle=True).item()
    print(f"   ✓ Motion statistics loaded")
    
    # Calibrate appearance thresholds
    print(f"\n[2/3] Calibrating appearance thresholds...")
    
    k = 5
    n_samples = min(1000, len(vit_processed))
    sample_idx = np.random.choice(len(vit_processed), n_samples, replace=False)
    
    distances_list = []
    
    print(f"   Computing k-NN distances for {n_samples} samples...")
    for idx in tqdm(sample_idx, desc="   Calibration"):
        query = vit_processed[idx:idx+1].astype('float32')
        query = np.ascontiguousarray(query)
        
        # Search
        distances, _ = index.search(query, k + 1)
        avg_dist = distances[0, 1:].mean()  # Skip self
        distances_list.append(avg_dist)
    
    appearance_thresholds = {
        'p90': float(np.percentile(distances_list, 90)),
        'p95': float(np.percentile(distances_list, 95)),
        'p98': float(np.percentile(distances_list, 98)),
        'p99': float(np.percentile(distances_list, 99)),
        'mean': float(np.mean(distances_list)),
        'std': float(np.std(distances_list))
    }
    
    print(f"\n   Appearance Thresholds:")
    print(f"   ├─ p90 (conservative): {appearance_thresholds['p90']:.4f}")
    print(f"   ├─ p95 (balanced): {appearance_thresholds['p95']:.4f}")
    print(f"   ├─ p98 (strict): {appearance_thresholds['p98']:.4f}")
    print(f"   └─ p99 (very strict): {appearance_thresholds['p99']:.4f}")
    
    # Create final config
    print(f"\n[3/3] Creating final model configuration...")
    
    model_config = {
        'appearance_thresholds': appearance_thresholds,
        'motion_stats': motion_stats,
        'k': k,
        'n_training_samples': len(vit_processed),
        'vit_dim_compressed': vit_processed.shape[1],
        'motion_dim': 30,
        'optimizations': [
            'ViT-Large (304M parameters)',
            'Enhanced k-NN with Flat L2',
            'PCA compression (128D)',
            'Adaptive thresholds (p90-p99)',
            '30D advanced motion features',
            'Human-background analysis',
            'Standardized preprocessing'
        ],
        'sensitivity_levels': {
            'conservative': 'p98',
            'balanced': 'p95',
            'strict': 'p90'
        }
    }
    
    # Save final config
    with open(config_path, 'wb') as f:
        pickle.dump(model_config, f)
    
    print(f"   ✓ model_config.pkl saved")
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    
    print(f"\n📦 Model files in: {output_dir}")
    print(f"\n   Required files for testing:")
    print(f"   ├─ knn_index.index")
    print(f"   ├─ scaler.pkl")
    print(f"   ├─ pca.pkl")
    print(f"   ├─ motion_scaler.pkl")
    print(f"   ├─ motion_statistics.npy")
    print(f"   └─ model_config.pkl")
    
    print(f"\n🎯 Novel Contributions:")
    for i, opt in enumerate(model_config['optimizations'], 1):
        print(f"   {i}. {opt}")
    
    print(f"\n🚀 Ready for testing!")
    print(f"   Run: python integrated_testing_auto.py")
    
    print("="*80)


# ============================================
# MAIN
# ============================================

if __name__ == "__main__":
    
    print("\n" + "="*80)
    print("STEP 3: CALIBRATE THRESHOLDS (FINAL)")
    print("="*80)
    
    MODEL_DIR = r"D:\anamoly\training_progress"
    OUTPUT_DIR = r"D:\anamoly\trained_model_novel"
    
    print(f"\nConfiguration:")
    print(f"  Load from: {MODEL_DIR}")
    print(f"  Save to: {OUTPUT_DIR}")
    
    proceed = input("\nProceed? (y/n): ").lower().strip()
    
    if proceed == 'y':
        calibrate_thresholds(
            model_dir=MODEL_DIR,
            output_dir=OUTPUT_DIR
        )
        
        print("\n🎉 All done!")
        print("\n📝 Next: Test your model on videos!")
        print("   python integrated_testing_auto.py")
    else:
        print("\nCancelled.")


# In[ ]:




