"""
train.py  ——  训练多标签乐器识别模型（20 种乐器）

架构：MobileNetV2（PANNs AudioSet 预训练）+ 多标签分类头
Loss：Asymmetric Loss（ASL），对负样本降权，改善稀少类别识别
数据：IRMAS（11类）+ 合成样本 + OpenMIC-2018（新增 9 类西洋乐器）
设备：自动检测 MPS（Apple Silicon）/ CUDA / CPU

用法：
    python train.py

训练结束后在 checkpoints/ 目录生成：
    best_model.pt             ——  验证集 mAP 最高的权重
    last_model.pt             ——  最后一个 epoch 的权重
    per_class_thresholds.npy  ——  每类最优 F1 阈值（用于 iOS 推理）

PANNs 权重（放到 checkpoints/panns_mobilenetv2.pth）：
    https://zenodo.org/records/3987831/files/MobileNetV2_mAP%3D0.383.pth
"""

import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from sklearn.metrics import average_precision_score
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    CACHE_DIR, CHECKPOINT_DIR,
    NUM_CLASSES, INSTRUMENTS, INSTRUMENT_NAMES,
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    MEL_SIZE, THRESHOLD,
)


# ── 设备检测 ─────────────────────────────────────────────────────────────────

def get_device():
    if torch.backends.mps.is_available():
        print("使用 Apple MPS（Metal GPU）")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("使用 CUDA GPU")
        return torch.device("cuda")
    print("使用 CPU")
    return torch.device("cpu")


# ── 数据集 ───────────────────────────────────────────────────────────────────

class IRMASDataset(Dataset):
    """
    统一处理单标签和多标签样本（含合成样本）。
    meta 可以是 JSON 文件路径（str）或已加载的 list。

    单标签格式：{"path": "...", "label_idx": 6}
    多标签格式：{"path": "...", "labels": [0,0,1,...]}
    """

    def __init__(self, meta, augment: bool = False):
        if isinstance(meta, str):
            with open(meta) as f:
                self.meta = json.load(f)
        else:
            self.meta = meta
        self.augment = augment

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        item = self.meta[idx]
        mel  = np.load(item["path"]).astype(np.float32)   # [MEL_SIZE, MEL_SIZE]

        if self.augment:
            mel = self._augment(mel)

        x = torch.from_numpy(mel).unsqueeze(0)   # [1, 128, 128]

        if "label_idx" in item:
            y = torch.zeros(NUM_CLASSES, dtype=torch.float32)
            y[item["label_idx"]] = 1.0
        else:
            labels = item["labels"]
            # 兼容旧版（11类）metadata：不足 NUM_CLASSES 时补零
            if len(labels) < NUM_CLASSES:
                labels = labels + [0.0] * (NUM_CLASSES - len(labels))
            y = torch.tensor(labels, dtype=torch.float32)

        return x, y

    def _augment(self, mel: np.ndarray) -> np.ndarray:
        mel = mel.copy()
        H, W = mel.shape

        # 1. 随机增益：模拟音量大小变化（乘以 0.6~1.4 的随机系数）
        mel *= random.uniform(0.6, 1.4)

        # 2. 时间平移：将频谱沿时间轴循环滚动（模拟音符起始位置不同）
        if random.random() < 0.5:
            shift = random.randint(-W // 6, W // 6)
            mel = np.roll(mel, shift, axis=1)

        # 3. 高斯噪声：叠加轻微背景噪声
        if random.random() < 0.5:
            mel += np.random.normal(0, 0.02, mel.shape).astype(np.float32)

        # 4. SpecAugment 频率遮挡（最多 12.5% 频率行）
        f = random.randint(0, H // 8)
        if f > 0:
            f0 = random.randint(0, H - f)
            mel[f0:f0 + f, :] = 0.0

        # 5. SpecAugment 时间遮挡（最多 12.5% 时间列）
        t = random.randint(0, W // 8)
        if t > 0:
            t0 = random.randint(0, W - t)
            mel[:, t0:t0 + t] = 0.0

        return mel


def make_balanced_sampler(meta: list) -> WeightedRandomSampler:
    """
    支持混合 meta（单标签 + 多标签合成样本）的均衡采样器。
    单标签样本用 label_idx 分配权重；多标签样本用其激活类别的权重均值。
    """
    # 先用单标签样本统计类别频率
    class_counts = np.zeros(NUM_CLASSES)
    for item in meta:
        if "label_idx" in item:
            class_counts[item["label_idx"]] += 1
        else:
            labels = item["labels"]
            if len(labels) < NUM_CLASSES:
                labels = labels + [0.0] * (NUM_CLASSES - len(labels))
            labels = np.array(labels)
            class_counts += labels / (labels.sum() + 1e-6)

    class_weights = 1.0 / (class_counts + 1e-6)

    sample_weights = []
    for item in meta:
        if "label_idx" in item:
            w = float(class_weights[item["label_idx"]])
        else:
            labels = item["labels"]
            if len(labels) < NUM_CLASSES:
                labels = labels + [0.0] * (NUM_CLASSES - len(labels))
            labels = np.array(labels)
            active = labels > 0
            w = float(class_weights[active].mean()) if active.any() else 1.0
        sample_weights.append(w)

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


# ── 模型 ─────────────────────────────────────────────────────────────────────

class InstrumentClassifier(nn.Module):
    """
    MobileNetV2 backbone（ImageNet 预训练）+ 多标签分类头

    输入  : [B, 1, 128, 128]  （单通道 mel spectrogram）
    输出  : [B, NUM_CLASSES]   （logits，推理时加 sigmoid）
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.4):
        super().__init__()
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)

        # 把第一层 Conv 从 3 通道改为 1 通道，权重取均值初始化
        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(
            1, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.features[0][0] = new_conv

        self.backbone = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(1280, num_classes),
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


# ── 评估指标 ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []

    for x, y in loader:
        x = x.to(device)
        probs = torch.sigmoid(model(x)).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())

    all_probs  = np.concatenate(all_probs,  axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    ap_per_class = {}
    for i, inst in enumerate(INSTRUMENTS):
        if all_labels[:, i].sum() > 0:
            ap_per_class[inst] = average_precision_score(
                all_labels[:, i], all_probs[:, i]
            )

    mAP = float(np.mean(list(ap_per_class.values())))

    preds     = (all_probs >= THRESHOLD).astype(np.float32)
    tp        = (preds * all_labels).sum(axis=0)
    fp        = (preds * (1 - all_labels)).sum(axis=0)
    fn        = ((1 - preds) * all_labels).sum(axis=0)
    precision = tp / (tp + fp + 1e-6)
    recall    = tp / (tp + fn + 1e-6)
    f1        = float((2 * precision * recall / (precision + recall + 1e-6)).mean())

    return mAP, ap_per_class, f1


# ── 训练循环 ──────────────────────────────────────────────────────────────────

def make_optimizer_and_scheduler(model, remaining_epochs: int):
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": LEARNING_RATE * 0.1},
        {"params": model.head.parameters(),     "lr": LEARNING_RATE},
    ], weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=remaining_epochs, eta_min=LEARNING_RATE / 100
    )
    return opt, sched


def train(resume_path: str = None):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    device = get_device()

    # ── 数据集 ──
    train_meta_path     = os.path.join(CACHE_DIR, "train_meta.json")
    synthetic_meta_path = os.path.join(CACHE_DIR, "synthetic_meta.json")
    test_meta_path      = os.path.join(CACHE_DIR, "test_meta.json")

    if not os.path.exists(train_meta_path):
        raise FileNotFoundError(f"找不到 {train_meta_path}，请先运行：python preprocess.py")

    with open(train_meta_path) as f:
        combined_meta = json.load(f)

    if os.path.exists(synthetic_meta_path):
        with open(synthetic_meta_path) as f:
            syn_meta = json.load(f)
        combined_meta += syn_meta
        print(f"加载合成样本：{len(syn_meta)} 条")
    else:
        print("未找到合成样本，仅使用原始训练集（建议先运行 python preprocess.py）")

    openmic_meta_path = os.path.join(CACHE_DIR, "openmic_meta.json")
    openmic_val_meta  = []
    if os.path.exists(openmic_meta_path):
        with open(openmic_meta_path) as f:
            openmic_meta = json.load(f)
        # 按 sample_key 切分，避免同一音频的不同片段出现在两个集合里
        import random as _random
        keys = list({item["path"].rsplit("/", 1)[-1].rsplit("_", 1)[0]
                     for item in openmic_meta})
        _random.seed(42)
        _random.shuffle(keys)
        val_keys = set(keys[:max(1, len(keys) // 10)])   # 10% 的 sample_key 进验证集
        openmic_train = [m for m in openmic_meta
                         if m["path"].rsplit("/", 1)[-1].rsplit("_", 1)[0] not in val_keys]
        openmic_val_meta = [m for m in openmic_meta
                            if m["path"].rsplit("/", 1)[-1].rsplit("_", 1)[0] in val_keys]
        combined_meta += openmic_train
        print(f"加载 OpenMIC-2018 样本：{len(openmic_meta)} 条"
              f"（训练 {len(openmic_train)}，验证 {len(openmic_val_meta)}）")
    else:
        print("未找到 openmic_meta.json，跳过 OpenMIC 数据"
              "（运行 preprocess.py 中的 preprocess_openmic() 生成）")

    train_set = IRMASDataset(combined_meta, augment=True)
    sampler   = make_balanced_sampler(combined_meta)

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=4, pin_memory=True,
    )

    val_loader = None
    val_size   = 0
    irmas_val_meta = []
    if os.path.exists(test_meta_path):
        with open(test_meta_path) as f:
            irmas_val_meta = json.load(f)
    val_meta = irmas_val_meta + openmic_val_meta
    if val_meta:
        val_set    = IRMASDataset(val_meta, augment=False)
        val_loader = DataLoader(
            val_set, batch_size=BATCH_SIZE,
            shuffle=False, num_workers=4, pin_memory=True,
        )
        val_size = len(val_set)
        print(f"验证集：IRMAS {len(irmas_val_meta)} + OpenMIC {len(openmic_val_meta)} = {val_size} 条")

    print(f"\n训练样本：{len(train_set)}  |  验证样本：{val_size}")

    # ── 模型 ──
    model = InstrumentClassifier().to(device)
    print(f"可训练参数：{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f} M")

    # ── Asymmetric Loss (ASL) ──────────────────────────────────────────────────
    # 对负样本使用更强的 focal 下调（gamma_neg），减少大量 true-negative 主导梯度的
    # 问题，对 clarinet 等测试集中极少出现的类别尤其有效。
    # 参考：Ridnik et al. "Asymmetric Loss For Multi-Label Classification" (2021)
    _gamma_pos = 0.0   # 正样本不做 focal 下调（保持高梯度）
    _gamma_neg = 4.0   # 负样本强 focal 下调
    _margin    = 0.05  # 负样本概率 soft shift：p_neg' = max(0, (1-p) - m)

    def criterion(logits, labels):
        xs_pos = torch.sigmoid(logits)
        xs_neg = torch.clamp(1.0 - xs_pos - _margin, min=0.0)
        loss_pos = -labels       * (xs_pos ** _gamma_pos) * torch.log(xs_pos + 1e-8)
        loss_neg = -(1 - labels) * ((1 - xs_neg) ** _gamma_neg) * torch.log(xs_neg + 1e-8)
        return (loss_pos + loss_neg).mean()

    # ── 恢复 checkpoint（可选）──
    start_epoch = 1
    best_mAP    = 0.0
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_mAP    = ckpt.get("mAP", 0.0)
        print(f"从 {resume_path} 恢复，已完成 epoch={start_epoch-1}，best_mAP={best_mAP:.4f}")
    elif resume_path:
        print(f"[警告] 找不到 {resume_path}，从头开始训练")

    remaining = max(NUM_EPOCHS - start_epoch + 1, 1)
    optimizer, scheduler = make_optimizer_and_scheduler(model, remaining_epochs=remaining)

    # 把 scheduler 快进到正确位置（恢复后 cosine curve 保持连续）
    for _ in range(start_epoch - 1):
        scheduler.step()

    history  = {"train_loss": [], "val_mAP": [], "val_f1": []}

    print("\n开始训练...\n")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):

        # ── Train ──
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{NUM_EPOCHS} (from {start_epoch})", ncols=90, leave=False)

        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = running_loss / len(train_loader)
        scheduler.step()

        # ── Validate ──
        history["train_loss"].append(avg_loss)

        if val_loader:
            mAP, ap_per_class, f1 = evaluate(model, val_loader, device)
            history["val_mAP"].append(mAP)
            history["val_f1"].append(f1)

            lr_now = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch:02d}/{NUM_EPOCHS}  "
                  f"loss={avg_loss:.4f}  mAP={mAP:.4f}  F1={f1:.4f}  lr={lr_now:.2e}")

            if epoch % 10 == 0:
                print("  各类别 AP：")
                for inst, ap in sorted(ap_per_class.items(), key=lambda kv: -kv[1]):
                    print(f"    {INSTRUMENT_NAMES[inst]:<20s} {ap:.3f}")

            if mAP > best_mAP:
                best_mAP = mAP
                path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
                torch.save({"epoch": epoch, "mAP": mAP, "state_dict": model.state_dict()}, path)
                print(f"  ★ 保存最佳模型（mAP={mAP:.4f}）→ {path}")
        else:
            print(f"Epoch {epoch:02d}/{NUM_EPOCHS}  loss={avg_loss:.4f}")

    torch.save({"epoch": NUM_EPOCHS, "state_dict": model.state_dict()},
               os.path.join(CHECKPOINT_DIR, "last_model.pt"))
    print(f"\n训练完成！最佳 mAP = {best_mAP:.4f}")

    # 用最佳模型搜索 per-class 最优阈值
    if val_loader:
        best_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        find_per_class_thresholds(model, val_loader, device)

    _plot_history(history)


def find_per_class_thresholds(model, loader, device):
    """
    在验证集上搜索每个类别的最优 F1 阈值。
    保存到 checkpoints/per_class_thresholds.npy 供 CoreML 导出使用。
    """
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs = torch.sigmoid(model(x.to(device))).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())
    all_probs  = np.concatenate(all_probs,  axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    best_thresholds = np.full(NUM_CLASSES, THRESHOLD)
    print("\n各类别最优 F1 阈值：")
    for i, inst in enumerate(INSTRUMENTS):
        if all_labels[:, i].sum() == 0:
            print(f"  {INSTRUMENT_NAMES[inst]:<22s}  （无正样本，跳过）")
            continue
        best_f1, best_t = 0.0, THRESHOLD
        for t in np.arange(0.05, 0.90, 0.05):
            preds = (all_probs[:, i] >= t).astype(float)
            tp = (preds * all_labels[:, i]).sum()
            fp = (preds * (1 - all_labels[:, i])).sum()
            fn = ((1 - preds) * all_labels[:, i]).sum()
            f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        best_thresholds[i] = best_t
        print(f"  {INSTRUMENT_NAMES[inst]:<22s}  threshold={best_t:.2f}  F1={best_f1:.3f}")

    out = os.path.join(CHECKPOINT_DIR, "per_class_thresholds.npy")
    np.save(out, best_thresholds)
    print(f"per-class 阈值已保存 → {out}")
    return best_thresholds


def _plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"])
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(True)

    if history["val_mAP"]:
        axes[1].plot(history["val_mAP"], label="mAP")
        axes[1].plot(history["val_f1"],  label="F1")
        axes[1].set_title("Validation Metrics")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        axes[1].grid(True)

    fig.tight_layout()
    out = os.path.join(CHECKPOINT_DIR, "training_curve.png")
    fig.savefig(out, dpi=120)
    print(f"训练曲线保存至 {out}")


# ── 入口 ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        default=None,
        help="从指定 checkpoint 继续训练，例如：--resume checkpoints/best_model.pt",
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    train(resume_path=args.resume)
