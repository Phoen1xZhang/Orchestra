"""
export_coreml.py  ——  将训练好的 PyTorch 模型导出为 Core ML 格式

导出的模型：
  - 输入  : mel_input  Float32[1, 1, 128, 128]
  - 输出  : probabilities  Float32[1, 11]   （已过 sigmoid，值域 [0,1]）
  - 元数据 : 内嵌乐器名称列表，Swift 端可直接读取

用法：
    python export_coreml.py
    python export_coreml.py --checkpoint checkpoints/last_model.pt
"""

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import coremltools as ct
import coremltools.optimize.torch.palettization as palettize

from train import InstrumentClassifier
from config import (
    CHECKPOINT_DIR, NUM_CLASSES, INSTRUMENTS, INSTRUMENT_NAMES,
    MEL_SIZE, THRESHOLD,
)


# ── 导出用 Wrapper：在模型内部做 sigmoid ──────────────────────────────────────

class InstrumentClassifierWithSigmoid(nn.Module):
    """在 PyTorch 模型内部融合 sigmoid，让 Core ML 直接输出概率。"""

    def __init__(self, base: InstrumentClassifier):
        super().__init__()
        self.base = base

    def forward(self, x):
        logits = self.base(x)        # [1, 11]
        return torch.sigmoid(logits) # [1, 11]  ∈ (0, 1)


# ── 主流程 ────────────────────────────────────────────────────────────────────

def export(checkpoint_path: str, output_path: str):
    print(f"加载检查点：{checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    epoch = ckpt.get("epoch", "?")
    mAP   = ckpt.get("mAP", None)
    print(f"  Epoch={epoch}  mAP={mAP:.4f}" if mAP else f"  Epoch={epoch}")

    base_model = InstrumentClassifier(num_classes=NUM_CLASSES)
    base_model.load_state_dict(ckpt["state_dict"])
    base_model.eval()

    export_model = InstrumentClassifierWithSigmoid(base_model)
    export_model.eval()

    # ── TorchScript trace ──
    dummy_input = torch.zeros(1, 1, MEL_SIZE, MEL_SIZE)
    with torch.no_grad():
        traced = torch.jit.trace(export_model, dummy_input)

    print("TorchScript trace 完成，开始转换 Core ML...")

    # ── Core ML 转换 ──
    # 输入描述：单通道 mel spectrogram，归一化到 [-1, 1]
    input_desc = ct.ImageType(
        name="mel_input",
        shape=(1, 1, MEL_SIZE, MEL_SIZE),
        color_layout=ct.colorlayout.GRAYSCALE,  # 1 通道
        channel_first=True,
        scale=1.0 / 1.0,    # 值已在 preprocess 中归一化，这里不再变换
        bias=0.0,
    )

    # 注意：ImageType 要求输入范围 [0, 255]，我们的 mel 是 [-1,1]
    # 改用 TensorType 更合适
    input_tensor = ct.TensorType(
        name="mel_input",
        shape=(1, 1, MEL_SIZE, MEL_SIZE),
        dtype=np.float32,
    )

    mlmodel = ct.convert(
        traced,
        inputs=[input_tensor],
        outputs=[ct.TensorType(name="probabilities", dtype=np.float32)],
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.ALL,   # CPU+GPU+ANE 自动选择
    )

    # ── 写入元数据（乐器名称列表，Swift 端直接读取） ──
    labels = [INSTRUMENT_NAMES[inst] for inst in INSTRUMENTS]  # 与索引对应

    mlmodel.short_description = (
        f"Multi-label instrument classifier ({NUM_CLASSES} classes, "
        "IRMAS + OpenMIC-2018, PANNs backbone)"
    )
    mlmodel.input_description["mel_input"] = (
        f"Log mel spectrogram [{MEL_SIZE}×{MEL_SIZE}], normalized to [-1,1], "
        f"sr={22050}, n_fft=1024, hop=512, n_mels=128"
    )
    mlmodel.output_description["probabilities"] = (
        f"Sigmoid probabilities for each instrument. "
        f"Order: {', '.join(INSTRUMENTS)}. "
        f"Use per_class_thresholds metadata for per-class thresholds."
    )
    mlmodel.user_defined_metadata["instrument_labels"] = ",".join(labels)
    mlmodel.user_defined_metadata["instrument_codes"]  = ",".join(INSTRUMENTS)
    mlmodel.user_defined_metadata["sample_rate"]       = "22050"
    mlmodel.user_defined_metadata["n_fft"]             = "1024"
    mlmodel.user_defined_metadata["hop_length"]        = "512"
    mlmodel.user_defined_metadata["n_mels"]            = "128"
    mlmodel.user_defined_metadata["mel_size"]          = str(MEL_SIZE)

    # per-class 最优 F1 阈值（由 train.py 在训练结束后生成）
    thresholds_path = os.path.join(CHECKPOINT_DIR, "per_class_thresholds.npy")
    if os.path.exists(thresholds_path):
        thresholds = np.load(thresholds_path)
        mlmodel.user_defined_metadata["per_class_thresholds"] = \
            ",".join(f"{t:.3f}" for t in thresholds)
        print(f"写入 per-class 阈值（{len(thresholds)} 类）")
    else:
        mlmodel.user_defined_metadata["threshold"] = str(THRESHOLD)
        print(f"未找到 per_class_thresholds.npy，使用全局阈值 {THRESHOLD}")

    # ── 保存 ──
    mlmodel.save(output_path)
    print(f"\nCore ML 模型保存至：{output_path}")

    # ── 验证输出形状 ──
    print("\n验证推理...")
    dummy_np = np.zeros((1, 1, MEL_SIZE, MEL_SIZE), dtype=np.float32)
    pred = mlmodel.predict({"mel_input": dummy_np})
    probs = pred["probabilities"]
    print(f"  输出形状：{probs.shape}")
    print(f"  输出范围：[{probs.min():.4f}, {probs.max():.4f}]（应接近 0.5，全零输入）")
    print("\n元数据：")
    for k, v in mlmodel.user_defined_metadata.items():
        print(f"  {k}: {v}")
    print("\n导出完成！将 InstrumentClassifier.mlpackage 拖入 Xcode 项目即可使用。")


# ── 入口 ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(CHECKPOINT_DIR, "best_model.pt"),
        help="PyTorch 检查点路径（默认：checkpoints/best_model.pt）",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(CHECKPOINT_DIR, "InstrumentClassifier.mlpackage"),
        help="输出 Core ML 模型路径",
    )
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"错误：找不到检查点 {args.checkpoint}")
        print("请先运行：python train.py")
        exit(1)

    export(args.checkpoint, args.output)
