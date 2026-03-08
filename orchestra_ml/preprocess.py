"""
preprocess.py  ——  预计算并缓存 mel spectrogram

只需运行一次。后续训练直接读取 .npy 缓存，每个 epoch 省去重复的音频解码和
特征计算，M1 Pro 上 epoch 速度可以从 ~5 分钟降到 ~10 秒。

用法：
    python preprocess.py
"""

import os
import json
import random
import numpy as np
import librosa
from scipy.ndimage import zoom
from tqdm import tqdm

from config import (
    IRMAS_TRAIN_DIR, IRMAS_TEST_DIR, CACHE_DIR,
    SAMPLE_RATE, N_SAMPLES, N_FFT, HOP_LENGTH, N_MELS, MEL_SIZE,
    INSTRUMENTS, NUM_CLASSES,
)


# ── Mel spectrogram 计算 ────────────────────────────────────────────────────

def compute_mel(audio: np.ndarray) -> np.ndarray:
    """
    输入: audio float32 数组，长度恰好为 N_SAMPLES（在调用前已裁剪/补零）
    输出: float32 数组，shape [MEL_SIZE, MEL_SIZE]，值域约 [-1, 1]
    """
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=27.5,    # A0，钢琴最低音
        fmax=8000,    # 覆盖大多数乐器泛音
    )
    # 转 dB，最大值对齐到 0 dB
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # 归一化：librosa power_to_db 动态范围约 80 dB，映射到 [-1, 1]
    mel_norm = mel_db / 40.0 + 1.0       # [-80,0] dB → [-1, 1]
    mel_norm = mel_norm.astype(np.float32)

    # 当前 shape: [N_MELS, T]，例如 [128, 44]
    # Resize 到 [MEL_SIZE, MEL_SIZE] 以匹配 MobileNetV2 输入
    scale_t = MEL_SIZE / mel_norm.shape[1]
    if abs(scale_t - 1.0) > 0.01:
        mel_norm = zoom(mel_norm, (1.0, scale_t), order=1)  # 双线性

    return mel_norm   # [128, 128]


def pad_or_crop(audio: np.ndarray, n_samples: int, random_crop: bool = True) -> np.ndarray:
    if len(audio) >= n_samples:
        if random_crop:
            start = np.random.randint(0, len(audio) - n_samples + 1)
        else:
            start = 0
        return audio[start:start + n_samples]
    else:
        return np.pad(audio, (0, n_samples - len(audio)))


# ── 训练集处理（单标签） ──────────────────────────────────────────────────────

def process_train():
    """
    IRMAS 训练集按文件夹区分乐器（单标签），每个 clip 存一个 .npy 文件。
    metadata 格式：[{"path": "...", "label_idx": 6}, ...]
    """
    out_dir = os.path.join(CACHE_DIR, "train")
    os.makedirs(out_dir, exist_ok=True)

    metadata = []
    total_skipped = 0

    for idx, inst in enumerate(INSTRUMENTS):
        inst_dir = os.path.join(IRMAS_TRAIN_DIR, inst)
        if not os.path.isdir(inst_dir):
            print(f"  [警告] 找不到目录：{inst_dir}")
            continue

        wav_files = sorted(f for f in os.listdir(inst_dir) if f.lower().endswith('.wav'))
        print(f"  {inst:>3}  {len(wav_files):>4} 个文件")

        for wav_file in tqdm(wav_files, desc=f"  {inst}", leave=False, ncols=70):
            cache_name = f"{inst}_{os.path.splitext(wav_file)[0]}.npy"
            cache_path = os.path.join(out_dir, cache_name)

            if not os.path.exists(cache_path):
                wav_path = os.path.join(inst_dir, wav_file)
                try:
                    audio, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
                    audio = pad_or_crop(audio, N_SAMPLES, random_crop=False)
                    mel = compute_mel(audio)
                    np.save(cache_path, mel)
                except Exception as e:
                    print(f"\n  [错误] {wav_file}: {e}")
                    total_skipped += 1
                    continue

            metadata.append({"path": cache_path, "label_idx": idx})

    meta_path = os.path.join(CACHE_DIR, "train_meta.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f)

    print(f"\n训练集完成：{len(metadata)} 条记录（跳过 {total_skipped} 个）")
    print(f"元数据保存至 {meta_path}")
    return metadata


# ── 测试集处理（多标签） ──────────────────────────────────────────────────────

def process_test():
    """
    IRMAS 测试集每个 clip 对应一个 .txt 标签文件（多标签）。
    每个 clip 切成最多 6 个 1 秒片段，取中心开始以保留最多的乐器内容。
    metadata 格式：[{"path": "...", "labels": [0, 0, 1, 0, ...]}, ...]
    """
    out_dir = os.path.join(CACHE_DIR, "test")
    os.makedirs(out_dir, exist_ok=True)

    metadata = []
    total_skipped = 0

    for part in ["Part1", "Part2", "Part3"]:
        part_dir = os.path.join(IRMAS_TEST_DIR, part)
        if not os.path.isdir(part_dir):
            continue

        wav_files = sorted(f for f in os.listdir(part_dir) if f.lower().endswith('.wav'))
        print(f"  {part}: {len(wav_files)} 个文件")

        for wav_file in tqdm(wav_files, desc=f"  {part}", leave=False, ncols=70):
            label_file = os.path.splitext(wav_file)[0] + ".txt"
            label_path = os.path.join(part_dir, label_file)
            if not os.path.exists(label_path):
                continue

            # 读取多标签
            with open(label_path, "r") as f:
                insts = [line.strip() for line in f if line.strip() in INSTRUMENTS]

            label_vec = np.zeros(NUM_CLASSES, dtype=np.float32)
            for inst in insts:
                label_vec[INSTRUMENTS.index(inst)] = 1.0

            if label_vec.sum() == 0:
                continue

            wav_path = os.path.join(part_dir, wav_file)
            base = f"{part}_{os.path.splitext(wav_file)[0]}"

            try:
                audio, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
            except Exception as e:
                print(f"\n  [错误] {wav_file}: {e}")
                total_skipped += 1
                continue

            # 每隔半秒切一个 1 秒片段，最多 6 个
            step = N_SAMPLES // 2
            clip_count = 0
            for start in range(0, max(1, len(audio) - N_SAMPLES + 1), step):
                if clip_count >= 6:
                    break
                clip = audio[start:start + N_SAMPLES]
                if len(clip) < N_SAMPLES:
                    clip = np.pad(clip, (0, N_SAMPLES - len(clip)))

                cache_name = f"{base}_c{clip_count}.npy"
                cache_path = os.path.join(out_dir, cache_name)
                if not os.path.exists(cache_path):
                    mel = compute_mel(clip)
                    np.save(cache_path, mel)

                metadata.append({"path": cache_path, "labels": label_vec.tolist()})
                clip_count += 1

    meta_path = os.path.join(CACHE_DIR, "test_meta.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f)

    print(f"\n测试集完成：{len(metadata)} 条记录（跳过 {total_skipped} 个）")
    print(f"元数据保存至 {meta_path}")
    return metadata


# ── 合成多标签样本（音频波形级混合）────────────────────────────────────────

# 生成合成样本总数：2 种乐器组合 × N_PER_PAIR；3 种乐器组合 × N_PER_TRIPLE
N_PER_PAIR   = 60   # C(11,2)=55 对 × 60 = 3300 条双乐器样本
N_PER_TRIPLE = 20   # C(11,3)=165 对 × 20 = 3300 条三乐器样本
# 合计约 6600 条，约等于训练集规模


def _collect_wav_paths() -> dict:
    """收集所有乐器的 WAV 文件路径，返回 {inst: [path, ...]}"""
    wav_by_class = {}
    for inst in INSTRUMENTS:
        inst_dir = os.path.join(IRMAS_TRAIN_DIR, inst)
        if not os.path.isdir(inst_dir):
            continue
        paths = sorted(
            os.path.join(inst_dir, f)
            for f in os.listdir(inst_dir)
            if f.lower().endswith(".wav")
        )
        if paths:
            wav_by_class[inst] = paths
    return wav_by_class


def _load_random_clip(wav_path: str) -> np.ndarray:
    """加载 WAV 并随机裁剪 N_SAMPLES，失败返回 None"""
    try:
        audio, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
        return pad_or_crop(audio, N_SAMPLES, random_crop=True)
    except Exception:
        return None


def _mix_clips(clips: list) -> np.ndarray:
    """
    将多个音频 clip 用 Dirichlet 随机权重叠加。
    叠加前各自峰值归一化，防止某一乐器压制其他乐器。
    """
    normalized = []
    for c in clips:
        peak = np.abs(c).max()
        normalized.append(c / (peak + 1e-9))

    weights = np.random.dirichlet(np.ones(len(normalized))).astype(np.float32)
    mixed = sum(w * c for w, c in zip(weights, normalized))

    # 最终峰值限幅到 0.9，避免截幅
    peak = np.abs(mixed).max()
    if peak > 0:
        mixed = mixed / peak * 0.9
    return mixed.astype(np.float32)


def create_synthetic_samples():
    """
    在音频波形层面混合不同乐器的 clip，生成多标签训练样本并缓存到磁盘。

    为什么要在波形层面混合，而不是在 mel 层面？
    mel(a + b) ≠ mel(a) + mel(b)
    波形叠加后的频谱才是模型在真实场景中会遇到的输入。
    """
    out_dir = os.path.join(CACHE_DIR, "synthetic")
    os.makedirs(out_dir, exist_ok=True)

    existing_meta_path = os.path.join(CACHE_DIR, "synthetic_meta.json")
    if os.path.exists(existing_meta_path):
        print("  检测到已有 synthetic_meta.json，跳过（如需重新生成请删除该文件）")
        return

    wav_by_class = _collect_wav_paths()
    available    = [inst for inst in INSTRUMENTS if inst in wav_by_class]
    metadata     = []
    counter      = 0

    # ── 2 种乐器组合 ──
    from itertools import combinations
    pairs = list(combinations(available, 2))
    print(f"  生成双乐器样本：{len(pairs)} 对 × {N_PER_PAIR} = {len(pairs)*N_PER_PAIR} 条")

    for inst_a, inst_b in tqdm(pairs, desc="  2-way mix", ncols=70):
        label_vec = np.zeros(NUM_CLASSES, dtype=np.float32)
        label_vec[INSTRUMENTS.index(inst_a)] = 1.0
        label_vec[INSTRUMENTS.index(inst_b)] = 1.0

        for _ in range(N_PER_PAIR):
            path_a = random.choice(wav_by_class[inst_a])
            path_b = random.choice(wav_by_class[inst_b])
            clip_a = _load_random_clip(path_a)
            clip_b = _load_random_clip(path_b)
            if clip_a is None or clip_b is None:
                continue

            mixed = _mix_clips([clip_a, clip_b])
            mel   = compute_mel(mixed)

            cache_name = f"syn2_{counter:06d}.npy"
            cache_path = os.path.join(out_dir, cache_name)
            np.save(cache_path, mel)
            metadata.append({"path": cache_path, "labels": label_vec.tolist()})
            counter += 1

    # ── 3 种乐器组合 ──
    triples = list(combinations(available, 3))
    print(f"  生成三乐器样本：{len(triples)} 组 × {N_PER_TRIPLE} = {len(triples)*N_PER_TRIPLE} 条")

    for inst_a, inst_b, inst_c in tqdm(triples, desc="  3-way mix", ncols=70):
        label_vec = np.zeros(NUM_CLASSES, dtype=np.float32)
        for inst in (inst_a, inst_b, inst_c):
            label_vec[INSTRUMENTS.index(inst)] = 1.0

        for _ in range(N_PER_TRIPLE):
            clips = [
                _load_random_clip(random.choice(wav_by_class[inst_a])),
                _load_random_clip(random.choice(wav_by_class[inst_b])),
                _load_random_clip(random.choice(wav_by_class[inst_c])),
            ]
            if any(c is None for c in clips):
                continue

            mixed = _mix_clips(clips)
            mel   = compute_mel(mixed)

            cache_name = f"syn3_{counter:06d}.npy"
            cache_path = os.path.join(out_dir, cache_name)
            np.save(cache_path, mel)
            metadata.append({"path": cache_path, "labels": label_vec.tolist()})
            counter += 1

    with open(existing_meta_path, "w") as f:
        json.dump(metadata, f)

    print(f"\n合成样本完成：{len(metadata)} 条，保存至 {existing_meta_path}")


# ── OpenMIC-2018 处理（新增西洋乐器） ────────────────────────────────────────

# OpenMIC-2018 乐器名到我们 INSTRUMENTS 列表的映射
# "brass" 和 "bowed_strings" 因与已有类别重叠（tru/vio/cel）而跳过
# "guitar" 无法区分声电，同时标注 gac + gel
_OPENMIC_TO_INSTRUMENTS: dict[str, list[str]] = {
    'accordion':         ['acc'],
    'banjo':             ['ban'],
    'bass':              ['bas'],
    'cello':             ['cel'],
    'clarinet':          ['cla'],
    'cymbals':           ['cym'],
    'drums':             ['dru'],
    'flute':             ['flu'],
    'guitar':            ['gac', 'gel'],
    'mallet_percussion': ['mal'],
    'mandolin':          ['man'],
    'organ':             ['org'],
    'piano':             ['pia'],
    'saxophone':         ['sax'],
    'synthesizer':       ['syn'],
    'ukulele':           ['uku'],
    'violin':            ['vio'],
    'voice':             ['voi'],
}


def preprocess_openmic(
    openmic_dir: str = "./data/openmic-2018",
    labels_csv: str = "./data/openmic-2018/openmic-2018-aggregated-labels.csv",
    output_dir: str = "./data/cache/openmic",
    label_threshold: float = 0.5,
) -> list:
    """
    处理 OpenMIC-2018 数据集，生成与 IRMAS 格式兼容的 metadata。

    数据来源（需提前下载并解压）：
      音频: https://zenodo.org/records/1402995/files/openmic-2018.tgz
      标签: openmic-2018-aggregated-labels.csv（压缩包内）

    解压后目录结构：
      data/openmic-2018/
        audio/         # .ogg 音频文件，每条 10 秒
        openmic-2018-aggregated-labels.csv

    返回格式：[{"path": "...", "labels": [0,1,0,...]}, ...]
    每条 10 秒音频切成最多 9 个不重叠的 1 秒片段。
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("请先安装 pandas：pip install pandas")

    existing_meta_path = os.path.join(CACHE_DIR, "openmic_meta.json")
    if os.path.exists(existing_meta_path):
        print("  检测到已有 openmic_meta.json，跳过（如需重新生成请删除该文件）")
        return json.load(open(existing_meta_path))

    if not os.path.exists(labels_csv):
        raise FileNotFoundError(
            f"找不到 {labels_csv}\n"
            "请先下载 OpenMIC-2018：\n"
            "  https://zenodo.org/records/1402995/files/openmic-2018.tgz\n"
            "解压后将 audio/ 目录和 CSV 文件放到 data/openmic-2018/"
        )

    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(labels_csv)

    # CSV 为长格式：columns = [sample_key, instrument, relevance, num_responses]
    # 先按 sample_key 分组，构建每个样本的标签字典
    sample_labels: dict[str, np.ndarray] = {}
    for _, row in df.iterrows():
        key   = row['sample_key']
        inst  = row['instrument']       # 乐器名（如 'clarinet'）
        score = float(row['relevance']) # 相关度 0~1
        if score < label_threshold:
            continue
        if inst not in _OPENMIC_TO_INSTRUMENTS:
            continue
        if key not in sample_labels:
            sample_labels[key] = np.zeros(NUM_CLASSES, dtype=np.float32)
        for mapped_inst in _OPENMIC_TO_INSTRUMENTS[inst]:
            sample_labels[key][INSTRUMENTS.index(mapped_inst)] = 1.0

    metadata = []
    skipped  = 0
    n_samples = N_SAMPLES

    for sample_key, labels in tqdm(sample_labels.items(), desc="OpenMIC-2018", ncols=80):
        if labels.sum() == 0:
            continue

        # OpenMIC 音频按 sample_key 前三位分子目录存放：audio/000/000046_3840.ogg
        audio_path = os.path.join(openmic_dir, 'audio', sample_key[:3], f"{sample_key}.ogg")
        if not os.path.exists(audio_path):
            skipped += 1
            continue

        try:
            audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, duration=10.0, mono=True)
        except Exception as e:
            print(f"\n  [错误] {sample_key}: {e}")
            skipped += 1
            continue

        # 10 秒音频切成不重叠的 1 秒片段（最多 9 段）
        seg_idx = 0
        for start in range(0, len(audio) - n_samples + 1, n_samples):
            seg = audio[start:start + n_samples]
            cache_name = f"omc_{sample_key}_{seg_idx}.npy"
            cache_path = os.path.join(output_dir, cache_name)
            if not os.path.exists(cache_path):
                mel = compute_mel(seg)
                np.save(cache_path, mel.astype(np.float16))
            metadata.append({"path": cache_path, "labels": labels.tolist()})
            seg_idx += 1

    with open(existing_meta_path, "w") as f:
        json.dump(metadata, f)

    print(f"\nOpenMIC-2018 完成：{len(metadata)} 条样本（跳过 {skipped} 个），"
          f"保存至 {existing_meta_path}")
    return metadata


# ── 入口 ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(CACHE_DIR, exist_ok=True)

    print("=" * 50)
    print("IRMAS 数据预处理")
    print(f"  采样率   : {SAMPLE_RATE} Hz")
    print(f"  窗口长度 : {N_SAMPLES} 样本 ({N_SAMPLES/SAMPLE_RATE:.1f}s)")
    print(f"  Mel 尺寸 : {MEL_SIZE}×{MEL_SIZE}")
    print("=" * 50)

    print("\n[1/3] 处理训练集...")
    process_train()

    print("\n[2/3] 处理测试集...")
    process_test()

    print("\n[3/3] 生成合成多标签样本（音频波形级混合）...")
    create_synthetic_samples()

    print("\n[4/4] 处理 OpenMIC-2018（新增西洋乐器）...")
    print("  若未下载 OpenMIC-2018 数据，此步骤会输出说明并跳过。")
    try:
        preprocess_openmic()
    except FileNotFoundError as e:
        print(f"  [跳过] {e}")

    print("\n全部完成！")
