import os

# ── 路径 ────────────────────────────────────────────────────────────────────
DATA_DIR        = "./data"
IRMAS_TRAIN_DIR = os.path.join(DATA_DIR, "IRMAS-TrainingData")
IRMAS_TEST_DIR  = os.path.join(DATA_DIR, "IRMAS-TestingData")
CACHE_DIR       = os.path.join(DATA_DIR, "cache")
CHECKPOINT_DIR  = "./checkpoints"

# ── 音频 & Mel 参数（训练与 Swift 推理端必须完全一致）────────────────────────
SAMPLE_RATE  = 22050       # Hz，与 IRMAS 44100 Hz 相比降采样，节省计算
DURATION     = 1.0         # 秒，训练时随机裁剪窗口
N_SAMPLES    = int(SAMPLE_RATE * DURATION)   # 22050

N_FFT        = 1024
HOP_LENGTH   = 512
N_MELS       = 128
MEL_SIZE     = 128         # 最终 resize 到 [MEL_SIZE × MEL_SIZE]

# ── 乐器类别 ─────────────────────────────────────────────────────────────────
# 前 11 类来自 IRMAS，后 9 类来自 OpenMIC-2018（新增西洋乐器）
INSTRUMENTS = [
    'cel',  # Cello
    'cla',  # Clarinet
    'flu',  # Flute
    'gac',  # Acoustic Guitar
    'gel',  # Electric Guitar
    'org',  # Organ
    'pia',  # Piano
    'sax',  # Saxophone
    'tru',  # Trumpet
    'vio',  # Violin
    'voi',  # Voice / Singing
    # ── OpenMIC-2018 新增 ──
    'acc',  # Accordion
    'ban',  # Banjo
    'bas',  # Bass
    'cym',  # Cymbals
    'dru',  # Drums
    'mal',  # Mallet Percussion
    'man',  # Mandolin
    'syn',  # Synthesizer
    'uku',  # Ukulele
]
INSTRUMENT_NAMES = {
    'cel': 'Cello',           'cla': 'Clarinet',       'flu': 'Flute',
    'gac': 'Acoustic Guitar', 'gel': 'Electric Guitar', 'org': 'Organ',
    'pia': 'Piano',           'sax': 'Saxophone',       'tru': 'Trumpet',
    'vio': 'Violin',          'voi': 'Voice',
    'acc': 'Accordion',       'ban': 'Banjo',           'bas': 'Bass',
    'cym': 'Cymbals',         'dru': 'Drums',           'mal': 'Mallet Percussion',
    'man': 'Mandolin',        'syn': 'Synthesizer',     'uku': 'Ukulele',
}
NUM_CLASSES = len(INSTRUMENTS)  # 20

# ── 训练超参数 ────────────────────────────────────────────────────────────
BATCH_SIZE    = 64
NUM_EPOCHS    = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4

# 推理时 sigmoid 概率阈值：高于此值视为"检测到该乐器"
THRESHOLD = 0.35
