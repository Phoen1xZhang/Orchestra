# Orchestra

A macOS app that listens to your system audio and visualizes which musical instruments are playing — in real time — using an animated orchestra seating layout.

![Platform](https://img.shields.io/badge/platform-macOS-blue)
![Swift](https://img.shields.io/badge/language-Swift-orange)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Overview

Orchestra captures system audio, computes Mel spectrograms, and runs a CoreML model (MobileNetV2 backbone) every 0.5 seconds to detect instrument classes simultaneously. Detected instruments light up in an animated orchestra seating view.

The app lives in two modes:

| Widget Mode | Orchestra Mode |
|---|---|
| ![Widget Mode](assets/widget.gif) | ![Orchestra Mode](assets/orchestra.gif) |
| Compact floating window with bouncing instrument emojis | Full visualization with section layout, spectrum bar, and glow animations |

---

## Features

- Real-time system audio capture via `ScreenCaptureKit`
- On-device ML inference with `CoreML` (no network required)
- Multi-label instrument detection (multiple instruments at once)
- Animated orchestra seating with 9 instrument sections
- Live dBFS spectrum bar

---

## Requirements

- macOS 13.0 or later (Ventura+)
- Xcode 15+
- Swift 5.9+
- Screen Recording permission (for system audio capture via ScreenCaptureKit)

---

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/Orchestra.git
   cd Orchestra
   ```

2. Open the project in Xcode:
   ```bash
   open Orchestra.xcodeproj
   ```

3. Select your Mac as the run destination and press **Run** (`⌘R`).

4. On first launch, grant **Screen Recording** permission when prompted. This is required for system audio capture.

---

## How It Works

### Audio Pipeline

```
System Audio (ScreenCaptureKit, 48 kHz stereo)
    → Resample to 22050 Hz mono (AVAudioConverter)
    → 1-second sliding window buffer (50% overlap)
    → Mel Spectrogram (128×128, Accelerate/vDSP)
    → CoreML inference (every 0.5 s)
    → Sigmoid probabilities → threshold → detected instruments
```

### ML Model

| Property | Value |
|---|---|
| Architecture | MobileNetV2 (multi-label) |
| Input | 128×128 Mel spectrogram, normalized to [-1, 1] |
| Output | Sigmoid probability per class |
| Inference interval | 0.5 seconds |
| Training data | IRMAS + OpenMIC-2018 |
| Loss function | Asymmetric Loss (ASL) |

### Spectrogram Parameters

| Parameter | Value |
|---|---|
| Sample rate | 22050 Hz |
| Window size | 1 second (22050 samples) |
| Hop length | 512 samples |
| FFT size | 1024 |
| Mel bins | 128 |
| Frequency range | 27.5 Hz – 8000 Hz |

---

## Project Structure

```
Orchestra/
├── Orchestra/
│   ├── OrchestraApp.swift          # App entry point, window management
│   ├── ContentView.swift           # View router (widget ↔ full mode)
│   ├── AppState.swift              # Global state, instrument & seat definitions
│   ├── AudioCapture.swift          # System audio capture (ScreenCaptureKit)
│   ├── InstrumentDetector.swift    # Buffering, resampling, CoreML coordination
│   ├── MelSpectrogram.swift        # High-performance Mel spectrogram (Accelerate)
│   ├── WidgetView.swift            # Compact floating widget UI
│   ├── OrchestraFullView.swift     # Full orchestra visualization
│   └── InstrumentClassifier.mlpackage  # CoreML model
│
└── orchestra_ml/                   # Python ML training pipeline
    ├── config.py                   # Constants and instrument labels
    ├── preprocess.py               # Dataset caching and preprocessing
    ├── train.py                    # Training loop
    └── export_coreml.py            # PyTorch → CoreML export
```

---

## Instrument Classes

| Section | Instruments |
|---|---|
| Strings | Violin, Cello, Bass |
| Woodwinds | Flute, Clarinet, Saxophone |
| Brass | Trumpet |
| Keyboards | Piano, Organ, Accordion |
| Guitars | Acoustic Guitar, Electric Guitar |
| Percussion | Drums, Cymbals, Mallet Percussion (Marimba) |
| Other | Voice, Banjo, Mandolin, Ukulele, Synthesizer |

---

## Training Your Own Model

If you want to retrain the model with your own data:

1. Install Python dependencies:
   ```bash
   pip install torch librosa coremltools scikit-learn numpy scipy
   ```

2. Download the training datasets and place them as follows:

   **IRMAS** (required) — instrument recognition in musical audio signals:
   - Download from [Zenodo](https://zenodo.org/records/1290750) (training + test sets)
   - Place at `orchestra_ml/data/IRMAS-TrainingData/` and `orchestra_ml/data/IRMAS-TestingData/`

   **OpenMIC-2018** (optional) — adds Accordion, Banjo, Bass, Cymbals, Drums, etc.:
   - Download from [Zenodo](https://zenodo.org/records/1432913)
   - Place at `orchestra_ml/data/openmic-2018/`

3. Run training:
   ```bash
   cd orchestra_ml
   python train.py
   ```

4. Export to CoreML:
   ```bash
   python export_coreml.py
   ```

5. Replace `Orchestra/InstrumentClassifier.mlpackage` with the newly exported model.

---

## Technologies

- **SwiftUI** — declarative UI
- **ScreenCaptureKit** — system audio capture
- **CoreML** — on-device inference
- **Accelerate / vDSP** — high-performance FFT and signal processing
- **AVFoundation** — audio resampling
- **Combine** — reactive state management
- **PyTorch + coremltools** — model training and export

---

## License

MIT License. See [LICENSE](LICENSE) for details.
