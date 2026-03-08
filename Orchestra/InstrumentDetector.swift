//
//  InstrumentDetector.swift
//  Orchestra
//
//  Buffers resampled audio, computes mel spectrograms, and runs CoreML inference
//  every 0.5 seconds (sliding 1-second window with 50% overlap).
//

import AVFoundation
import Combine
import CoreML

final class InstrumentDetector: ObservableObject {

    // ── Published state (updated on main thread) ──────────────────────────────
    @Published var detectedInstruments: [(name: String, probability: Float)] = []

    // ── Audio format constants ────────────────────────────────────────────────
    private let inputSampleRate: Double  = 48000
    private let targetSampleRate: Double = 22050
    private let windowSamples: Int       = 22050   // 1 second at 22050 Hz
    private let hopSamples: Int          = 11025   // 0.5 second slide

    // ── CoreML model & metadata (immutable after init — thread-safe) ──────────
    private let model: InstrumentClassifier
    private let labels: [String]
    private let thresholds: [Float]

    // ── AVAudioConverter (immutable after init — thread-safe) ─────────────────
    private let inputFormat:  AVAudioFormat
    private let outputFormat: AVAudioFormat
    private let converter:    AVAudioConverter

    // ── Mel computer (used only on inferenceQueue — effectively serial) ───────
    private let melComputer = MelSpectrogramComputer()

    // ── Audio buffer — accessed only on audioSerialQueue ─────────────────────
    private var audioBuffer: [Float] = []
    private var newSamplesCount: Int = 0
    private let audioSerialQueue = DispatchQueue(label: "com.orchestra.audioBuffer",
                                                 qos: .userInteractive)
    private let inferenceQueue   = DispatchQueue(label: "com.orchestra.inference",
                                                 qos: .userInitiated)

    // ── Init ──────────────────────────────────────────────────────────────────

    init() throws {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        model = try InstrumentClassifier(configuration: config)

        // Parse user-defined metadata written by export_coreml.py
        let meta = model.model.modelDescription.metadata[
            MLModelMetadataKey.creatorDefinedKey
        ] as? [String: String] ?? [:]

        labels = meta["instrument_labels"]?
            .components(separatedBy: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) } ?? []

        // 最低阈值强制 0.4，忽略模型元数据中更低的值
        let minimumThreshold: Float = 0.5
        if let threshStr = meta["per_class_thresholds"] {
            thresholds = threshStr.components(separatedBy: ",")
                .compactMap { Float($0.trimmingCharacters(in: .whitespaces)) }
                .map { max($0, minimumThreshold) }
        } else {
            let fallback = max(Float(meta["threshold"] ?? "0.5") ?? 0.5, minimumThreshold)
            thresholds = [Float](repeating: fallback, count: max(labels.count, 1))
        }

        // AVAudioConverter: 48 kHz stereo (non-interleaved) → 22050 Hz mono
        inputFormat  = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                     sampleRate: inputSampleRate,
                                     channels: 2,
                                     interleaved: false)!
        outputFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                     sampleRate: targetSampleRate,
                                     channels: 1,
                                     interleaved: false)!
        converter = AVAudioConverter(from: inputFormat, to: outputFormat)!
    }

    // ── Called from AudioCapture's audioQueue ─────────────────────────────────

    func processAudioBuffer(_ sampleBuffer: CMSampleBuffer) {
        guard let pcmStereo = makePCMBuffer(from: sampleBuffer) else { return }
        guard let pcmMono   = resample(pcmStereo) else { return }

        let frameCount = Int(pcmMono.frameLength)
        guard frameCount > 0, let channelData = pcmMono.floatChannelData else { return }
        let newSamples = Array(UnsafeBufferPointer(start: channelData[0], count: frameCount))

        audioSerialQueue.async { [self] in
            accumulateAndMaybeInfer(newSamples)
        }
    }

    // ── CMSampleBuffer → AVAudioPCMBuffer (stereo 48 kHz) ────────────────────

    private func makePCMBuffer(from sampleBuffer: CMSampleBuffer) -> AVAudioPCMBuffer? {
        var result: AVAudioPCMBuffer?
        try? sampleBuffer.withAudioBufferList { abl, _ in
            let buffers   = UnsafeMutableAudioBufferListPointer(abl.unsafeMutablePointer)
            guard let first = buffers.first,
                  let data  = first.mData else { return }
            let nFrames = Int(first.mDataByteSize) / MemoryLayout<Float32>.size
            guard nFrames > 0,
                  let pcm = AVAudioPCMBuffer(pcmFormat: inputFormat,
                                             frameCapacity: AVAudioFrameCount(nFrames))
            else { return }
            pcm.frameLength = AVAudioFrameCount(nFrames)

            for (ch, buf) in buffers.enumerated() where ch < 2 {
                guard let src = buf.mData,
                      let dst = pcm.floatChannelData?[ch] else { continue }
                memcpy(dst,
                       src.assumingMemoryBound(to: Float32.self),
                       nFrames * MemoryLayout<Float32>.size)
            }
            result = pcm
        }
        return result
    }

    // ── Resample via AVAudioConverter ─────────────────────────────────────────

    private func resample(_ input: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        let ratio    = targetSampleRate / inputSampleRate
        let capacity = AVAudioFrameCount(Double(input.frameLength) * ratio + 1)
        guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat,
                                             frameCapacity: capacity) else { return nil }
        var inputConsumed = false
        var convError: NSError?
        let status = converter.convert(to: output, error: &convError) { _, outStatus in
            if inputConsumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            inputConsumed = true
            outStatus.pointee = .haveData
            return input
        }
        guard status != .error else { return nil }
        return output
    }

    // ── Sample accumulation (runs on audioSerialQueue) ────────────────────────

    private func accumulateAndMaybeInfer(_ samples: [Float]) {
        audioBuffer.append(contentsOf: samples)
        newSamplesCount += samples.count

        if audioBuffer.count > windowSamples {
            audioBuffer.removeFirst(audioBuffer.count - windowSamples)
        }

        guard audioBuffer.count >= windowSamples,
              newSamplesCount   >= hopSamples else { return }

        newSamplesCount = 0
        let snapshot = audioBuffer   // value copy — safe to hand off

        inferenceQueue.async { [self] in
            runInference(on: snapshot)
        }
    }

    // ── CoreML inference (runs on inferenceQueue) ─────────────────────────────

    private func runInference(on samples: [Float]) {
        // 1. Mel spectrogram → [128 × 128] = 16384 floats
        let melFlat = melComputer.compute(samples: samples)

        // 2. Fill MLMultiArray via raw pointer (avoids slow NSNumber boxing)
        guard let mlArray = try? MLMultiArray(shape: [1, 1, 128, 128],
                                               dataType: .float32) else { return }
        mlArray.withUnsafeMutableBytes { ptr, _ in
            guard let dst = ptr.baseAddress else { return }
            melFlat.withUnsafeBytes { src in
                guard let srcPtr = src.baseAddress else { return }
                memcpy(dst, srcPtr, 128 * 128 * MemoryLayout<Float32>.size)
            }
        }

        // 3. Run model
        let input = InstrumentClassifierInput(mel_input: mlArray)
        guard let output = try? model.prediction(input: input) else { return }

        // 4. Extract probabilities
        let probArray = output.probabilities
        let count     = probArray.count
        var probs     = [Float](repeating: 0, count: count)
        probArray.withUnsafeMutableBytes { ptr, _ in
            guard let src = ptr.baseAddress else { return }
            memcpy(&probs, src, count * MemoryLayout<Float32>.size)
        }

        // 5. Apply per-class thresholds, sort by confidence
        var detected: [(name: String, probability: Float)] = []
        for i in 0..<min(count, labels.count) {
            let thr = i < thresholds.count ? thresholds[i] : 0.35
            if probs[i] >= thr {
                detected.append((name: labels[i], probability: probs[i]))
            }
        }
        detected.sort { $0.probability > $1.probability }

        // 6. Publish on main thread
        DispatchQueue.main.async { [weak self] in
            self?.detectedInstruments = detected
        }
    }
}
