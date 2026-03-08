//
//  AudioCapture.swift
//  Orchestra
//

import ScreenCaptureKit
import CoreMedia
import AVFoundation
import Combine

@MainActor
class AudioCapture: NSObject, ObservableObject {

    // 对外暴露：当前音量和捕获状态
    @Published var decibels: Float = -80
    @Published var isCapturing: Bool = false
    @Published var errorMessage: String?

    /// -40 dBFS 以下视为无声（背景噪音）
    var isSilent: Bool { decibels < -40 }

    // 乐器检测器（由 ContentView 通过 capture.detector 访问）
    let detector: InstrumentDetector

    private var stream: SCStream?
    private let audioQueue = DispatchQueue(label: "com.orchestra.audio", qos: .userInteractive)

    override init() {
        do {
            detector = try InstrumentDetector()
        } catch {
            fatalError("无法加载 InstrumentClassifier 模型：\(error)")
        }
        super.init()
    }

    // MARK: - 开始捕获

    func start() async {
        do {
            // 1. 获取系统可捕获的内容（同时触发权限请求）
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)

            guard let display = content.displays.first else {
                errorMessage = "未找到显示器"
                return
            }

            // 2. 过滤器：捕获整个显示器的所有声音
            let filter = SCContentFilter(display: display, excludingApplications: [], exceptingWindows: [])

            // 3. 配置：只要音频，视频压到最低
            let config = SCStreamConfiguration()
            config.capturesAudio = true
            config.sampleRate = 48000
            config.channelCount = 2
            config.width = 2
            config.height = 2
            config.minimumFrameInterval = CMTime(value: 1, timescale: 1)

            // 4. 创建并启动流
            stream = SCStream(filter: filter, configuration: config, delegate: self)
            try stream?.addStreamOutput(self, type: .audio, sampleHandlerQueue: audioQueue)
            try stream?.addStreamOutput(self, type: .screen, sampleHandlerQueue: audioQueue)
            try await stream?.startCapture()

            isCapturing = true
            errorMessage = nil
            print("音频捕获已启动")

        } catch {
            errorMessage = error.localizedDescription
            print("启动失败：\(error)")
        }
    }

    // MARK: - 停止捕获

    func stop() async {
        do {
            try await stream?.stopCapture()
            stream = nil
            isCapturing = false
            decibels = -80
        } catch {
            print("停止失败：\(error)")
        }
    }
}

// MARK: - 接收音频样本

extension AudioCapture: SCStreamOutput {

    @objc func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio else { return }

        // withAudioBufferList 会自动按实际 channel 数分配正确的 AudioBufferList
        do {
            try sampleBuffer.withAudioBufferList { audioBufferList, _ in
                let buffers = UnsafeMutableAudioBufferListPointer(audioBufferList.unsafeMutablePointer)

                var sumOfSquares: Float = 0
                var totalSamples = 0

                // 遍历每个 channel（非交错格式下每个 channel 是独立 buffer）
                for buffer in buffers {
                    guard let data = buffer.mData else { continue }
                    let count = Int(buffer.mDataByteSize) / MemoryLayout<Float32>.size
                    let samples = UnsafeBufferPointer(
                        start: data.assumingMemoryBound(to: Float32.self),
                        count: count
                    )
                    sumOfSquares += samples.reduce(0) { $0 + $1 * $1 }
                    totalSamples += count
                }

                guard totalSamples > 0 else { return }

                let rms = sqrt(sumOfSquares / Float(totalSamples))
                let db = 20 * log10(max(rms, 1e-9))

                Task { @MainActor in
                    self.decibels = db
                }
            }
        } catch {
            // buffer 尚未就绪，跳过本帧
        }

        // 转发给乐器检测器（在同一 audioQueue 上，detector 方法是 nonisolated）
        detector.processAudioBuffer(sampleBuffer)
    }
}

// MARK: - 处理流错误

extension AudioCapture: SCStreamDelegate {

    nonisolated func stream(_ stream: SCStream, didStopWithError error: Error) {
        Task { @MainActor in
            self.isCapturing = false
            self.errorMessage = error.localizedDescription
            print("流中断：\(error)")
        }
    }
}
