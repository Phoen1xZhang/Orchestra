//
//  WidgetView.swift
//  Orchestra
//
//  Created by 张桐柯 on 2026/3/6.
//

import SwiftUI

struct WidgetView: View {
    @Environment(AppState.self) private var appState
    @ObservedObject var capture: AudioCapture

    var body: some View {
        HStack(spacing: 10) {

            // 播放 / 停止按钮
            Button {
                Task {
                    if capture.isCapturing {
                        await capture.stop()
                    } else {
                        await capture.start()
                    }
                }
            } label: {
                Image(systemName: capture.isCapturing ? "stop.circle.fill" : "play.circle.fill")
                    .font(.title2)
                    .foregroundStyle(capture.isCapturing ? Color.red : Color.accentColor)
            }
            .buttonStyle(.plain)

            // 检测到的乐器 emoji（跳动）
            if !capture.isCapturing {
                Text("点击播放")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            } else if capture.isSilent || capture.detector.detectedInstruments.isEmpty {
                Text("👂")
                    .font(.title2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            } else {
                // 只显示能映射到席位 label 的乐器（ban/man/uku 等映射不到，自动过滤）
                let allowedLabels = Set(orchestraSeats.map { $0.label })
                let visible = capture.detector.detectedInstruments
                    .filter { seatLabelFor($0.name).map { allowedLabels.contains($0) } ?? false }
                if visible.isEmpty {
                    Text("👂")
                        .font(.title2)
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    HStack(spacing: 4) {
                        ForEach(visible, id: \.name) { item in
                            BouncingEmoji(emoji: emojiFor(item.name))
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }

            // 展开按钮
            Button {
                appState.mode = .orchestra
            } label: {
                Image(systemName: "arrow.up.backward.and.arrow.down.forward")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .frame(width: 260)
    }
}

// MARK: - Bouncing Emoji（Widget 模式用，只要出现就持续跳动）

struct BouncingEmoji: View {
    let emoji: String
    @State private var scale: CGFloat = 1.0

    var body: some View {
        Text(emoji)
            .font(.title)
            .scaleEffect(scale)
            .onAppear {
                withAnimation(
                    .spring(response: 0.35, dampingFraction: 0.4)
                    .repeatForever(autoreverses: true)
                ) {
                    scale = 1.3
                }
            }
    }
}
