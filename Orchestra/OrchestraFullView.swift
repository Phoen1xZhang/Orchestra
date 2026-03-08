//
//  OrchestraFullView.swift
//  Orchestra
//
//  Created by 张桐柯 on 2026/3/6.
//

import SwiftUI

struct OrchestraFullView: View {
    @Environment(AppState.self) private var appState
    @ObservedObject var capture: AudioCapture

    private var level: Double {
        let clamped = max(-60, min(0, Double(capture.decibels)))
        return (clamped + 60) / 60
    }

    var body: some View {
        // 单个 TimelineView 覆盖整个视图：
        // 每帧直接读 capture.detector.detectedInstruments 的实时值，
        // 彻底绕开 @Published 传播链断裂问题。
        TimelineView(.animation(minimumInterval: 1.0 / 20)) { ctx in
            let t = ctx.date.timeIntervalSince1970
            // 在 closure 内读取，保证每次都是最新值
            // 以席位 label 为 key，避免共享 emoji 的乐器（vio/cel/bas）互相误触发
            let detected: Set<String> = capture.isSilent
                ? []
                : Set(capture.detector.detectedInstruments.compactMap { seatLabelFor($0.name) })

            ZStack(alignment: .top) {
                // 背景
                LinearGradient(
                    colors: [Color(white: 0.06), Color(white: 0.13)],
                    startPoint: .top, endPoint: .bottom
                )
                .ignoresSafeArea()

                GeometryReader { geo in
                    let w = geo.size.width, h = geo.size.height

                    // 分隔线：同心半圆弧 + 放射线 + 顶部矩形分割
                    // 圆心坐标：(w/2, h)，即窗口底部中心
                    Canvas { ctx, size in
                        let cx = w / 2
                        let cy = h
                        let style = StrokeStyle(lineWidth: 1, dash: [5, 5])
                        let color = GraphicsContext.Shading.color(.white.opacity(0.18))

                        // 1. 内层半圆弧 r=170：分隔 voice/piano 与弦乐区
                        // 2. 中层半圆弧 r=335：分隔弦乐区与木管/铜管区
                        // 3. 外层弧 r=440：分隔木管/铜管区与顶部矩形（裁剪到窗口）
                        for r in [170.0, 335.0, 440.0] {
                            var path = Path()
                            // 左交点（角度 180°）
                            let lx = cx - r, ly = cy
                            // 右交点（角度 0°）
                            let rx = cx + r, ry = cy
                            // 顶点（角度 90°）
                            let tx = cx, ty = cy - r
                            // 用两段二阶曲线近似半圆：左端 → 顶 → 右端
                            // 左控制点：(cx - r, cy - r)，右控制点：(cx + r, cy - r)
                            let startX = max(0, lx), startY = min(ly, h)
                            let endX   = min(w, rx),  endY   = min(ry, h)
                            // 只画上半部分（y < cy）
                            path.move(to: CGPoint(x: startX, y: startY))
                            path.addQuadCurve(
                                to:      CGPoint(x: tx, y: ty),
                                control: CGPoint(x: cx - r, y: cy - r)
                            )
                            path.addQuadCurve(
                                to:      CGPoint(x: endX, y: endY),
                                control: CGPoint(x: cx + r, y: cy - r)
                            )
                            ctx.stroke(path, with: color, style: style)
                        }

                        // 4. 放射线：violin | cello 分界（115°）
                        // 5. 放射线：cello | bass 分界（65°）
                        for angleDeg in [115.0, 65.0] {
                            let rad = angleDeg * .pi / 180
                            let cosA = cos(rad), sinA = sin(rad)
                            var path = Path()
                            path.move(to: CGPoint(x: cx + 170 * cosA, y: cy - 170 * sinA))
                            path.addLine(to: CGPoint(x: cx + 335 * cosA, y: cy - 335 * sinA))
                            ctx.stroke(path, with: color, style: style)
                        }

                        // 6. 放射线：woodwinds | brass 分界（90°，竖线）从 r=335 到 r=440
                        do {
                            var path = Path()
                            path.move(to: CGPoint(x: cx, y: cy - 335))
                            path.addLine(to: CGPoint(x: cx, y: cy - 440))
                            ctx.stroke(path, with: color, style: style)
                        }

                        // 7. 顶部竖线 x=cx，从 y=0 到外层弧顶 y=cy-440
                        do {
                            var path = Path()
                            path.move(to: CGPoint(x: cx, y: 0))
                            path.addLine(to: CGPoint(x: cx, y: cy - 440))
                            ctx.stroke(path, with: color, style: style)
                        }

                    }
                    .frame(width: w, height: h)

                    // 声部水印
                    SectionLabels(width: w, height: h)

                    // 乐器席位 — 直接在 closure 里计算 active 和 phase
                    ForEach(orchestraSeats.indices, id: \.self) { i in
                        let seat = orchestraSeats[i]
                        let active = detected.contains(seat.label)
                        // 每个乐器相位略有偏移，跳动更自然
                        let phase: CGFloat = active
                            ? CGFloat(abs(sin(t * .pi * 1.4 + Double(i) * 0.4)))
                            : 0

                        Text(emojiFor(seat.label))
                            .font(.system(size: 30))
                            .scaleEffect(1.0 + 0.32 * phase)
                            .shadow(
                                color: active
                                    ? Color.accentColor.opacity(0.4 + 0.5 * phase)
                                    : .clear,
                                radius: 5 + 5 * phase
                            )
                            .position(
                                x: w * seat.normalizedX,
                                y: h * seat.normalizedY
                            )
                    }
                }

                // 顶栏
                HStack(alignment: .center) {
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

                    GeometryReader { g in
                        let count = 36
                        let gap: CGFloat = 2
                        let bw = (g.size.width - CGFloat(count - 1) * gap) / CGFloat(count)
                        let mh = g.size.height
                        HStack(spacing: gap) {
                            ForEach(0..<count, id: \.self) { i in
                                let fi = Double(i), n = Double(count)
                                let wave = 0.7 + 0.3 * sin(t * (2.0 + fi / n * 3.0) + fi * 0.4)
                                let ratio = CGFloat(level * wave)
                                let bh = max(1.5, ratio * mh)
                                RoundedRectangle(cornerRadius: 1)
                                    .fill(spectrumColor(ratio))
                                    .frame(width: bw, height: bh)
                                    .frame(maxHeight: mh, alignment: .bottom)
                            }
                        }
                    }
                    .frame(height: 20)

                    Text(capture.isCapturing
                         ? String(format: "%.1f dBFS", capture.decibels)
                         : "未捕获")
                        .font(.system(.caption2, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .frame(width: 72, alignment: .trailing)

                    Spacer(minLength: 12)

                    Button {
                        appState.mode = .widget
                    } label: {
                        Image(systemName: "arrow.down.forward.and.arrow.up.backward")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .padding(7)
                            .background(.ultraThinMaterial, in: Circle())
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 16)
                .padding(.top, 12)

                if let err = capture.errorMessage {
                    Text(err)
                        .font(.caption2)
                        .foregroundStyle(.red)
                        .padding(.top, 48)
                }
            }
        }
        .frame(width: 800, height: 600)
    }

    private func spectrumColor(_ ratio: CGFloat) -> Color {
        // 4-stop orchestra palette（饱和度 0.45–0.60，避开绿色）：
        //   深海蓝 → 暖金（经由紫/玫红绕行）→ 琥珀 → 深红
        let r = max(0, min(1, Double(ratio)))
        struct Stop { var pos, h, s, b: Double }
        let stops: [Stop] = [
            Stop(pos: 0.00, h: 0.62, s: 0.45, b: 0.42),  // 深海蓝
            Stop(pos: 0.30, h: 0.11, s: 0.53, b: 0.72),  // 暖金
            Stop(pos: 0.65, h: 0.06, s: 0.58, b: 0.68),  // 琥珀
            Stop(pos: 1.00, h: 0.98, s: 0.60, b: 0.56),  // 深红
        ]
        var idx = stops.count - 2
        for i in 0..<(stops.count - 1) where r <= stops[i + 1].pos {
            idx = i; break
        }
        let a = stops[idx], b = stops[idx + 1]
        let t = (r - a.pos) / (b.pos - a.pos)
        // 取短弧插值——蓝→金时走长路（经紫/玫红），避开绿色
        var dh = b.h - a.h
        if dh > 0.5 { dh -= 1.0 } else if dh < -0.5 { dh += 1.0 }
        var h = a.h + t * dh
        if h < 0 { h += 1.0 } else if h >= 1 { h -= 1.0 }
        return Color(hue: h,
                     saturation: a.s + t * (b.s - a.s),
                     brightness: a.b + t * (b.b - a.b))
    }
}

// MARK: - 声部水印标签

private struct SectionLabels: View {
    let width: CGFloat
    let height: CGFloat

    private let sections: [(label: String, x: Double, y: Double)] = [
        ("PERCUSSION",          0.25, 0.09),
        ("GUITAR · ACCORDION",  0.75, 0.09),
        ("WOODWINDS",           0.15, 0.48),
        ("BRASS",               0.85, 0.48),
        ("VIOLIN",              0.21, 0.75),
        ("CELLO",               0.50, 0.62),
        ("BASS",                0.79, 0.75),
        ("VOICE",               0.37, 0.95),
        ("PIANO",               0.63, 0.95),
    ]

    var body: some View {
        ForEach(sections, id: \.label) { s in
            Text(s.label)
                .font(.system(size: 9, weight: .semibold, design: .rounded))
                .kerning(1.8)
                .foregroundStyle(.white.opacity(0.15))
                .position(x: width * s.x, y: height * s.y)
        }
    }
}
