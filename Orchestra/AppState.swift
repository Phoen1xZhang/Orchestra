//
//  AppState.swift
//  Orchestra
//
//  Created by 张桐柯 on 2026/3/6.
//

import SwiftUI
import AppKit

// MARK: - App Mode

enum AppMode {
    case widget
    case orchestra
}

// MARK: - Shared State

@Observable
final class AppState {
    var mode: AppMode = .widget
}

// MARK: - Emoji Mapping
// 同时支持三字母缩写（IRMAS）和全名（OpenMIC-2018），避免因标签格式不同导致 fallback

private let instrumentEmoji: [String: String] = [
    // 三字母缩写
    "cel": "🎻", "cla": "🪈", "flu": "🪈", "gac": "🎸", "gel": "🎸",
    "org": "🎹", "pia": "🎹", "sax": "🎷", "tru": "🎺", "vio": "🎻",
    "voi": "🎤", "acc": "🪗", "ban": "🪕", "bas": "🎻", "cym": "🥁",
    "dru": "🥁", "mal": "🥁", "man": "🪕", "syn": "🎹", "uku": "🪕",
    // 全名（OpenMIC-2018 及其他可能格式）
    "cello": "🎻", "clarinet": "🪈", "flute": "🪈",
    "acoustic guitar": "🎸", "acoustic_guitar": "🎸", "guitar": "🎸",
    "electric guitar": "🎸", "electric_guitar": "🎸",
    "organ": "🎹", "piano": "🎹",
    "saxophone": "🎷", "trumpet": "🎺",
    "violin": "🎻", "voice": "🎤", "vocals": "🎤",
    "accordion": "🪗", "banjo": "🪕", "bass": "🎻",
    "cymbals": "🥁", "drums": "🥁",
    "mallet percussion": "🥁", "mallet_percussion": "🥁", "marimba": "🥁",
    "mandolin": "🪕", "synthesizer": "🎹", "synth": "🎹", "ukulele": "🪕",
]

func emojiFor(_ label: String) -> String {
    // 1. 精确匹配
    if let e = instrumentEmoji[label] { return e }
    // 2. 小写后精确匹配（防止大小写不一致）
    let lower = label.lowercased()
    if let e = instrumentEmoji[lower] { return e }
    // 3. 子串匹配兜底
    for (key, emoji) in instrumentEmoji where lower.contains(key) { return emoji }
    return "🎵"
}

// 模型输出名称 → 席位 label（3字母缩写）
// org/syn 合并到 pia（Keys 席位），其余一一对应
private let nameToSeatLabel: [String: String] = [
    // 三字母缩写自映射
    "cel": "cel", "cla": "cla", "flu": "flu", "gac": "gac", "gel": "gel",
    "pia": "pia", "sax": "sax", "tru": "tru", "vio": "vio",
    "voi": "voi", "acc": "acc", "bas": "bas", "cym": "cym",
    "dru": "dru", "mal": "mal",
    "org": "pia", "syn": "pia",   // organ/synth → Keys 席位
    // 全名
    "cello": "cel", "clarinet": "cla", "flute": "flu",
    "acoustic guitar": "gac", "acoustic_guitar": "gac",
    "electric guitar": "gel", "electric_guitar": "gel", "guitar": "gac",
    "organ": "pia", "piano": "pia", "synthesizer": "pia", "synth": "pia",
    "saxophone": "sax", "trumpet": "tru",
    "violin": "vio", "voice": "voi", "vocals": "voi",
    "accordion": "acc", "bass": "bas",
    "cymbals": "cym", "drums": "dru",
    "mallet percussion": "mal", "mallet_percussion": "mal", "marimba": "mal",
]

/// 将模型输出的乐器名称映射到席位 label；匹配不到返回 nil（表示该乐器不在席位列表中）
func seatLabelFor(_ name: String) -> String? {
    if let l = nameToSeatLabel[name] { return l }
    let lower = name.lowercased()
    if let l = nameToSeatLabel[lower] { return l }
    for (key, label) in nameToSeatLabel where lower.contains(key) { return label }
    return nil
}

// MARK: - Orchestra Seat Layout (15 instruments, arc layout)

struct InstrumentSeat {
    let label: String        // CoreML 3-letter label
    let displayName: String
    let normalizedX: Double  // 0 = left, 1 = right
    let normalizedY: Double  // 0 = top(back), 1 = bottom(front)
}

let orchestraSeats: [InstrumentSeat] = [
    // 顶部矩形 — Percussion（左上，同一水平线）
    InstrumentSeat(label: "dru", displayName: "Drums",      normalizedX: 0.13, normalizedY: 0.16),
    InstrumentSeat(label: "cym", displayName: "Cymbals",    normalizedX: 0.26, normalizedY: 0.16),
    InstrumentSeat(label: "mal", displayName: "Marimba",    normalizedX: 0.40, normalizedY: 0.16),

    // 顶部矩形 — Guitar & Accordion（右上，同一水平线）
    InstrumentSeat(label: "gac", displayName: "A.Guitar",   normalizedX: 0.60, normalizedY: 0.16),
    InstrumentSeat(label: "gel", displayName: "E.Guitar",   normalizedX: 0.74, normalizedY: 0.16),
    InstrumentSeat(label: "acc", displayName: "Accordion",  normalizedX: 0.87, normalizedY: 0.16),

    // 外层弧 — Woodwinds（左半，角度 100°–165°）
    InstrumentSeat(label: "flu", displayName: "Flute",      normalizedX: 0.049, normalizedY: 0.805),
    InstrumentSeat(label: "flu", displayName: "Flute",      normalizedX: 0.110, normalizedY: 0.608),
    InstrumentSeat(label: "cla", displayName: "Clarinet",   normalizedX: 0.253, normalizedY: 0.430),
    InstrumentSeat(label: "sax", displayName: "Saxophone",  normalizedX: 0.414, normalizedY: 0.352),

    // 外层弧 — Brass（右半，角度 15°–80°）
    InstrumentSeat(label: "tru", displayName: "Trumpet",    normalizedX: 0.951, normalizedY: 0.805),
    InstrumentSeat(label: "tru", displayName: "Trumpet",    normalizedX: 0.890, normalizedY: 0.608),
    InstrumentSeat(label: "tru", displayName: "Trumpet",    normalizedX: 0.748, normalizedY: 0.430),
    InstrumentSeat(label: "tru", displayName: "Trumpet",    normalizedX: 0.586, normalizedY: 0.352),

    // 中层弧 — Violin（左扇区，2列×3行）
    InstrumentSeat(label: "vio", displayName: "Violin",     normalizedX: 0.296, normalizedY: 0.728),
    InstrumentSeat(label: "vio", displayName: "Violin",     normalizedX: 0.234, normalizedY: 0.857),
    InstrumentSeat(label: "vio", displayName: "Violin",     normalizedX: 0.261, normalizedY: 0.682),
    InstrumentSeat(label: "vio", displayName: "Violin",     normalizedX: 0.188, normalizedY: 0.832),
    InstrumentSeat(label: "vio", displayName: "Violin",     normalizedX: 0.226, normalizedY: 0.635),
    InstrumentSeat(label: "vio", displayName: "Violin",     normalizedX: 0.141, normalizedY: 0.807),

    // 中层弧 — Cello（中扇区，2列×3行）
    InstrumentSeat(label: "cel", displayName: "Cello",      normalizedX: 0.550, normalizedY: 0.622),
    InstrumentSeat(label: "cel", displayName: "Cello",      normalizedX: 0.450, normalizedY: 0.622),
    InstrumentSeat(label: "cel", displayName: "Cello",      normalizedX: 0.559, normalizedY: 0.557),
    InstrumentSeat(label: "cel", displayName: "Cello",      normalizedX: 0.441, normalizedY: 0.557),
    InstrumentSeat(label: "cel", displayName: "Cello",      normalizedX: 0.567, normalizedY: 0.492),
    InstrumentSeat(label: "cel", displayName: "Cello",      normalizedX: 0.433, normalizedY: 0.492),

    // 中层弧 — Bass（右扇区，2列×3行）
    InstrumentSeat(label: "bas", displayName: "Bass",       normalizedX: 0.766, normalizedY: 0.857),
    InstrumentSeat(label: "bas", displayName: "Bass",       normalizedX: 0.704, normalizedY: 0.728),
    InstrumentSeat(label: "bas", displayName: "Bass",       normalizedX: 0.813, normalizedY: 0.832),
    InstrumentSeat(label: "bas", displayName: "Bass",       normalizedX: 0.739, normalizedY: 0.682),
    InstrumentSeat(label: "bas", displayName: "Bass",       normalizedX: 0.859, normalizedY: 0.807),
    InstrumentSeat(label: "bas", displayName: "Bass",       normalizedX: 0.774, normalizedY: 0.635),

    // 最内层 — Voice / Piano
    InstrumentSeat(label: "voi", displayName: "Voice",      normalizedX: 0.38,  normalizedY: 0.88),
    InstrumentSeat(label: "pia", displayName: "Piano",      normalizedX: 0.62,  normalizedY: 0.88),
]

// MARK: - Window Manager

final class WindowManager {

    static func configure(for mode: AppMode, window: NSWindow) {
        switch mode {
        case .widget:   makeWidget(window)
        case .orchestra: makeOrchestra(window)
        }
    }

    private static func makeWidget(_ window: NSWindow) {
        window.styleMask = [.borderless]
        window.level = .floating
        window.collectionBehavior = [.canJoinAllSpaces, .stationary]
        window.isMovableByWindowBackground = true
        window.backgroundColor = .clear

        let screen = window.screen ?? NSScreen.main ?? NSScreen.screens[0]
        let padding: CGFloat = 20
        let target = NSRect(
            x: screen.visibleFrame.minX + padding,
            y: screen.visibleFrame.minY + padding,
            width: 260,
            height: 80
        )
        // 一次性同时设置位置和尺寸，避免两段动画叠加导致位置偏移
        window.animator().setFrame(target, display: true)
    }

    private static func makeOrchestra(_ window: NSWindow) {
        window.styleMask = [.titled, .closable, .miniaturizable]
        window.level = .normal
        window.collectionBehavior = []
        window.isMovableByWindowBackground = false
        window.backgroundColor = .windowBackgroundColor
        window.title = "Orchestra"

        let screen = window.screen ?? NSScreen.main ?? NSScreen.screens[0]
        let w: CGFloat = 800, h: CGFloat = 600
        let target = NSRect(
            x: screen.visibleFrame.midX - w / 2,
            y: screen.visibleFrame.midY - h / 2,
            width: w,
            height: h
        )
        window.animator().setFrame(target, display: true)
    }
}
