//
//  OrchestraApp.swift
//  Orchestra
//
//  Created by 张桐柯 on 2026/3/6.
//

import SwiftUI
import AppKit

@main
struct OrchestraApp: App {
    @State private var appState = AppState()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environment(appState)
                .onAppear {
                    configureInitialWindow()
                }
                .onChange(of: appState.mode) { _, newMode in
                    guard let window = NSApp.windows.first else { return }
                    NSAnimationContext.runAnimationGroup { ctx in
                        ctx.duration = 0.35
                        ctx.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
                        WindowManager.configure(for: newMode, window: window)
                    }
                }
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
        .defaultSize(width: 260, height: 80)
    }

    private func configureInitialWindow() {
        guard let window = NSApp.windows.first else { return }
        window.level = .floating
        window.collectionBehavior = [.canJoinAllSpaces, .stationary]
        window.isMovableByWindowBackground = true
        window.backgroundColor = .clear
        window.hasShadow = true
        window.styleMask = [.borderless]

        if let screen = NSScreen.main {
            let padding: CGFloat = 20
            window.setFrameOrigin(NSPoint(
                x: screen.visibleFrame.minX + padding,
                y: screen.visibleFrame.minY + padding
            ))
        }
    }
}
