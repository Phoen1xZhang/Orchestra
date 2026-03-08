//
//  ContentView.swift
//  Orchestra
//
//  Created by 张桐柯 on 2026/3/6.
//

import SwiftUI

struct ContentView: View {
    @Environment(AppState.self) private var appState
    @StateObject private var capture = AudioCapture()

    var body: some View {
        Group {
            switch appState.mode {
            case .widget:
                WidgetView(capture: capture)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
                    .overlay(
                        RoundedRectangle(cornerRadius: 16)
                            .strokeBorder(Color.white.opacity(0.12), lineWidth: 1)
                    )
            case .orchestra:
                OrchestraFullView(capture: capture)
            }
        }
        .animation(.spring(response: 0.4, dampingFraction: 0.75), value: appState.mode == .widget)
    }
}

#Preview {
    ContentView()
        .environment(AppState())
}
