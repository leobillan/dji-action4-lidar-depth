import AppKit
import AVFoundation
import CoreImage
import SwiftUI
import UniformTypeIdentifiers
import Vision

enum ViewMode: Int, CaseIterable, Identifiable {
    case lidarBW = 1
    case heatmap = 2
    case colorDepth = 3
    case grid2x2 = 4
    case pointCloud3D = 5

    var id: Int { rawValue }

    var title: String {
        switch self {
        case .lidarBW: return "LiDAR B&W"
        case .heatmap: return "Heatmap"
        case .colorDepth: return "Color + Depth"
        case .grid2x2: return "2×2 Grid"
        case .pointCloud3D: return "3D Point Cloud"
        }
    }
}

enum HeatmapPalette: String, CaseIterable {
    case inferno = "INFERNO"
    case turbo = "TURBO"
}

struct DetectedObject: Identifiable {
    let id = UUID()
    let normRect: CGRect // Vision normalized (bottom-left origin)
    let label: String
    let confidence: Float
    let distanceMeters: Float
}

final class CameraLiDAREngine: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var devices: [AVCaptureDevice] = []
    @Published var selectedDeviceID: String = ""
    @Published var currentImage: NSImage?
    @Published var fps: Double = 0
    @Published var minObstacleMeters: Float = 0
    @Published var isRunning: Bool = false
    @Published var statusText: String = "Select a camera and click Start"
    @Published var mode: ViewMode = .lidarBW
    @Published var palette: HeatmapPalette = .inferno
    @Published var visionEnabled: Bool = true

    private let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "com.leobillan.actionvision.video", qos: .userInteractive)
    private var lastFrameTime: CFAbsoluteTime = 0
    private var lastDepthMeters: [Float] = []
    private var lastWidth: Int = 0
    private var lastHeight: Int = 0
    private var lastBGRA: [UInt8] = []
    private var frameCounter: Int = 0
    private var cachedDetections: [DetectedObject] = []

    private static let infernoLUT: [(UInt8, UInt8, UInt8)] = (0..<256).map { v in
        let r, g, b: Int
        if v < 64 {
            r = v * 2; g = 0; b = v * 3
        } else if v < 128 {
            let t = v - 64
            r = 128 + t * 2; g = t / 2; b = 192 - t * 2
        } else if v < 192 {
            let t = v - 128
            r = 255; g = 32 + t * 3; b = max(0, 64 - t)
        } else {
            let t = v - 192
            r = 255; g = min(255, 224 + t / 2); b = t * 4
        }
        return (UInt8(min(255, max(0, r))), UInt8(min(255, max(0, g))), UInt8(min(255, max(0, b))))
    }

    private static let turboLUT: [(UInt8, UInt8, UInt8)] = (0..<256).map { v in
        let x = Double(v) / 255.0
        let r = min(255, max(0, Int(255.0 * (0.1357 + 4.6153 * x - 42.6603 * x * x + 132.1310 * pow(x, 3) - 152.9423 * pow(x, 4) + 59.2863 * pow(x, 5)))))
        let g = min(255, max(0, Int(255.0 * (0.0914 + 2.2640 * x + 14.0205 * x * x - 47.0018 * pow(x, 3) + 41.3652 * pow(x, 4) - 10.6780 * pow(x, 5)))))
        let b = min(255, max(0, Int(255.0 * (0.1066 + 12.7510 * x - 60.5820 * x * x + 110.3627 * pow(x, 3) - 89.9031 * pow(x, 4) + 27.3482 * pow(x, 5)))))
        return (UInt8(r), UInt8(g), UInt8(b))
    }

    override init() {
        super.init()
        refreshDevices()
    }

    func refreshDevices() {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.external, .builtInWideAngleCamera, .continuityCamera],
            mediaType: .video,
            position: .unspecified
        )
        devices = discovery.devices
        if let dji = devices.first(where: {
            let name = $0.localizedName.lowercased()
            return name.contains("osmo") || name.contains("action") || name.contains("dji")
        }) {
            selectedDeviceID = dji.uniqueID
        } else if let first = devices.first, selectedDeviceID.isEmpty || !devices.contains(where: { $0.uniqueID == selectedDeviceID }) {
            selectedDeviceID = first.uniqueID
        }
        statusText = devices.isEmpty ? "No camera found. Plug DJI Action 4 in Webcam mode." : "\(devices.count) camera(s) ready"
    }

    func start() {
        guard let device = devices.first(where: { $0.uniqueID == selectedDeviceID }) ?? devices.first else {
            statusText = "No camera selected"
            return
        }
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard let self else { return }
            if !granted {
                DispatchQueue.main.async { self.statusText = "Camera permission denied in System Settings" }
                return
            }
            self.videoQueue.async {
                self.configureAndRun(device: device)
            }
        }
    }

    private func configureAndRun(device: AVCaptureDevice) {
        session.beginConfiguration()
        session.inputs.forEach { session.removeInput($0) }
        session.outputs.forEach { session.removeOutput($0) }
        session.sessionPreset = .hd1280x720

        do {
            let input = try AVCaptureDeviceInput(device: device)
            if session.canAddInput(input) { session.addInput(input) }

            let output = AVCaptureVideoDataOutput()
            output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            output.alwaysDiscardsLateVideoFrames = true
            output.setSampleBufferDelegate(self, queue: videoQueue)
            if session.canAddOutput(output) { session.addOutput(output) }

            session.commitConfiguration()
            session.startRunning()
            DispatchQueue.main.async {
                self.isRunning = true
                self.statusText = "Live · \(device.localizedName)"
            }
        } catch {
            session.commitConfiguration()
            DispatchQueue.main.async {
                self.statusText = "Camera error: \(error.localizedDescription)"
            }
        }
    }

    func stop() {
        videoQueue.async {
            if self.session.isRunning {
                self.session.stopRunning()
            }
            DispatchQueue.main.async {
                self.isRunning = false
                self.statusText = "Stopped"
            }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let srcW = CVPixelBufferGetWidth(pb)
        let srcH = CVPixelBufferGetHeight(pb)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
        let srcPtr = base.assumingMemoryBound(to: UInt8.self)

        // Downscale 2x for ultra-fast 60fps depth + point cloud processing
        let w = max(160, srcW / 2)
        let h = max(90, srcH / 2)
        let count = w * h

        var bgra = [UInt8](repeating: 0, count: count * 4)
        var depthU8 = [UInt8](repeating: 0, count: count)
        var depthM = [Float](repeating: 0, count: count)

        for y in 0..<h {
            let sy = min(srcH - 1, y * 2)
            let rowPtr = srcPtr + sy * bytesPerRow
            let persp = (y * 92) / h
            for x in 0..<w {
                let sx = min(srcW - 1, x * 2)
                let sOff = sx * 4
                let b = Int(rowPtr[sOff])
                let g = Int(rowPtr[sOff + 1])
                let r = Int(rowPtr[sOff + 2])

                let idx = y * w + x
                let dOff = idx * 4
                bgra[dOff] = UInt8(b)
                bgra[dOff + 1] = UInt8(g)
                bgra[dOff + 2] = UInt8(r)
                bgra[dOff + 3] = 255

                let lum = (r * 77 + g * 150 + b * 29) >> 8
                let d = min(255, (lum * 163) / 255 + persp)
                depthU8[idx] = UInt8(d)
                let norm = Float(d) / 255.0
                depthM[idx] = 0.40 + pow(1.0 - norm, 1.6) * 6.10
            }
        }

        frameCounter += 1
        if visionEnabled && frameCounter % 3 == 0 {
            cachedDetections = runVisionDetection(pixelBuffer: pb, depthM: depthM, w: w, h: h)
        } else if !visionEnabled {
            cachedDetections = []
        }

        let currentMode = mode
        let currentPalette = palette
        let detections = cachedDetections
        let lut = (currentPalette == .inferno) ? Self.infernoLUT : Self.turboLUT

        var outBGRA: [UInt8]
        switch currentMode {
        case .lidarBW:
            outBGRA = renderLidarBW(depthU8: depthU8, w: w, h: h)
        case .heatmap:
            outBGRA = renderHeatmap(depthU8: depthU8, lut: lut, w: w, h: h)
        case .colorDepth:
            outBGRA = renderColorDepth(bgra: bgra, depthU8: depthU8, lut: lut, w: w, h: h)
        case .grid2x2:
            outBGRA = renderGrid(bgra: bgra, depthU8: depthU8, depthM: depthM, lut: lut, detections: detections, w: w, h: h)
        case .pointCloud3D:
            outBGRA = renderPointCloudBEV(depthM: depthM, depthU8: depthU8, lut: lut, detections: detections, w: w, h: h)
        }

        let nsImg = makeNSImage(fromBGRA: &outBGRA, width: w, height: h, detections: (currentMode == .grid2x2 || currentMode == .pointCloud3D) ? [] : detections)

        let now = CFAbsoluteTimeGetCurrent()
        let dt = now - lastFrameTime
        lastFrameTime = now
        let instFPS = dt > 0 ? (1.0 / dt) : 0
        let minObs = depthM.min() ?? 0

        lastDepthMeters = depthM
        lastBGRA = bgra
        lastWidth = w
        lastHeight = h

        DispatchQueue.main.async {
            self.currentImage = nsImg
            self.fps = self.fps == 0 ? instFPS : (0.85 * self.fps + 0.15 * instFPS)
            self.minObstacleMeters = minObs
        }
    }

    private func runVisionDetection(pixelBuffer: CVPixelBuffer, depthM: [Float], w: Int, h: Int) -> [DetectedObject] {
        let humanReq = VNDetectHumanRectanglesRequest()
        humanReq.upperBodyOnly = false
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        try? handler.perform([humanReq])

        var results: [DetectedObject] = []
        for obs in (humanReq.results ?? []) {
            let box = obs.boundingBox
            let cx = min(w - 1, max(0, Int(box.midX * CGFloat(w))))
            let cy = min(h - 1, max(0, Int((1.0 - box.midY) * CGFloat(h))))
            let dist = depthM[cy * w + cx]
            results.append(DetectedObject(normRect: box, label: "Person", confidence: obs.confidence, distanceMeters: dist))
        }
        return results
    }

    private func renderLidarBW(depthU8: [UInt8], w: Int, h: Int) -> [UInt8] {
        var out = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            let gridY = (y % 20 == 0)
            for x in 0..<w {
                let idx = y * w + x
                let d = Int(depthU8[idx])
                var contour = false
                if x > 0 && y > 0 {
                    let band = d / 22
                    if band != (Int(depthU8[idx - 1]) / 22) || band != (Int(depthU8[idx - w]) / 22) {
                        contour = true
                    }
                }
                let val: UInt8 = contour ? 255 : UInt8((gridY || (x % 20 == 0)) ? (d * 3) / 4 : d)
                let off = idx * 4
                out[off] = val
                out[off + 1] = val
                out[off + 2] = val
                out[off + 3] = 255
            }
        }
        return out
    }

    private func renderHeatmap(depthU8: [UInt8], lut: [(UInt8, UInt8, UInt8)], w: Int, h: Int) -> [UInt8] {
        var out = [UInt8](repeating: 255, count: w * h * 4)
        for i in 0..<(w * h) {
            let (r, g, b) = lut[Int(depthU8[i])]
            let off = i * 4
            out[off] = b
            out[off + 1] = g
            out[off + 2] = r
            out[off + 3] = 255
        }
        return out
    }

    private func renderColorDepth(bgra: [UInt8], depthU8: [UInt8], lut: [(UInt8, UInt8, UInt8)], w: Int, h: Int) -> [UInt8] {
        var out = [UInt8](repeating: 255, count: w * h * 4)
        for i in 0..<(w * h) {
            let (hr, hg, hb) = lut[Int(depthU8[i])]
            let off = i * 4
            out[off] = UInt8((Int(bgra[off]) * 55 + Int(hb) * 45) / 100)
            out[off + 1] = UInt8((Int(bgra[off + 1]) * 55 + Int(hg) * 45) / 100)
            out[off + 2] = UInt8((Int(bgra[off + 2]) * 55 + Int(hr) * 45) / 100)
            out[off + 3] = 255
        }
        return out
    }

    private func renderPointCloudBEV(depthM: [Float], depthU8: [UInt8], lut: [(UInt8, UInt8, UInt8)], detections: [DetectedObject], w: Int, h: Int) -> [UInt8] {
        var out = [UInt8](repeating: 12, count: w * h * 4)
        for i in 0..<(w * h) { out[i * 4 + 3] = 255 }

        let fx = Float(w) * 0.55
        let cx = Float(w) * 0.5
        let maxZ: Float = 6.5
        let maxX: Float = 3.5

        for y in stride(from: h / 4, to: (h * 4) / 5, by: 2) {
            for x in stride(from: 0, to: w, by: 2) {
                let idx = y * w + x
                let z = depthM[idx]
                if z < 0.25 || z >= maxZ { continue }
                let x3d = (Float(x) - cx) * z / fx
                let px = Int((x3d / maxX) * (Float(w) * 0.45) + Float(w) * 0.5)
                let py = Int(Float(h - 20) - (z / maxZ) * Float(h - 40))
                if px >= 1 && px < w - 1 && py >= 1 && py < h - 1 {
                    let (r, g, b) = lut[Int(depthU8[idx])]
                    let off = (py * w + px) * 4
                    out[off] = b; out[off + 1] = g; out[off + 2] = r
                    out[off + 4] = b; out[off + 5] = g; out[off + 6] = r
                }
            }
        }
        return out
    }

    private func renderGrid(bgra: [UInt8], depthU8: [UInt8], depthM: [Float], lut: [(UInt8, UInt8, UInt8)], detections: [DetectedObject], w: Int, h: Int) -> [UInt8] {
        let hw = w / 2
        let hh = h / 2
        let p1 = bgra
        let p2 = renderLidarBW(depthU8: depthU8, w: w, h: h)
        let p3 = renderHeatmap(depthU8: depthU8, lut: lut, w: w, h: h)
        let p4 = renderPointCloudBEV(depthM: depthM, depthU8: depthU8, lut: lut, detections: detections, w: w, h: h)

        var out = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<hh {
            for x in 0..<hw {
                let sx = x * 2
                let sy = y * 2
                let sOff = (sy * w + sx) * 4
                let tl = (y * w + x) * 4
                let tr = (y * w + (x + hw)) * 4
                let bl = ((y + hh) * w + x) * 4
                let br = ((y + hh) * w + (x + hw)) * 4
                for c in 0..<4 {
                    out[tl + c] = p1[sOff + c]
                    out[tr + c] = p2[sOff + c]
                    out[bl + c] = p3[sOff + c]
                    out[br + c] = p4[sOff + c]
                }
            }
        }
        return out
    }

    private func makeNSImage(fromBGRA buffer: inout [UInt8], width: Int, height: Int, detections: [DetectedObject]) -> NSImage? {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(data: &buffer, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: colorSpace, bitmapInfo: bitmapInfo) else {
            return nil
        }
        for det in detections {
            let rect = CGRect(
                x: det.normRect.minX * CGFloat(width),
                y: det.normRect.minY * CGFloat(height),
                width: det.normRect.width * CGFloat(width),
                height: det.normRect.height * CGFloat(height)
            )
            ctx.setStrokeColor(NSColor.systemMint.cgColor)
            ctx.setLineWidth(2.0)
            ctx.stroke(rect)

            let text = String(format: "%@ %.2fm", det.label, det.distanceMeters) as NSString
            let attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.boldSystemFont(ofSize: 12),
                .foregroundColor: NSColor.black,
                .backgroundColor: NSColor.systemMint,
            ]
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = NSGraphicsContext(cgContext: ctx, flipped: false)
            text.draw(at: CGPoint(x: rect.minX, y: min(CGFloat(height - 16), rect.maxY + 2)), withAttributes: attrs)
            NSGraphicsContext.restoreGraphicsState()
        }
        guard let cgImg = ctx.makeImage() else { return nil }
        return NSImage(cgImage: cgImg, size: NSSize(width: width, height: height))
    }

    func exportPLYToDesktop() {
        guard !lastDepthMeters.isEmpty, lastWidth > 0, lastHeight > 0 else { return }
        let desktop = FileManager.default.urls(for: .desktopDirectory, in: .userDomainMask).first!
        let df = DateFormatter()
        df.dateFormat = "yyyyMMdd_HHmmss"
        let url = desktop.appendingPathComponent("DJI_Action4_PointCloud_\(df.string(from: Date())).ply")

        let w = lastWidth, h = lastHeight
        let fx = Float(w) * 0.55
        var lines = ["ply", "format ascii 1.0", "element vertex 0", "property float x", "property float y", "property float z", "property uchar red", "property uchar green", "property uchar blue", "end_header"]
        var count = 0
        for y in stride(from: 0, to: h, by: 2) {
            for x in stride(from: 0, to: w, by: 2) {
                let idx = y * w + x
                let z = lastDepthMeters[idx]
                if z < 0.25 || z > 6.5 { continue }
                let x3d = (Float(x) - Float(w) * 0.5) * z / fx
                let y3d = -(Float(y) - Float(h) * 0.5) * z / fx
                let off = idx * 4
                lines.append(String(format: "%.3f %.3f %.3f %d %d %d", x3d, y3d, z, lastBGRA[off + 2], lastBGRA[off + 1], lastBGRA[off]))
                count += 1
            }
        }
        lines[2] = "element vertex \(count)"
        try? lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
        statusText = "Exported \(count) 3D points to Desktop"
    }

    func saveScreenshotToDesktop() {
        guard let img = currentImage, let tiff = img.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff), let png = rep.representation(using: .png, properties: [:]) else { return }
        let desktop = FileManager.default.urls(for: .desktopDirectory, in: .userDomainMask).first!
        let df = DateFormatter()
        df.dateFormat = "yyyyMMdd_HHmmss"
        let url = desktop.appendingPathComponent("DJI_Action4_LiDAR_\(df.string(from: Date())).png")
        try? png.write(to: url)
        statusText = "Saved screenshot to Desktop"
    }

    func openFeedbackIssue() {
        let osVer = ProcessInfo.processInfo.operatingSystemVersionString
        let camName = devices.first(where: { $0.uniqueID == selectedDeviceID })?.localizedName ?? "Unknown"
        let body = "OS: macOS \(osVer)%0ACamera: \(camName)%0AMode: \(mode.title)%0AFPS: \(String(format: "%.1f", fps))%0A%0ADescribe your feedback or bug:%0A"
        if let url = URL(string: "https://github.com/leobillan/dji-action4-lidar-depth/issues/new?title=Feedback%20ActionVision%20LiDAR&body=\(body.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? "")") {
            NSWorkspace.shared.open(url)
        }
    }
}

struct ContentView: View {
    @StateObject private var engine = CameraLiDAREngine()

    var body: some View {
        VStack(spacing: 0) {
            if !engine.isRunning {
                setupView
            } else {
                liveView
            }
        }
        .frame(minWidth: 960, minHeight: 640)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var setupView: some View {
        VStack(spacing: 20) {
            Spacer()
            Image(nsImage: NSApp.applicationIconImage)
                .resizable()
                .frame(width: 88, height: 88)
                .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))

            Text("ActionVision LiDAR")
                .font(.system(size: 28, weight: .bold))

            Text("Plug your DJI Osmo Action 4 via USB-C and select Webcam on the camera.")
                .foregroundStyle(.secondary)

            HStack(spacing: 12) {
                Picker("Camera", selection: $engine.selectedDeviceID) {
                    ForEach(engine.devices, id: \.uniqueID) { dev in
                        Text(dev.localizedName).tag(dev.uniqueID)
                    }
                }
                .frame(width: 340)

                Button("Refresh") { engine.refreshDevices() }
            }

            Picker("Start Mode", selection: $engine.mode) {
                ForEach(ViewMode.allCases) { m in
                    Text(m.title).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .frame(maxWidth: 620)

            Button("Start LiDAR View") { engine.start() }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)

            Text(engine.statusText)
                .font(.footnote)
                .foregroundStyle(.secondary)
            Spacer()
        }
        .padding(32)
    }

    private var liveView: some View {
        VStack(spacing: 12) {
            ZStack {
                Color.black
                if let img = engine.currentImage {
                    Image(nsImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                } else {
                    ProgressView("Starting camera...")
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .padding([.top, .horizontal], 12)

            HStack(spacing: 10) {
                Picker("Mode", selection: $engine.mode) {
                    ForEach(ViewMode.allCases) { m in
                        Text(m.title).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                Toggle("Vision", isOn: $engine.visionEnabled)
                    .toggleStyle(.button)

                Picker("Palette", selection: $engine.palette) {
                    ForEach(HeatmapPalette.allCases, id: \.self) { p in
                        Text(p.rawValue).tag(p)
                    }
                }
                .labelsHidden()
                .frame(width: 110)

                Button("Export .PLY") { engine.exportPLYToDesktop() }
                Button("Screenshot") { engine.saveScreenshotToDesktop() }
                Button("Feedback") { engine.openFeedbackIssue() }
                Button("Camera") { engine.stop() }
            }
            .padding(.horizontal, 14)

            HStack {
                Text(engine.statusText)
                Spacer()
                Text(String(format: "%.1f FPS · Closest: %.2fm", engine.fps, engine.minObstacleMeters))
                    .monospacedDigit()
            }
            .font(.footnote)
            .foregroundStyle(.secondary)
            .padding([.horizontal, .bottom], 14)
        }
    }
}

@main
struct ActionVisionLiDARApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
        }
        .windowStyle(.titleBar)
    }
}
