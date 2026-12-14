import SwiftUI
import AVFoundation
import CoreMotion
import SceneKit
import UIKit
import WebKit

struct CloudPriceTag: Identifiable {
    let id = UUID()
    let name: String
    let priceText: String
    let rect: CGRect
}

@main
struct ScanTagApp: App {
    var body: some Scene {
        WindowGroup {
            ScanTagRootView()
                .preferredColorScheme(.dark)
        }
    }
}

final class ScanTagEngine: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var isScanning = false
    @Published var show3D = true
    @Published var statusText = "✦ ScanTag Liquid Glass • Ready"
    @Published var pointCount = 0
    @Published var tags: [CloudPriceTag] = []
    @Published var selectedTag: CloudPriceTag?
    @Published var showSettings = false
    @Published var lastPreviewImage: UIImage?

    @AppStorage("cloud_provider") var provider = "gemini"
    @AppStorage("cloud_api_key") var apiKey = ""

    let session = AVCaptureSession()
    let scene = SCNScene()
    private let cloudNode = SCNNode()
    private let motion = CMMotionManager()
    private let queue = DispatchQueue(label: "scantag.camera")
    private var lastFrame: UIImage?
    private var accumulatedVertices: [SCNVector3] = []
    private var accumulatedColors: [Float] = []
    private var lastCaptureYaw: Double = -999

    override init() {
        super.init()
        setupScene()
        setupCamera()
        seedDemoCloud()
    }

    private func setupScene() {
        scene.rootNode.addChildNode(cloudNode)
        let camNode = SCNNode()
        camNode.camera = SCNCamera()
        camNode.camera?.zNear = 0.05
        camNode.camera?.zFar = 50
        camNode.position = SCNVector3(0, 0.3, 3.6)
        scene.rootNode.addChildNode(camNode)

        // Subtle glowing scan particles
        let ps = SCNParticleSystem()
        ps.birthRate = 24
        ps.particleLifeSpan = 2.2
        ps.particleSize = 0.015
        ps.particleColor = UIColor.cyan.withAlphaComponent(0.65)
        ps.emitterShape = SCNSphere(radius: 1.5)
        cloudNode.addParticleSystem(ps)
    }

    private func setupCamera() {
        queue.async { [weak self] in
            guard let self else { return }
            self.session.beginConfiguration()
            self.session.sessionPreset = .hd1280x720
            if let dev = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
               let inp = try? AVCaptureDeviceInput(device: dev),
               self.session.canAddInput(inp) {
                self.session.addInput(inp)
            }
            let out = AVCaptureVideoDataOutput()
            out.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            out.alwaysDiscardsLateVideoFrames = true
            out.setSampleBufferDelegate(self, queue: self.queue)
            if self.session.canAddOutput(out) { self.session.addOutput(out) }
            self.session.commitConfiguration()
            self.session.startRunning()
        }
    }

    func toggleScan() {
        isScanning.toggle()
        if isScanning {
            show3D = true
            lastCaptureYaw = -999
            if motion.isDeviceMotionAvailable {
                motion.deviceMotionUpdateInterval = 1.0 / 30.0
                motion.startDeviceMotionUpdates()
            }
            statusText = "✦ Scanning 3D room particles..."
        } else {
            motion.stopDeviceMotionUpdates()
            statusText = "✦ Scan paused • \(accumulatedVertices.count) pts"
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let ci = CIImage(cvPixelBuffer: pb)
        let ctx = CIContext()
        guard let cg = ctx.createCGImage(ci, from: ci.extent) else { return }
        let ui = UIImage(cgImage: cg)
        lastFrame = ui
        DispatchQueue.main.async { self.lastPreviewImage = ui }

        if isScanning {
            let yaw = motion.deviceMotion?.attitude.yaw ?? 0
            if abs(yaw - lastCaptureYaw) > 0.08 || lastCaptureYaw < -500 {
                lastCaptureYaw = yaw
                appendFrameTo3D(cg: cg, yaw: Float(yaw))
            }
        }
    }

    private func appendFrameTo3D(cg: CGImage, yaw: Float) {
        let w = 96, h = 64
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let ptr = ctx.data?.assumingMemoryBound(to: UInt8.self) else { return }

        let cosY = cos(-yaw), sinY = sin(-yaw)
        var newV: [SCNVector3] = []
        var newC: [Float] = []
        for y in stride(from: 0, to: h, by: 2) {
            for x in stride(from: 0, to: w, by: 2) {
                let idx = (y * w + x) * 4
                let r = Float(ptr[idx]) / 255.0
                let g = Float(ptr[idx + 1]) / 255.0
                let b = Float(ptr[idx + 2]) / 255.0
                let lum = 0.299 * r + 0.587 * g + 0.114 * b
                let zCam = 1.2 + (1.0 - lum) * 2.2
                let xCam = (Float(x) / Float(w) - 0.5) * zCam * 1.1
                let yCam = -(Float(y) / Float(h) - 0.5) * zCam * 0.8
                let wx = xCam * cosY + zCam * sinY
                let wz = -xCam * sinY + zCam * cosY
                newV.append(SCNVector3(wx, yCam, -wz))
                newC.append(contentsOf: [r, g, b, 1.0])
            }
        }
        DispatchQueue.main.async {
            if self.accumulatedVertices.count > 120_000 {
                self.accumulatedVertices.removeFirst(newV.count)
                self.accumulatedColors.removeFirst(newC.count)
            }
            self.accumulatedVertices.append(contentsOf: newV)
            self.accumulatedColors.append(contentsOf: newC)
            self.pointCount = self.accumulatedVertices.count
            self.rebuildGeometry()
        }
    }

    private func seedDemoCloud() {
        for i in 0..<2400 {
            let a = Float(i % 120) * (.pi * 2.0 / 120.0)
            let row = Float(i / 120) / 20.0 - 0.5
            let r: Float = 2.0 + 0.25 * sin(a * 4)
            accumulatedVertices.append(SCNVector3(r * cos(a), row * 1.6, r * sin(a)))
            accumulatedColors.append(contentsOf: [0.2, 0.75, 1.0, 1.0])
        }
        pointCount = accumulatedVertices.count
        rebuildGeometry()
    }

    private func rebuildGeometry() {
        let count = accumulatedVertices.count
        guard count > 0 else { return }
        let vData = Data(bytes: accumulatedVertices, count: count * MemoryLayout<SCNVector3>.size)
        let cData = Data(bytes: accumulatedColors, count: count * 4 * MemoryLayout<Float>.size)
        let vSrc = SCNGeometrySource(data: vData, semantic: .vertex, vectorCount: count, usesFloatComponents: true, componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0, dataStride: MemoryLayout<SCNVector3>.size)
        let cSrc = SCNGeometrySource(data: cData, semantic: .color, vectorCount: count, usesFloatComponents: true, componentsPerVector: 4, bytesPerComponent: 4, dataOffset: 0, dataStride: 16)
        let indices = (0..<Int32(count)).map { $0 }
        let iData = Data(bytes: indices, count: indices.count * 4)
        let el = SCNGeometryElement(data: iData, primitiveType: .point, primitiveCount: count, bytesPerIndex: 4)
        el.pointSize = 4.5
        el.minimumPointScreenSpaceRadius = 2
        el.maximumPointScreenSpaceRadius = 10
        let geom = SCNGeometry(sources: [vSrc, cSrc], elements: [el])
        let mat = SCNMaterial()
        mat.lightingModel = .constant
        geom.materials = [mat]
        cloudNode.geometry = geom
    }

    func saveOrRevisitRoom() {
        let doc = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let url = doc.appendingPathComponent("saved_room.ply")
        if isScanning || accumulatedVertices.count > 3000 {
            var lines = ["ply", "format ascii 1.0", "element vertex \(accumulatedVertices.count)", "property float x", "property float y", "property float z", "property uchar red", "property uchar green", "property uchar blue", "end_header"]
            for (i, v) in accumulatedVertices.enumerated() {
                let c = i * 4
                lines.append(String(format: "%.3f %.3f %.3f %d %d %d", v.x, v.y, v.z,
                                    Int(accumulatedColors[c] * 255), Int(accumulatedColors[c+1] * 255), Int(accumulatedColors[c+2] * 255)))
            }
            try? lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
            isScanning = false
            statusText = "✦ Saved 3D room (\(accumulatedVertices.count) pts)"
        } else if let text = try? String(contentsOf: url, encoding: .utf8) {
            let lines = text.components(separatedBy: .newlines)
            if let endIdx = lines.firstIndex(of: "end_header") {
                var verts: [SCNVector3] = []
                var cols: [Float] = []
                for l in lines.dropFirst(endIdx + 1) {
                    let p = l.split(separator: " ")
                    if p.count >= 6, let x = Float(p[0]), let y = Float(p[1]), let z = Float(p[2]) {
                        verts.append(SCNVector3(x, y, z))
                        cols.append(contentsOf: [(Float(p[3]) ?? 255)/255, (Float(p[4]) ?? 255)/255, (Float(p[5]) ?? 255)/255, 1])
                    }
                }
                accumulatedVertices = verts; accumulatedColors = cols
                pointCount = verts.count; rebuildGeometry(); show3D = true
                statusText = "✦ Revisiting saved room (\(verts.count) pts)"
            }
        }
    }

    func analyzeCloudAI() {
        guard !apiKey.isEmpty else { showSettings = true; return }
        guard let img = lastFrame, let jpeg = img.jpegData(compressionQuality: 0.78) else {
            statusText = "Waiting for camera frame..."
            return
        }
        statusText = "✦ Analyzing room with Cloud AI..."
        let b64 = jpeg.base64EncodedString()
        let prompt = "Identify all visible products/objects (e.g. Bambu Lab P2S). Return ONLY JSON array [{\"name\":\"...\",\"price\":\"€799\",\"x\":0.5,\"y\":0.5,\"w\":0.25,\"h\":0.25}]"

        let urlStr: String
        var bodyObj: [String: Any]
        var req: URLRequest

        if provider == "gemini" {
            urlStr = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=\(apiKey)"
            req = URLRequest(url: URL(string: urlStr)!)
            bodyObj = ["contents": [["parts": [["text": prompt], ["inline_data": ["mime_type": "image/jpeg", "data": b64]]]]]]
        } else {
            urlStr = provider == "openrouter" ? "https://openrouter.ai/api/v1/chat/completions" : "https://api.openai.com/v1/chat/completions"
            req = URLRequest(url: URL(string: urlStr)!)
            req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
            bodyObj = ["model": provider == "openrouter" ? "openai/gpt-4o-mini" : "gpt-4o-mini",
                       "messages": [["role": "user", "content": [["type": "text", "text": prompt], ["type": "image_url", "image_url": ["url": "data:image/jpeg;base64,\(b64)"]]]]]]
        }
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: bodyObj)

        URLSession.shared.dataTask(with: req) { [weak self] data, _, err in
            guard let self, let data else {
                DispatchQueue.main.async { self?.statusText = "Cloud AI error: \(err?.localizedDescription ?? "Network")" }
                return
            }
            let raw = String(data: data, encoding: .utf8) ?? ""
            guard let s = raw.firstIndex(of: "["), let e = raw.lastIndex(of: "]"), s < e,
                  let arrData = String(raw[s...e]).data(using: .utf8),
                  let arr = try? JSONSerialization.jsonObject(with: arrData) as? [[String: Any]] else {
                DispatchQueue.main.async { self.statusText = "Cloud AI parsed 0 objects" }
                return
            }
            let parsed = arr.map { o -> CloudPriceTag in
                let cx = CGFloat((o["x"] as? Double) ?? 0.5)
                let cy = CGFloat((o["y"] as? Double) ?? 0.5)
                let w = CGFloat((o["w"] as? Double) ?? 0.25)
                let h = CGFloat((o["h"] as? Double) ?? 0.25)
                return CloudPriceTag(
                    name: (o["name"] as? String) ?? "Object",
                    priceText: (o["price"] as? String) ?? "Check price",
                    rect: CGRect(x: max(0, cx - w/2), y: max(0, cy - h/2), width: w, height: h)
                )
            }
            DispatchQueue.main.async {
                self.tags = parsed
                self.show3D = false
                self.statusText = "✦ Cloud AI: \(parsed.count) priced objects"
            }
        }.resume()
    }
}

struct ScanTagRootView: View {
    @StateObject private var engine = ScanTagEngine()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // Main Liquid Glass Viewport
            ZStack {
                if engine.show3D {
                    SceneKitView(scene: engine.scene)
                } else if let img = engine.lastPreviewImage {
                    GeometryReader { geo in
                        ZStack {
                            Image(uiImage: img).resizable().scaledToFill()
                                .frame(width: geo.size.width, height: geo.size.height).clipped()
                            ForEach(engine.tags) { tag in
                                Button {
                                    engine.selectedTag = tag
                                } label: {
                                    Text("✦ \(tag.name) • \(tag.priceText)")
                                        .font(.caption.bold())
                                        .padding(.horizontal, 12).padding(.vertical, 7)
                                        .background(.ultraThinMaterial, in: Capsule())
                                        .overlay(Capsule().stroke(.white.opacity(0.35), lineWidth: 1))
                                }
                                .position(x: tag.rect.midX * geo.size.width, y: tag.rect.midY * geo.size.height)
                            }
                        }
                    }
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 30, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 30, style: .continuous).stroke(.white.opacity(0.18), lineWidth: 1))
            .padding(.horizontal, 10)
            .padding(.vertical, 8)

            // Floating Liquid Glass Top & Bottom Controls
            VStack {
                HStack {
                    Label("ScanTag", systemImage: "arkit")
                        .font(.headline)
                    Spacer()
                    Text("\(engine.pointCount / 1000)k pts")
                        .font(.caption.monospacedDigit().bold())
                }
                .padding(.horizontal, 16).padding(.vertical, 10)
                .background(.ultraThinMaterial, in: Capsule())
                .overlay(Capsule().stroke(.white.opacity(0.22), lineWidth: 1))
                .padding(.horizontal, 18)

                Spacer()

                if !engine.tags.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            ForEach(engine.tags) { tag in
                                Button { engine.selectedTag = tag } label: {
                                    Text("✦ \(tag.name) • \(tag.priceText)")
                                        .font(.caption.bold())
                                        .padding(.horizontal, 14).padding(.vertical, 8)
                                        .background(.ultraThinMaterial, in: Capsule())
                                        .overlay(Capsule().stroke(.cyan.opacity(0.5), lineWidth: 1))
                                }
                            }
                        }.padding(.horizontal, 18)
                    }
                }

                Text(engine.statusText)
                    .font(.caption)
                    .padding(.horizontal, 12).padding(.vertical, 6)
                    .background(.ultraThinMaterial, in: Capsule())

                HStack(spacing: 10) {
                    Button { engine.toggleScan() } label: {
                        Label(engine.isScanning ? "Stop" : "3D Scan", systemImage: engine.isScanning ? "stop.fill" : "viewfinder")
                            .font(.subheadline.bold())
                            .frame(maxWidth: .infinity).padding(.vertical, 12)
                            .background(engine.isScanning ? Color.red.opacity(0.8) : Color.blue.opacity(0.85), in: Capsule())
                    }
                    Button { engine.analyzeCloudAI() } label: {
                        Label("Price AI", systemImage: "sparkles")
                            .font(.subheadline.bold())
                            .padding(.horizontal, 14).padding(.vertical, 12)
                            .background(.ultraThinMaterial, in: Capsule())
                    }
                    Button { engine.saveOrRevisitRoom() } label: {
                        Image(systemName: "arrow.counterclockwise")
                            .padding(12)
                            .background(.ultraThinMaterial, in: Circle())
                    }
                    Button { engine.showSettings = true } label: {
                        Image(systemName: "gearshape.fill")
                            .padding(12)
                            .background(.ultraThinMaterial, in: Circle())
                    }
                }
                .foregroundStyle(.white)
                .padding(10)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 28, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 28, style: .continuous).stroke(.white.opacity(0.22), lineWidth: 1))
                .padding(.horizontal, 16)
            }
            .padding(.vertical, 8)
        }
        .sheet(item: $engine.selectedTag) { tag in
            PriceWebSheet(tag: tag)
        }
        .sheet(isPresented: $engine.showSettings) {
            SettingsSheet(provider: $engine.provider, apiKey: $engine.apiKey)
        }
    }
}

struct SceneKitView: UIViewRepresentable {
    let scene: SCNScene
    func makeUIView(context: Context) -> SCNView {
        let v = SCNView()
        v.scene = scene
        v.allowsCameraControl = true
        v.backgroundColor = .black
        return v
    }
    func updateUIView(_ uiView: SCNView, context: Context) {}
}

struct PriceWebSheet: View {
    let tag: CloudPriceTag
    var body: some View {
        NavigationStack {
            WebSheetView(query: "\(tag.name) price")
                .navigationTitle("\(tag.name) • \(tag.priceText)")
                .navigationBarTitleDisplayMode(.inline)
        }
    }
}

struct WebSheetView: UIViewRepresentable {
    let query: String
    func makeUIView(context: Context) -> WKWebView {
        let wv = WKWebView()
        let q = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? ""
        if let u = URL(string: "https://www.google.com/search?tbm=shop&q=\(q)") {
            wv.load(URLRequest(url: u))
        }
        return wv
    }
    func updateUIView(_ uiView: WKWebView, context: Context) {}
}

struct SettingsSheet: View {
    @Binding var provider: String
    @Binding var apiKey: String
    @Environment(\.dismiss) var dismiss
    var body: some View {
        NavigationStack {
            Form {
                Picker("Cloud AI Provider", selection: $provider) {
                    Text("Gemini 2.5 Flash").tag("gemini")
                    Text("OpenAI GPT-4o-mini").tag("openai")
                    Text("OpenRouter Vision").tag("openrouter")
                }
                SecureField("Paste Cloud AI API Key", text: $apiKey)
            }
            .navigationTitle("ScanTag Cloud AI")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}
