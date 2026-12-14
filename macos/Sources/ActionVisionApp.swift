import AppKit
import AVFoundation
import CoreImage
import CoreML
import SceneKit
import SwiftUI
import Vision

enum LidarEffect: Int, CaseIterable, Identifiable {
    // 2D Crisp & Sensor Modes (1..24)
    case crispBW = 1
    case crispEdgeOnly
    case velodyne64
    case livoxRosette
    case hesaiElevation
    case topoContours
    case surfaceNormals
    case slamFeatures
    case heatInferno
    case heatTurbo
    case heatMagma
    case heatPlasma
    case heatViridis
    case arcticCyan
    case matrixGreen
    case obstacleAlert
    case xrayInverted
    case tofPhaseWrap
    case irReflectance
    case groundSegmentation
    case colorDepthHybrid
    case colorCrispContours
    case radarTopDown
    case sideProfileSlice
    // Interactive 3D Point Cloud Modes (25..32)
    case cloud3DCrispWhite
    case cloud3DTrueRGB
    case cloud3DInferno
    case cloud3DTurbo
    case cloud3DArctic
    case cloud3DMatrix
    case cloud3DElevation
    case cloud3DVoxel

    var id: Int { rawValue }
    var is3D: Bool { rawValue >= LidarEffect.cloud3DCrispWhite.rawValue }

    var title: String {
        switch self {
        case .crispBW: return "01 · Crisp B&W LiDAR"
        case .crispEdgeOnly: return "02 · Crisp Wireframe Edges"
        case .velodyne64: return "03 · Velodyne 64-Beam Scan"
        case .livoxRosette: return "04 · Livox Rosette Scan"
        case .hesaiElevation: return "05 · Hesai Elevation Bands"
        case .topoContours: return "06 · Topographic Iso-Contours"
        case .surfaceNormals: return "07 · Surface Normals (XYZ)"
        case .slamFeatures: return "08 · SLAM Feature Extractor"
        case .heatInferno: return "09 · Heatmap Inferno"
        case .heatTurbo: return "10 · Heatmap Turbo"
        case .heatMagma: return "11 · Heatmap Magma"
        case .heatPlasma: return "12 · Heatmap Plasma"
        case .heatViridis: return "13 · Heatmap Viridis"
        case .arcticCyan: return "14 · Arctic Cyan LiDAR"
        case .matrixGreen: return "15 · Matrix Night LiDAR"
        case .obstacleAlert: return "16 · Obstacle Proximity (<1.2m)"
        case .xrayInverted: return "17 · X-Ray Inverted Depth"
        case .tofPhaseWrap: return "18 · ToF Phase Wrap"
        case .irReflectance: return "19 · IR Reflectance"
        case .groundSegmentation: return "20 · Ground vs Obstacle"
        case .colorDepthHybrid: return "21 · Color + Depth Hybrid"
        case .colorCrispContours: return "22 · Color + Crisp Contours"
        case .radarTopDown: return "23 · 2D Top-Down SLAM Radar"
        case .sideProfileSlice: return "24 · Side-Profile Elevation"
        case .cloud3DCrispWhite: return "25 · 3D Cloud · Crisp B&W"
        case .cloud3DTrueRGB: return "26 · 3D Cloud · True RGB"
        case .cloud3DInferno: return "27 · 3D Cloud · Inferno"
        case .cloud3DTurbo: return "28 · 3D Cloud · Turbo"
        case .cloud3DArctic: return "29 · 3D Cloud · Arctic Cyan"
        case .cloud3DMatrix: return "30 · 3D Cloud · Matrix Green"
        case .cloud3DElevation: return "31 · 3D Cloud · Height Map"
        case .cloud3DVoxel: return "32 · 3D Cloud · Dense Voxel"
        }
    }
}

struct YoloDetection: Identifiable {
    let id = UUID()
    let rect: CGRect // normalized 0..1 top-left origin
    let label: String
    let confidence: Float
    let distanceMeters: Float
}

final class LidarEngine: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var devices: [AVCaptureDevice] = []
    @Published var selectedDeviceID: String = ""
    @Published var effect: LidarEffect = .cloud3DTrueRGB
    @Published var yoloEnabled: Bool = true
    @Published var pointSize: CGFloat = 3.5
    @Published var depthScale: Float = 1.0
    @Published var currentImage: NSImage?
    @Published var detections: [YoloDetection] = []
    @Published var fps: Double = 0
    @Published var minObstacleMeters: Float = 0
    @Published var pointCount: Int = 0
    @Published var isRunning: Bool = false
    @Published var statusText: String = "Select a camera to start"

    // 3D SceneKit scene updated live
    let scene = SCNScene()
    private let cloudNode = SCNNode()
    private let frustumNode = SCNNode()
    private let cameraNode = SCNNode()

    private let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "com.leobillan.actionvision.video", qos: .userInteractive)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var depthModel: MLModel?
    private var yoloModel: MLModel?
    private var frameCounter = 0
    private var lastFrameTime: CFAbsoluteTime = 0
    private var cachedDetections: [YoloDetection] = []

    private var lastDepthM: [Float] = []
    private var lastBGRA: [UInt8] = []
    private var lastW = 0
    private var lastH = 0

    private static let cocoLabels = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
        "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
        "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
        "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    ]

    private static let infernoLUT = makeLUT { x in
        let r = min(255, max(0, Int(255.0 * pow(x, 0.75) * (1.0 + 0.35 * sin(x * .pi)))))
        let g = min(255, max(0, Int(255.0 * pow(max(0.0, x - 0.15) / 0.85, 1.8))))
        let b = min(255, max(0, Int(255.0 * sin(x * .pi * 1.15) * (1.0 - x * 0.45))))
        return (UInt8(r), UInt8(g), UInt8(b))
    }

    private static let turboLUT = makeLUT { x in
        let r = min(255, max(0, Int(255.0 * (0.1357 + 4.6153 * x - 42.6603 * x * x + 132.1310 * pow(x, 3) - 152.9423 * pow(x, 4) + 59.2863 * pow(x, 5)))))
        let g = min(255, max(0, Int(255.0 * (0.0914 + 2.2640 * x + 14.0205 * x * x - 47.0018 * pow(x, 3) + 41.3652 * pow(x, 4) - 10.6780 * pow(x, 5)))))
        let b = min(255, max(0, Int(255.0 * (0.1066 + 12.7510 * x - 60.5820 * x * x + 110.3627 * pow(x, 3) - 89.9031 * pow(x, 4) + 27.3482 * pow(x, 5)))))
        return (UInt8(r), UInt8(g), UInt8(b))
    }

    private static let magmaLUT = makeLUT { x in
        let r = min(255, max(0, Int(255.0 * pow(x, 0.65))))
        let g = min(255, max(0, Int(255.0 * pow(x, 2.1))))
        let b = min(255, max(0, Int(255.0 * (0.2 + 0.8 * sin(x * .pi)))))
        return (UInt8(r), UInt8(g), UInt8(b))
    }

    private static let plasmaLUT = makeLUT { x in
        let r = min(255, max(0, Int(255.0 * (0.05 + 0.95 * pow(x, 0.7)))))
        let g = min(255, max(0, Int(255.0 * pow(x, 1.6))))
        let b = min(255, max(0, Int(255.0 * (0.55 + 0.45 * cos(x * .pi)))))
        return (UInt8(r), UInt8(g), UInt8(b))
    }

    private static let viridisLUT = makeLUT { x in
        let r = min(255, max(0, Int(255.0 * pow(max(0.0, x - 0.35) / 0.65, 1.3))))
        let g = min(255, max(0, Int(255.0 * (0.15 + 0.80 * x))))
        let b = min(255, max(0, Int(255.0 * (0.35 + 0.55 * sin(x * .pi * 0.9)))))
        return (UInt8(r), UInt8(g), UInt8(b))
    }

    private static func makeLUT(_ fn: (Double) -> (UInt8, UInt8, UInt8)) -> [(UInt8, UInt8, UInt8)] {
        (0..<256).map { fn(Double($0) / 255.0) }
    }

    override init() {
        super.init()
        setupScene()
        loadCoreMLModels()
        refreshDevices()
    }

    private func setupScene() {
        scene.background.contents = NSColor(red: 0.03, green: 0.04, blue: 0.06, alpha: 1.0)
        scene.rootNode.addChildNode(cloudNode)

        // Floor reference grid in 3D space
        let gridNode = SCNNode()
        for i in -5...5 {
            let lineX = SCNBox(width: 10, height: 0.004, length: 0.004, chamferRadius: 0)
            lineX.firstMaterial?.diffuse.contents = NSColor(white: 0.22, alpha: 0.6)
            let nx = SCNNode(geometry: lineX)
            nx.position = SCNVector3(0, -1.2, Float(i))
            gridNode.addChildNode(nx)

            let lineZ = SCNBox(width: 0.004, height: 0.004, length: 10, chamferRadius: 0)
            lineZ.firstMaterial?.diffuse.contents = NSColor(white: 0.22, alpha: 0.6)
            let nz = SCNNode(geometry: lineZ)
            nz.position = SCNVector3(Float(i), -1.2, -2.5)
            gridNode.addChildNode(nz)
        }
        scene.rootNode.addChildNode(gridNode)

        // Camera origin pyramid marker
        let cone = SCNCone(topRadius: 0, bottomRadius: 0.12, height: 0.24)
        cone.firstMaterial?.diffuse.contents = NSColor.systemMint
        frustumNode.geometry = cone
        frustumNode.eulerAngles = SCNVector3(Float.pi / 2, 0, 0)
        scene.rootNode.addChildNode(frustumNode)

        cameraNode.camera = SCNCamera()
        cameraNode.camera?.zNear = 0.05
        cameraNode.camera?.zFar = 50
        resetCamera()
        scene.rootNode.addChildNode(cameraNode)
    }

    func resetCamera() {
        cameraNode.position = SCNVector3(0, 0.35, 0.9)
        cameraNode.look(at: SCNVector3(0, 0, -2.2))
    }

    private func loadCoreMLModels() {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        if let dURL = Bundle.main.url(forResource: "DepthAnythingV2SmallF16P8", withExtension: "mlmodelc") {
            depthModel = try? MLModel(contentsOf: dURL, configuration: cfg)
        }
        if let yURL = Bundle.main.url(forResource: "yolov8n", withExtension: "mlmodelc") {
            yoloModel = try? MLModel(contentsOf: yURL, configuration: cfg)
        }
    }

    func refreshDevices() {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.external, .builtInWideAngleCamera, .continuityCamera],
            mediaType: .video,
            position: .unspecified
        )
        devices = discovery.devices
        if let dji = devices.first(where: {
            let n = $0.localizedName.lowercased()
            return n.contains("osmo") || n.contains("action") || n.contains("dji")
        }) {
            selectedDeviceID = dji.uniqueID
        } else if let first = devices.first, selectedDeviceID.isEmpty || !devices.contains(where: { $0.uniqueID == selectedDeviceID }) {
            selectedDeviceID = first.uniqueID
        }
        let aiStatus = (depthModel != nil && yoloModel != nil) ? "CoreML Depth + YOLOv8n Ready" : "CoreML Ready"
        statusText = devices.isEmpty ? "No camera found. Connect DJI Action 4 (Webcam mode)." : "\(devices.count) camera(s) · \(aiStatus)"
    }

    func start() {
        guard let device = devices.first(where: { $0.uniqueID == selectedDeviceID }) ?? devices.first else { return }
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard let self else { return }
            if !granted {
                DispatchQueue.main.async { self.statusText = "Camera permission denied" }
                return
            }
            self.videoQueue.async { self.configureAndRun(device: device) }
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
            DispatchQueue.main.async { self.statusText = "Error: \(error.localizedDescription)" }
        }
    }

    func stop() {
        videoQueue.async {
            if self.session.isRunning { self.session.stopRunning() }
            DispatchQueue.main.async {
                self.isRunning = false
                self.statusText = "Stopped"
            }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        frameCounter += 1

        // 1. Run CoreML DepthAnythingV2Small (518x392)
        let dw = 518
        let dh = 392
        guard let depthU8 = runCoreMLDepth(pixelBuffer: pb, outW: dw, outH: dh) else { return }

        // Extract resized BGRA matching 518x392 for true RGB point clouds & color modes
        let bgra = extractResizedBGRA(pixelBuffer: pb, targetW: dw, targetH: dh)

        let scale = depthScale
        let count = dw * dh
        var depthM = [Float](repeating: 0, count: count)
        var minObs: Float = 9.9
        for i in 0..<count {
            let norm = Float(depthU8[i]) / 255.0
            let m = (0.40 + pow(1.0 - norm, 1.55) * 5.60) * scale
            depthM[i] = m
            if m < minObs { minObs = m }
        }

        // 2. Run CoreML YOLOv8n every 2nd frame for high FPS
        if yoloEnabled && frameCounter % 2 == 0 {
            cachedDetections = runCoreMLYolo(pixelBuffer: pb, depthM: depthM, dw: dw, dh: dh)
        } else if !yoloEnabled {
            cachedDetections = []
        }

        let currentEffect = effect
        let dets = cachedDetections

        if currentEffect.is3D {
            let geom = buildSceneKitPointCloud(bgra: bgra, depthU8: depthU8, depthM: depthM, w: dw, h: dh, effect: currentEffect, pSize: Float(pointSize))
            DispatchQueue.main.async {
                self.cloudNode.geometry = geom
                self.pointCount = (dw / 3) * (dh / 3)
            }
        } else {
            var outBGRA = render2DEffect(effect: currentEffect, bgra: bgra, depthU8: depthU8, depthM: depthM, w: dw, h: dh)
            let centerM = depthM[(dh / 2) * dw + (dw / 2)]
            let img = makeNSImage(fromBGRA: &outBGRA, width: dw, height: dh, detections: dets, centerMeters: centerM)
            DispatchQueue.main.async {
                self.currentImage = img
            }
        }

        let now = CFAbsoluteTimeGetCurrent()
        let dt = now - lastFrameTime
        lastFrameTime = now
        let instFPS = dt > 0 ? (1.0 / dt) : 0

        lastDepthM = depthM
        lastBGRA = bgra
        lastW = dw
        lastH = dh

        DispatchQueue.main.async {
            self.detections = dets
            self.fps = self.fps == 0 ? instFPS : (0.85 * self.fps + 0.15 * instFPS)
            self.minObstacleMeters = minObs
        }
    }

    private var prevCoreMLDepth: [UInt8] = []

    private func runCoreMLDepth(pixelBuffer: CVPixelBuffer, outW: Int, outH: Int) -> [UInt8]? {
        guard let model = depthModel else { return nil }
        guard let resized = resizePixelBuffer(pixelBuffer, width: outW, height: outH) else { return nil }
        guard let input = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: resized)]),
              let out = try? model.prediction(from: input),
              let depthPB = out.featureValue(for: "depth")?.imageBufferValue else { return nil }

        CVPixelBufferLockBaseAddress(depthPB, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthPB, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(depthPB) else { return nil }

        let w = CVPixelBufferGetWidth(depthPB)
        let h = CVPixelBufferGetHeight(depthPB)
        let bpr = CVPixelBufferGetBytesPerRow(depthPB)
        let fmt = CVPixelBufferGetPixelFormatType(depthPB)
        var res = [UInt8](repeating: 0, count: w * h)

        if fmt == kCVPixelFormatType_OneComponent16Half || fmt == kCVPixelFormatType_DepthFloat16 {
            let ptr = base.assumingMemoryBound(to: Float16.self)
            var minV: Float = .greatestFiniteMagnitude
            var maxV: Float = -.greatestFiniteMagnitude
            let stride = bpr / 2
            for y in 0..<h {
                for x in 0..<w {
                    let v = Float(ptr[y * stride + x])
                    if v.isFinite {
                        if v < minV { minV = v }
                        if v > maxV { maxV = v }
                    }
                }
            }
            let span = max(1e-5, maxV - minV)
            for y in 0..<h {
                for x in 0..<w {
                    let v = Float(ptr[y * stride + x])
                    let n = min(1, max(0, (v - minV) / span))
                    res[y * w + x] = UInt8(n * 255.0)
                }
            }
        } else if fmt == kCVPixelFormatType_OneComponent32Float || fmt == kCVPixelFormatType_DepthFloat32 {
            let ptr = base.assumingMemoryBound(to: Float32.self)
            var minV: Float = .greatestFiniteMagnitude
            var maxV: Float = -.greatestFiniteMagnitude
            let stride = bpr / 4
            for y in 0..<h {
                for x in 0..<w {
                    let v = ptr[y * stride + x]
                    if v.isFinite {
                        if v < minV { minV = v }
                        if v > maxV { maxV = v }
                    }
                }
            }
            let span = max(1e-5, maxV - minV)
            for y in 0..<h {
                for x in 0..<w {
                    let v = ptr[y * stride + x]
                    let n = min(1, max(0, (v - minV) / span))
                    res[y * w + x] = UInt8(n * 255.0)
                }
            }
        } else {
            // 8-bit grayscale or BGRA fallback
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let bpp = bpr / max(1, w)
            for y in 0..<h {
                for x in 0..<w {
                    res[y * w + x] = ptr[y * bpr + x * max(1, bpp)]
                }
            }
        }
        if prevCoreMLDepth.count == res.count {
            for i in 0..<res.count {
                res[i] = UInt8((Int(res[i]) * 68 + Int(prevCoreMLDepth[i]) * 32) / 100)
            }
        }
        prevCoreMLDepth = res
        return res
    }

    private func runCoreMLYolo(pixelBuffer: CVPixelBuffer, depthM: [Float], dw: Int, dh: Int) -> [YoloDetection] {
        guard let model = yoloModel,
              let resized = resizePixelBuffer(pixelBuffer, width: 320, height: 320),
              let input = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: resized)]),
              let out = try? model.prediction(from: input),
              let arr = out.featureValue(for: "var_911")?.multiArrayValue else { return [] }

        // Shape: [1, 84, 2100]
        let numAnchors = 2100
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float32.self)
        var rawBoxes: [(CGRect, Int, Float)] = []

        for a in 0..<numAnchors {
            var bestCls = -1
            var bestScore: Float = 0.38
            for c in 0..<80 {
                let score = ptr[(4 + c) * numAnchors + a]
                if score > bestScore {
                    bestScore = score
                    bestCls = c
                }
            }
            if bestCls >= 0 {
                let cx = ptr[0 * numAnchors + a] / 320.0
                let cy = ptr[1 * numAnchors + a] / 320.0
                let bw = ptr[2 * numAnchors + a] / 320.0
                let bh = ptr[3 * numAnchors + a] / 320.0
                let rect = CGRect(
                    x: max(0, CGFloat(cx - bw * 0.5)),
                    y: max(0, CGFloat(cy - bh * 0.5)),
                    width: min(1, CGFloat(bw)),
                    height: min(1, CGFloat(bh))
                )
                rawBoxes.append((rect, bestCls, bestScore))
            }
        }

        // NMS
        rawBoxes.sort { $0.2 > $1.2 }
        var kept: [YoloDetection] = []
        for (rect, cls, score) in rawBoxes {
            var overlap = false
            for k in kept {
                if iou(rect, k.rect) > 0.45 { overlap = true; break }
            }
            if !overlap {
                let px = min(dw - 1, max(0, Int(rect.midX * CGFloat(dw))))
                let py = min(dh - 1, max(0, Int(rect.midY * CGFloat(dh))))
                let dist = depthM[py * dw + px]
                let label = cls < Self.cocoLabels.count ? Self.cocoLabels[cls] : "obj"
                kept.append(YoloDetection(rect: rect, label: label, confidence: score, distanceMeters: dist))
                if kept.count >= 12 { break }
            }
        }
        return kept
    }

    private func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        if inter.isNull { return 0 }
        let area = inter.width * inter.height
        return area / max(1e-6, a.width * a.height + b.width * b.height - area)
    }

    private func resizePixelBuffer(_ src: CVPixelBuffer, width: Int, height: Int) -> CVPixelBuffer? {
        let ciImg = CIImage(cvPixelBuffer: src)
        let sx = CGFloat(width) / ciImg.extent.width
        let sy = CGFloat(height) / ciImg.extent.height
        let scaled = ciImg.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        var dst: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]
        CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &dst)
        if let dst {
            ciContext.render(scaled, to: dst)
        }
        return dst
    }

    private func extractResizedBGRA(pixelBuffer: CVPixelBuffer, targetW: Int, targetH: Int) -> [UInt8] {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        var out = [UInt8](repeating: 255, count: targetW * targetH * 4)
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return out }
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        for y in 0..<targetH {
            let sy = (y * srcH) / targetH
            let row = ptr + sy * bpr
            for x in 0..<targetW {
                let sx = (x * srcW) / targetW
                let s = sx * 4
                let d = (y * targetW + x) * 4
                out[d] = row[s]
                out[d + 1] = row[s + 1]
                out[d + 2] = row[s + 2]
            }
        }
        return out
    }

    private static let pointMaterial: SCNMaterial = {
        let m = SCNMaterial()
        m.lightingModel = .constant
        return m
    }()
    private var cachedIndexData = Data()
    private var cachedIndexCount = 0

    private func buildSceneKitPointCloud(bgra: [UInt8], depthU8: [UInt8], depthM: [Float], w: Int, h: Int, effect: LidarEffect, pSize: Float) -> SCNGeometry {
        let step = (effect == .cloud3DVoxel) ? 4 : 3
        var vertices: [SCNVector3] = []
        var colors: [Float] = []
        vertices.reserveCapacity((w / step) * (h / step))
        colors.reserveCapacity((w / step) * (h / step) * 4)

        let fx = Float(w) * 0.65
        let cx = Float(w) * 0.5
        let cy = Float(h) * 0.5

        for y in stride(from: 0, to: h, by: step) {
            for x in stride(from: 0, to: w, by: step) {
                let idx = y * w + x
                let z = depthM[idx]
                let x3d = (Float(x) - cx) * z / fx
                let y3d = -(Float(y) - cy) * z / fx
                vertices.append(SCNVector3(x3d, y3d, -z))

                let d = Int(depthU8[idx])
                let r: Float, g: Float, b: Float
                switch effect {
                case .cloud3DTrueRGB:
                    let off = idx * 4
                    r = Float(bgra[off + 2]) / 255.0
                    g = Float(bgra[off + 1]) / 255.0
                    b = Float(bgra[off]) / 255.0
                case .cloud3DInferno:
                    let c = Self.infernoLUT[d]
                    r = Float(c.0) / 255.0; g = Float(c.1) / 255.0; b = Float(c.2) / 255.0
                case .cloud3DTurbo:
                    let c = Self.turboLUT[d]
                    r = Float(c.0) / 255.0; g = Float(c.1) / 255.0; b = Float(c.2) / 255.0
                case .cloud3DArctic:
                    let v = Float(d) / 255.0
                    r = v * 0.35; g = 0.4 + v * 0.6; b = 0.7 + v * 0.3
                case .cloud3DMatrix:
                    let v = Float(d) / 255.0
                    r = v * 0.15; g = 0.25 + v * 0.75; b = v * 0.25
                case .cloud3DElevation:
                    let hNorm = min(1.0, max(0.0, (y3d + 1.5) / 3.0))
                    let c = Self.turboLUT[Int(hNorm * 255.0)]
                    r = Float(c.0) / 255.0; g = Float(c.1) / 255.0; b = Float(c.2) / 255.0
                default:
                    let v = Float(d) / 255.0
                    r = v; g = v; b = v
                }
                colors.append(contentsOf: [r, g, b, 1.0])
            }
        }

        let vData = Data(bytes: vertices, count: vertices.count * MemoryLayout<SCNVector3>.size)
        let cData = Data(bytes: colors, count: colors.count * MemoryLayout<Float>.size)

        let vSource = SCNGeometrySource(data: vData, semantic: .vertex, vectorCount: vertices.count, usesFloatComponents: true, componentsPerVector: 3, bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0, dataStride: MemoryLayout<SCNVector3>.size)
        let cSource = SCNGeometrySource(data: cData, semantic: .color, vectorCount: vertices.count, usesFloatComponents: true, componentsPerVector: 4, bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0, dataStride: MemoryLayout<Float>.size * 4)

        if cachedIndexCount != vertices.count {
            let indices = (0..<Int32(vertices.count)).map { $0 }
            cachedIndexData = Data(bytes: indices, count: indices.count * MemoryLayout<Int32>.size)
            cachedIndexCount = vertices.count
        }
        let element = SCNGeometryElement(data: cachedIndexData, primitiveType: .point, primitiveCount: vertices.count, bytesPerIndex: MemoryLayout<Int32>.size)
        element.pointSize = CGFloat(effect == .cloud3DVoxel ? pSize * 2.0 : pSize)
        element.minimumPointScreenSpaceRadius = 1.5
        element.maximumPointScreenSpaceRadius = 14.0

        let geom = SCNGeometry(sources: [vSource, cSource], elements: [element])
        geom.materials = [Self.pointMaterial]
        return geom
    }

    private func render2DEffect(effect: LidarEffect, bgra: [UInt8], depthU8: [UInt8], depthM: [Float], w: Int, h: Int) -> [UInt8] {
        var out = [UInt8](repeating: 255, count: w * h * 4)
        let cx = Float(w) * 0.5
        let cy = Float(h) * 0.5

        if effect == .radarTopDown {
            out = [UInt8](repeating: 10, count: w * h * 4)
            for i in 0..<(w * h) { out[i * 4 + 3] = 255 }
            let fx = Float(w) * 0.55
            for y in stride(from: h / 5, to: (h * 4) / 5, by: 2) {
                for x in stride(from: 0, to: w, by: 2) {
                    let idx = y * w + x
                    let z = depthM[idx]
                    let px = Int(((Float(x) - cx) * z / fx / 3.5) * (Float(w) * 0.45) + cx)
                    let py = Int(Float(h - 20) - (z / 6.2) * Float(h - 40))
                    if px >= 1 && px < w - 1 && py >= 1 && py < h - 1 {
                        let c = Self.turboLUT[Int(depthU8[idx])]
                        let off = (py * w + px) * 4
                        out[off] = c.2; out[off + 1] = c.1; out[off + 2] = c.0
                    }
                }
            }
            return out
        }

        if effect == .sideProfileSlice {
            out = [UInt8](repeating: 10, count: w * h * 4)
            for i in 0..<(w * h) { out[i * 4 + 3] = 255 }
            let fx = Float(w) * 0.55
            for y in stride(from: 0, to: h, by: 2) {
                for x in stride(from: w / 3, to: (w * 2) / 3, by: 3) {
                    let idx = y * w + x
                    let z = depthM[idx]
                    let y3d = -(Float(y) - cy) * z / fx
                    let px = Int((z / 6.2) * Float(w - 40) + 20)
                    let py = Int(cy - y3d * Float(h) * 0.35)
                    if px >= 1 && px < w - 1 && py >= 1 && py < h - 1 {
                        let c = Self.infernoLUT[Int(depthU8[idx])]
                        let off = (py * w + px) * 4
                        out[off] = c.2; out[off + 1] = c.1; out[off + 2] = c.0
                    }
                }
            }
            return out
        }

        for y in 0..<h {
            for x in 0..<w {
                let idx = y * w + x
                let off = idx * 4
                let d = Int(depthU8[idx])
                let dx = (x > 0) ? abs(d - Int(depthU8[idx - 1])) : 0
                let dy = (y > 0) ? abs(d - Int(depthU8[idx - w])) : 0
                let edge = dx + dy

                var r: UInt8 = 0, g: UInt8 = 0, b: UInt8 = 0
                switch effect {
                case .crispBW:
                    let c = (edge > 10) ? 255 : d
                    r = UInt8(c); g = UInt8(c); b = UInt8(c)
                case .crispEdgeOnly:
                    let c = (edge > 6) ? min(255, edge * 14) : 0
                    r = UInt8(c); g = UInt8(c); b = UInt8(c)
                case .velodyne64:
                    if y % 6 == 0 {
                        let c = Self.turboLUT[d]; r = c.0; g = c.1; b = c.2
                    }
                case .livoxRosette:
                    let rx = Float(x) - cx, ry = Float(y) - cy
                    let rad = sqrt(rx * rx + ry * ry)
                    let ang = atan2(ry, rx)
                    let petal = abs(sin(ang * 5.0 + rad * 0.04))
                    if petal > 0.85 {
                        let c = Self.infernoLUT[d]; r = c.0; g = c.1; b = c.2
                    }
                case .hesaiElevation:
                    let band = (d / 24) * 24
                    let c = Self.turboLUT[band]; r = c.0; g = c.1; b = c.2
                case .topoContours:
                    let isRing = (x > 0 && y > 0) && ((d / 16 != Int(depthU8[idx - 1]) / 16) || (d / 16 != Int(depthU8[idx - w]) / 16))
                    let base = UInt8(d / 3)
                    r = isRing ? 255 : base; g = isRing ? 255 : base; b = isRing ? 255 : base
                case .surfaceNormals:
                    let gx = (x > 0) ? (d - Int(depthU8[idx - 1])) : 0
                    let gy = (y > 0) ? (d - Int(depthU8[idx - w])) : 0
                    r = UInt8(min(255, max(0, 128 + gx * 8)))
                    g = UInt8(min(255, max(0, 128 + gy * 8)))
                    b = UInt8(min(255, 160 + d / 3))
                case .slamFeatures:
                    let v = (edge > 9) ? 255 : (d / 5)
                    r = (edge > 9) ? 0 : UInt8(v)
                    g = UInt8(v)
                    b = (edge > 9) ? 180 : UInt8(v)
                case .heatInferno:
                    let c = Self.infernoLUT[d]; r = c.0; g = c.1; b = c.2
                case .heatTurbo:
                    let c = Self.turboLUT[d]; r = c.0; g = c.1; b = c.2
                case .heatMagma:
                    let c = Self.magmaLUT[d]; r = c.0; g = c.1; b = c.2
                case .heatPlasma:
                    let c = Self.plasmaLUT[d]; r = c.0; g = c.1; b = c.2
                case .heatViridis:
                    let c = Self.viridisLUT[d]; r = c.0; g = c.1; b = c.2
                case .arcticCyan:
                    r = UInt8(d / 3); g = UInt8(min(255, 80 + d * 2 / 3)); b = UInt8(min(255, 140 + d / 2))
                case .matrixGreen:
                    r = UInt8(d / 6); g = UInt8(d); b = UInt8(d / 5)
                case .obstacleAlert:
                    if depthM[idx] < 1.2 {
                        r = 255; g = 45; b = 45
                    } else {
                        let v = UInt8(d / 2); r = v; g = v; b = v
                    }
                case .xrayInverted:
                    let inv = UInt8(255 - d); r = inv; g = inv; b = inv
                case .tofPhaseWrap:
                    let wrap = (d * 4) % 256
                    let c = Self.turboLUT[wrap]; r = c.0; g = c.1; b = c.2
                case .irReflectance:
                    let lum = (Int(bgra[off + 2]) * 77 + Int(bgra[off + 1]) * 150 + Int(bgra[off]) * 29) >> 8
                    let ir = UInt8(min(255, (lum + d) / 2))
                    r = ir; g = ir; b = ir
                case .groundSegmentation:
                    if y > (h * 2) / 3 && depthM[idx] > 1.0 {
                        r = 0; g = 180; b = 120
                    } else if depthM[idx] < 1.5 {
                        r = 255; g = 160; b = 0
                    } else {
                        let v = UInt8(d / 2); r = v; g = v; b = v
                    }
                case .colorDepthHybrid:
                    let c = Self.infernoLUT[d]
                    r = UInt8((Int(bgra[off + 2]) * 55 + Int(c.0) * 45) / 100)
                    g = UInt8((Int(bgra[off + 1]) * 55 + Int(c.1) * 45) / 100)
                    b = UInt8((Int(bgra[off]) * 55 + Int(c.2) * 45) / 100)
                case .colorCrispContours:
                    if edge > 10 {
                        r = 0; g = 255; b = 180
                    } else {
                        r = bgra[off + 2]; g = bgra[off + 1]; b = bgra[off]
                    }
                default:
                    r = UInt8(d); g = UInt8(d); b = UInt8(d)
                }

                out[off] = b; out[off + 1] = g; out[off + 2] = r; out[off + 3] = 255
            }
        }
        return out
    }

    private func makeNSImage(fromBGRA buffer: inout [UInt8], width: Int, height: Int, detections: [YoloDetection], centerMeters: Float) -> NSImage? {
        let cs = CGColorSpaceCreateDeviceRGB()
        let bi = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(data: &buffer, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: cs, bitmapInfo: bi) else {
            return nil
        }
        // Center rangefinder crosshair
        let cx = CGFloat(width) * 0.5
        let cy = CGFloat(height) * 0.5
        ctx.setStrokeColor(NSColor.cyan.cgColor)
        ctx.setLineWidth(1.5)
        ctx.move(to: CGPoint(x: cx - 10, y: cy)); ctx.addLine(to: CGPoint(x: cx + 10, y: cy))
        ctx.move(to: CGPoint(x: cx, y: cy - 10)); ctx.addLine(to: CGPoint(x: cx, y: cy + 10))
        ctx.strokePath()
        let cTxt = String(format: "%.2fm", centerMeters) as NSString
        let cAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .bold),
            .foregroundColor: NSColor.cyan,
            .backgroundColor: NSColor.black.withAlphaComponent(0.7)
        ]
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(cgContext: ctx, flipped: false)
        cTxt.draw(at: CGPoint(x: cx + 8, y: cy - 16), withAttributes: cAttrs)
        NSGraphicsContext.restoreGraphicsState()
        for det in detections {
            // Convert top-left normRect to CoreGraphics bottom-left coords
            let cgRect = CGRect(
                x: det.rect.minX * CGFloat(width),
                y: (1.0 - det.rect.maxY) * CGFloat(height),
                width: det.rect.width * CGFloat(width),
                height: det.rect.height * CGFloat(height)
            )
            ctx.setStrokeColor(NSColor.systemMint.cgColor)
            ctx.setLineWidth(2.0)
            ctx.stroke(cgRect)

            let text = String(format: "%@ %.2fm", det.label, det.distanceMeters) as NSString
            let attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.boldSystemFont(ofSize: 12),
                .foregroundColor: NSColor.black,
                .backgroundColor: NSColor.systemMint
            ]
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = NSGraphicsContext(cgContext: ctx, flipped: false)
            text.draw(at: CGPoint(x: cgRect.minX, y: min(CGFloat(height - 16), cgRect.maxY + 2)), withAttributes: attrs)
            NSGraphicsContext.restoreGraphicsState()
        }
        guard let cg = ctx.makeImage() else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: width, height: height))
    }

    func exportPLYToDesktop() {
        guard !lastDepthM.isEmpty, lastW > 0, lastH > 0 else { return }
        let desktop = FileManager.default.urls(for: .desktopDirectory, in: .userDomainMask).first!
        let df = DateFormatter(); df.dateFormat = "yyyyMMdd_HHmmss"
        let url = desktop.appendingPathComponent("ActionVision_PointCloud_\(df.string(from: Date())).ply")
        let fx = Float(lastW) * 0.65
        var lines = ["ply", "format ascii 1.0", "element vertex 0", "property float x", "property float y", "property float z", "property uchar red", "property uchar green", "property uchar blue", "end_header"]
        var count = 0
        for y in stride(from: 0, to: lastH, by: 2) {
            for x in stride(from: 0, to: lastW, by: 2) {
                let idx = y * lastW + x
                let z = lastDepthM[idx]
                let x3d = (Float(x) - Float(lastW) * 0.5) * z / fx
                let y3d = -(Float(y) - Float(lastH) * 0.5) * z / fx
                let off = idx * 4
                lines.append(String(format: "%.3f %.3f %.3f %d %d %d", x3d, y3d, z, lastBGRA[off + 2], lastBGRA[off + 1], lastBGRA[off]))
                count += 1
            }
        }
        lines[2] = "element vertex \(count)"
        try? lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
        statusText = "Exported \(count) 3D points to Desktop"
    }

    func openFeedback() {
        let os = ProcessInfo.processInfo.operatingSystemVersionString
        let cam = devices.first(where: { $0.uniqueID == selectedDeviceID })?.localizedName ?? "Unknown"
        let body = "macOS: \(os)%0ACamera: \(cam)%0AEffect: \(effect.title)%0AFPS: \(String(format: "%.1f", fps))%0A%0AFeedback:%0A"
        if let url = URL(string: "https://github.com/leobillan/dji-action4-lidar-depth/issues/new?title=ActionVision%20Feedback&body=\(body.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? "")") {
            NSWorkspace.shared.open(url)
        }
    }
}

struct InteractiveSceneView: NSViewRepresentable {
    let scene: SCNScene

    func makeNSView(context: Context) -> SCNView {
        let view = SCNView()
        view.scene = scene
        view.allowsCameraControl = true
        view.cameraControlConfiguration.allowsTranslation = true
        view.preferredFramesPerSecond = 60
        view.antialiasingMode = .multisampling4X
        view.autoenablesDefaultLighting = false
        view.backgroundColor = NSColor(red: 0.03, green: 0.04, blue: 0.06, alpha: 1.0)
        return view
    }

    func updateNSView(_ nsView: SCNView, context: Context) {}
}

struct ContentView: View {
    @StateObject private var engine = LidarEngine()

    var body: some View {
        NavigationSplitView {
            List {
                Section("Camera") {
                    Picker("Device", selection: $engine.selectedDeviceID) {
                        ForEach(engine.devices, id: \.uniqueID) { dev in
                            Text(dev.localizedName).tag(dev.uniqueID)
                        }
                    }
                    .labelsHidden()

                    HStack {
                        Button(engine.isRunning ? "Stop" : "Start") {
                            engine.isRunning ? engine.stop() : engine.start()
                        }
                        .buttonStyle(.borderedProminent)
                        Button("Refresh") { engine.refreshDevices() }
                    }
                }

                Section("AI & 3D Controls") {
                    Toggle("YOLOv8n + Distance", isOn: $engine.yoloEnabled)
                    if engine.effect.is3D {
                        VStack(alignment: .leading) {
                            Text("Point Size: \(String(format: "%.1f", engine.pointSize))")
                                .font(.caption)
                            Slider(value: $engine.pointSize, in: 1.5...10.0)
                        }
                        Button("Reset 3D Orbit") { engine.resetCamera() }
                    }
                    VStack(alignment: .leading) {
                        Text("Depth Scale: \(String(format: "%.1fx", engine.depthScale))")
                            .font(.caption)
                        Slider(value: $engine.depthScale, in: 0.4...2.5)
                    }
                }

                Section("32 LiDAR Sensor Effects") {
                    ForEach(LidarEffect.allCases) { eff in
                        Button {
                            engine.effect = eff
                        } label: {
                            HStack {
                                Text(eff.title)
                                    .font(.system(size: 12, weight: engine.effect == eff ? .bold : .regular))
                                Spacer()
                                if engine.effect == eff {
                                    Image(systemName: "checkmark.circle.fill")
                                        .foregroundStyle(.tint)
                                }
                            }
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            .navigationSplitViewColumnWidth(min: 250, ideal: 270)
        } detail: {
            VStack(spacing: 0) {
                ZStack {
                    Color.black
                    if !engine.isRunning {
                        VStack(spacing: 16) {
                            Image(nsImage: NSApp.applicationIconImage)
                                .resizable()
                                .frame(width: 84, height: 84)
                                .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                            Text("ActionVision LiDAR 3D")
                                .font(.title.bold())
                            Text("Select your DJI Osmo Action 4 in the sidebar and click Start.")
                                .foregroundStyle(.secondary)
                            Button("Start Live LiDAR") { engine.start() }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.large)
                        }
                    } else if engine.effect.is3D {
                        InteractiveSceneView(scene: engine.scene)
                        VStack {
                            HStack {
                                Text("Drag to Orbit · Scroll/Pinch to Zoom · Right-Drag to Pan")
                                    .font(.caption)
                                    .padding(6)
                                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 8))
                                Spacer()
                            }
                            Spacer()
                        }
                        .padding(12)
                    } else if let img = engine.currentImage {
                        Image(nsImage: img)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                    } else {
                        ProgressView("Starting CoreML Depth + YOLOv8n...")
                    }
                }

                HStack(spacing: 12) {
                    Text(engine.statusText)
                    Spacer()
                    if !engine.detections.isEmpty {
                        Text("YOLO: " + engine.detections.prefix(3).map { "\($0.label) \(String(format: "%.1fm", $0.distanceMeters))" }.joined(separator: " · "))
                            .foregroundStyle(.mint)
                    }
                    Text(String(format: "%.1f FPS · Min: %.2fm", engine.fps, engine.minObstacleMeters))
                        .monospacedDigit()
                    Button("Export .PLY") { engine.exportPLYToDesktop() }
                    Button("Feedback") { engine.openFeedback() }
                }
                .font(.caption)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(.bar)
            }
        }
        .frame(minWidth: 1080, minHeight: 700)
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
