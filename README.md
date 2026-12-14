# ScanTag (Open Source)

<p align="center">
  <img src="docs/assets/logo.png" width="96" alt="ScanTag Logo" />
</p>

**Open-source AR 3D Room Scanner &amp; Cloud AI Price Tagger — Samsung One UI (Galaxy S25) &amp; iPhone (Liquid Glass `.ipa`).**

- **Website:** https://leobillan.github.io/dji-action4-lidar-depth/
- **Latest Release (`scantag-v1.0.0`):** https://github.com/leobillan/dji-action4-lidar-depth/releases/tag/scantag-v1.0.0

---

## Features

- **3D Room Scan &amp; Revisit:** High-definition 3D particle point cloud (`250,000` points / `3 cm` voxels on Galaxy S25 `120Hz` OpenGL ES 3.0; `SceneKit` + `SCNParticleSystem` on iPhone). Save your room and revisit/navigate inside it anytime.
- **Cloud Vision AI Object &amp; Price Detection:** Uses **Cloud Vision AI** (`Gemini 2.5 Flash`, `OpenAI GPT-4o-mini`, or `OpenRouter`) to identify exact products (e.g., `Bambu Lab P2S`) and display **circled price tags** (`✦ Bambu Lab P2S • €799`).
- **Live Internet Price Sheet:** Tap any circled price tag to open an in-app bottom sheet (`WebView` / `WKWebView`) showing live web prices.
- **Native Platform Design:**
  - **Android (`ScanTag-v1.0.0-GalaxyS25.apk`):** Strict Samsung One UI Native Design (`#000000` OLED, `#17171A` `26dp` cards, `#0381FE`, Galaxy AI `✦` pills, thumb-reach bottom controls, update banner).
  - **iOS (`ScanTag-v1.0.0-iOS-unsigned.ipa`):** Native Apple Liquid Glass SwiftUI interface (`.ultraThinMaterial`, concentric `30pt` rounded viewport, floating glass pill bar).
