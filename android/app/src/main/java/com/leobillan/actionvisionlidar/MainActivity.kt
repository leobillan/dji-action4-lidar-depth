package com.leobillan.actionvisionlidar

import android.content.Intent
import android.net.Uri
import java.net.HttpURLConnection
import java.net.URL
import org.json.JSONObject
import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix as AndroidMatrix
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import android.hardware.camera2.CameraMetadata
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity(), SensorEventListener {

    private lateinit var cameraPreview: PreviewView
    private lateinit var lidarOverlay: LidarOverlayView
    private lateinit var glPointCloud: PointCloudGLView
    private lateinit var roomCompass: RoomCompassView
    private lateinit var tvStatsBadge: TextView
    private lateinit var updateBanner: LinearLayout
    private lateinit var tvUpdateBanner: TextView
    private lateinit var tvScanHint: TextView
    private lateinit var tvYoloBadge: TextView
    private lateinit var tab3dScan: TextView
    private lateinit var tabLidarYolo: TextView
    private lateinit var btnScan: Button
    private lateinit var seekDepth: SeekBar
    private lateinit var seekPointSize: SeekBar
    private lateinit var switchYolo: SwitchCompat
    private lateinit var effectChipsContainer: LinearLayout

    private lateinit var aiEngine: AiDepthAndYolo
    private val aiExecutor = Executors.newSingleThreadExecutor()
    private val isProcessing = AtomicBoolean(false)

    private lateinit var sensorManager: SensorManager
    private var rotSensor: Sensor? = null
    private val rotMatrix = FloatArray(9)
    private val orientationAngles = FloatArray(3)
    private var lastCaptureYawDeg = -999f
    private var lastCapturePitchDeg = -999f
    private val visitedSectors = BooleanArray(36)

    @Volatile private var mode3D = true
    @Volatile private var isScanningRoom = false
    @Volatile private var currentEffect = LidarEffect.CRISP_BW
    @Volatile private var depthScale = 2.0f
    @Volatile private var cameraModeIndex = 0 // 0=Back, 1=Front, 2=External USB-C
    @Volatile private var yoloEnabled = true

    private val requestCamPerm = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else Toast.makeText(this, "Camera permission required", Toast.LENGTH_LONG).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val lp = window.attributes
            lp.preferredDisplayModeId = 0
            lp.preferredRefreshRate = 120f
            window.attributes = lp
        }
        setContentView(R.layout.activity_main)

        cameraPreview = findViewById(R.id.cameraPreview)
        cameraPreview.implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        lidarOverlay = findViewById(R.id.lidarOverlay)
        glPointCloud = findViewById(R.id.glPointCloud)
        roomCompass = findViewById(R.id.roomCompass)
        tvStatsBadge = findViewById(R.id.tvStatsBadge)
        updateBanner = findViewById(R.id.updateBanner)
        tvUpdateBanner = findViewById(R.id.tvUpdateBanner)
        findViewById<TextView>(R.id.btnDismissUpdate).setOnClickListener {
            updateBanner.visibility = View.GONE
        }
        checkForUpdates()
        tvScanHint = findViewById(R.id.tvScanHint)
        tvYoloBadge = findViewById(R.id.tvYoloBadge)
        tab3dScan = findViewById(R.id.tab3dScan)
        tabLidarYolo = findViewById(R.id.tabLidarYolo)
        btnScan = findViewById(R.id.btnScan)
        seekDepth = findViewById(R.id.seekDepth)
        seekPointSize = findViewById(R.id.seekPointSize)
        switchYolo = findViewById(R.id.switchYolo)
        effectChipsContainer = findViewById(R.id.effectChipsContainer)

        aiEngine = AiDepthAndYolo(this)
        tvYoloBadge.text = aiEngine.aiStatus
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        rotSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)

        setupEffectChips()
        setupControls()
        updateTabUI()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestCamPerm.launch(Manifest.permission.CAMERA)
        }
    }

    private fun setupEffectChips() {
        effectChipsContainer.removeAllViews()
        LidarEffect.values().forEach { eff ->
            val tv = TextView(this).apply {
                text = eff.title
                textSize = 12f
                setPadding(28, 16, 28, 16)
                val lp = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                )
                lp.marginEnd = 12
                layoutParams = lp
                setOnClickListener {
                    currentEffect = eff
                    refreshChipStyles()
                }
                tag = eff
            }
            effectChipsContainer.addView(tv)
        }
        refreshChipStyles()
    }

    private fun refreshChipStyles() {
        for (i in 0 until effectChipsContainer.childCount) {
            val tv = effectChipsContainer.getChildAt(i) as TextView
            val eff = tv.tag as LidarEffect
            if (eff == currentEffect) {
                tv.setBackgroundResource(R.drawable.oneui_pill_primary)
                tv.setTextColor(ContextCompat.getColor(this, R.color.oneui_text_primary))
            } else {
                tv.setBackgroundResource(R.drawable.oneui_squircle_btn)
                tv.setTextColor(ContextCompat.getColor(this, R.color.oneui_text_secondary))
            }
        }
    }

    private fun setupControls() {
        tab3dScan.setOnClickListener {
            mode3D = true
            updateTabUI()
        }
        tabLidarYolo.setOnClickListener {
            mode3D = false
            updateTabUI()
        }

        btnScan.setOnClickListener {
            isScanningRoom = !isScanningRoom
            if (isScanningRoom) {
                mode3D = true
                updateTabUI()
                lastCaptureYawDeg = -999f
                btnScan.text = "Stop 3D room scan"
                tvScanHint.text = "Turn slowly 360° to scan room"
            } else {
                btnScan.text = "✦ Start 3D room scan"
                tvScanHint.text = "Drag to orbit • Pinch to zoom"
            }
        }

        findViewById<Button>(R.id.btnClear).setOnClickListener {
            glPointCloud.clearPoints()
            glPointCloud.resetCamera()
            visitedSectors.fill(false)
            roomCompass.updateCoverage(visitedSectors, 0f)
            lastCaptureYawDeg = -999f
            tvStatsBadge.text = "0° • 0 pts"
        }

        findViewById<Button>(R.id.btnSwitchCam).setOnClickListener {
            cameraModeIndex = (cameraModeIndex + 1) % 3
            startCamera()
        }

        findViewById<Button>(R.id.btnExport).setOnClickListener {
            exportPlyToDownloads()
        }

        seekDepth.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                depthScale = (p / 10f).coerceAtLeast(0.5f)
            }
            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })

        seekPointSize.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                glPointCloud.setPointSize((p + 2).toFloat())
            }
            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })

        switchYolo.setOnCheckedChangeListener { _, checked ->
            yoloEnabled = checked
        }
    }

    private fun updateTabUI() {
        val density = resources.displayMetrics.density
        if (mode3D) {
            tab3dScan.setBackgroundResource(R.drawable.oneui_pill_primary)
            tab3dScan.setTextColor(ContextCompat.getColor(this, R.color.oneui_text_primary))
            tabLidarYolo.background = null
            tabLidarYolo.setTextColor(ContextCompat.getColor(this, R.color.oneui_text_secondary))
            glPointCloud.visibility = View.VISIBLE
            roomCompass.visibility = View.VISIBLE
            lidarOverlay.visibility = View.GONE
            val lp = cameraPreview.layoutParams as android.widget.FrameLayout.LayoutParams
            lp.width = (88 * density).toInt()
            lp.height = (116 * density).toInt()
            lp.gravity = android.view.Gravity.BOTTOM or android.view.Gravity.END
            lp.setMargins(0, 0, (10 * density).toInt(), (10 * density).toInt())
            cameraPreview.layoutParams = lp
            cameraPreview.visibility = View.VISIBLE
            cameraPreview.bringToFront()
            tvScanHint.visibility = View.VISIBLE
        } else {
            tabLidarYolo.setBackgroundResource(R.drawable.oneui_pill_primary)
            tabLidarYolo.setTextColor(ContextCompat.getColor(this, R.color.oneui_text_primary))
            tab3dScan.background = null
            tab3dScan.setTextColor(ContextCompat.getColor(this, R.color.oneui_text_secondary))
            glPointCloud.visibility = View.GONE
            roomCompass.visibility = View.GONE
            lidarOverlay.visibility = View.VISIBLE
            val lp = cameraPreview.layoutParams as android.widget.FrameLayout.LayoutParams
            lp.width = android.widget.FrameLayout.LayoutParams.MATCH_PARENT
            lp.height = android.widget.FrameLayout.LayoutParams.MATCH_PARENT
            lp.gravity = android.view.Gravity.NO_GRAVITY
            lp.setMargins(0, 0, 0, 0)
            cameraPreview.layoutParams = lp
            cameraPreview.visibility = View.VISIBLE
            lidarOverlay.bringToFront()
            tvYoloBadge.bringToFront()
            tvScanHint.visibility = View.GONE
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(cameraPreview.surfaceProvider)
            }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analysis.setAnalyzer(aiExecutor) { imageProxy ->
                if (!isProcessing.compareAndSet(false, true)) {
                    imageProxy.close()
                    return@setAnalyzer
                }
                try {
                    val bmp = imageProxy.toBitmap()
                    val rotated = rotateBitmap(bmp, imageProxy.imageInfo.rotationDegrees.toFloat())
                    processFrame(rotated)
                } catch (_: Throwable) {
                } finally {
                    isProcessing.set(false)
                    imageProxy.close()
                }
            }

            val selector = when (cameraModeIndex) {
                1 -> CameraSelector.DEFAULT_FRONT_CAMERA
                2 -> {
                    val hasExt = provider.availableCameraInfos.any {
                        Camera2CameraInfo.from(it).getCameraCharacteristic(
                            android.hardware.camera2.CameraCharacteristics.LENS_FACING
                        ) == CameraMetadata.LENS_FACING_EXTERNAL
                    }
                    if (hasExt) {
                        CameraSelector.Builder().addCameraFilter { infos ->
                            infos.filter {
                                Camera2CameraInfo.from(it).getCameraCharacteristic(
                                    android.hardware.camera2.CameraCharacteristics.LENS_FACING
                                ) == CameraMetadata.LENS_FACING_EXTERNAL
                            }
                        }.build()
                    } else {
                        cameraModeIndex = 0
                        Toast.makeText(this, "No USB-C External Camera detected — Back Camera", Toast.LENGTH_SHORT).show()
                        CameraSelector.DEFAULT_BACK_CAMERA
                    }
                }
                else -> CameraSelector.DEFAULT_BACK_CAMERA
            }
            provider.unbindAll()
            provider.bindToLifecycle(this, selector, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun rotateBitmap(src: Bitmap, deg: Float): Bitmap {
        if (deg == 0f) return src
        val m = AndroidMatrix().apply { postRotate(deg) }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
    }

    private fun processFrame(frame: Bitmap) {
        val t0 = System.nanoTime()
        val (depthMap, dims) = aiEngine.estimateDepth(frame)
        val dw = dims.first
        val dh = dims.second
        val centerInv = depthMap[(dh / 2) * dw + (dw / 2)].coerceIn(0.05f, 1f)
        val centerDistM = (0.45f / centerInv).coerceIn(0.3f, 15.0f)

        val dets = if (yoloEnabled) aiEngine.detectObjects(frame, depthMap, dw, dh) else emptyList()

        if (!mode3D) {
            val outBmp = Bitmap.createBitmap(dw, dh, Bitmap.Config.ARGB_8888)
            val scaledSrc = Bitmap.createScaledBitmap(frame, dw, dh, true)
            val srcPx = IntArray(dw * dh)
            val dstPx = IntArray(dw * dh)
            scaledSrc.getPixels(srcPx, 0, dw, 0, 0, dw, dh)
            val eff = currentEffect
            for (y in 0 until dh) {
                for (x in 0 until dw) {
                    val idx = y * dw + x
                    val c = srcPx[idx]
                    val r = ((c shr 16) and 0xFF) / 255f
                    val g = ((c shr 8) and 0xFF) / 255f
                    val b = (c and 0xFF) / 255f
                    dstPx[idx] = eff.toArgb(depthMap[idx], r, g, b, x, y, dw, dh)
                }
            }
            outBmp.setPixels(dstPx, 0, dw, 0, 0, dw, dh)
            lidarOverlay.updateFrame(outBmp, dets, centerDistM)
        } else if (isScanningRoom) {
            val yawRad = orientationAngles[0]
            val yawDeg = Math.toDegrees(yawRad.toDouble()).toFloat()
            val normDeg = ((yawDeg % 360f) + 360f) % 360f
            val sector = (normDeg / 10f).toInt().coerceIn(0, 35)
            visitedSectors[sector] = true
            roomCompass.updateCoverage(visitedSectors, normDeg)

            // Project downsampled depth frame into 360 world coordinates using phone gyro yaw/pitch (S25 dense step=3)
            val step = 3
            val gw = dw / step
            val gh = dh / step
            val count = gw * gh
            val pos = FloatArray(count * 3)
            val col = FloatArray(count * 3)
            val scaledSrc = Bitmap.createScaledBitmap(frame, dw, dh, true)
            val srcPx = IntArray(dw * dh)
            scaledSrc.getPixels(srcPx, 0, dw, 0, 0, dw, dh)
            val eff = currentEffect

            // Snapshot full 3x3 world rotation matrix from TYPE_ROTATION_VECTOR
            val rMat = rotMatrix.clone()
            val dScale = depthScale

            var outIdx = 0
            for (gy in 0 until gh) {
                val y = gy * step
                for (gx in 0 until gw) {
                    val x = gx * step
                    val idx = y * dw + x
                    val invD = depthMap[idx].coerceIn(0.08f, 1f)
                    val zCam = (0.55f / invD).coerceIn(0.4f, 6.0f) * (dScale * 0.5f)
                    val xCam = (x.toFloat() / dw - 0.5f) * zCam * 1.15f
                    val yCam = -(y.toFloat() / dh - 0.5f) * zCam * 1.35f

                    // Device->World 3x3 rotation (camera looks along -Z_device; World Z is Up)
                    val rx = rMat[0] * xCam + rMat[1] * yCam - rMat[2] * zCam
                    val ry = rMat[3] * xCam + rMat[4] * yCam - rMat[5] * zCam
                    val rz = rMat[6] * xCam + rMat[7] * yCam - rMat[8] * zCam

                    pos[outIdx] = rx
                    pos[outIdx + 1] = rz
                    pos[outIdx + 2] = -ry

                    val c = srcPx[idx]
                    val r = ((c shr 16) and 0xFF) / 255f
                    val g = ((c shr 8) and 0xFF) / 255f
                    val b = (c and 0xFF) / 255f
                    val rgb = eff.colorFor(invD, r, g, b, x, y, dw, dh)
                    col[outIdx] = rgb[0]
                    col[outIdx + 1] = rgb[1]
                    col[outIdx + 2] = rgb[2]
                    outIdx += 3
                }
            }
            val pitchDeg = Math.toDegrees(orientationAngles[1].toDouble()).toFloat()
            if (abs(yawDeg - lastCaptureYawDeg) > 3.5f || abs(pitchDeg - lastCapturePitchDeg) > 4.0f || lastCaptureYawDeg < -500f) {
                lastCaptureYawDeg = yawDeg
                lastCapturePitchDeg = pitchDeg
                glPointCloud.appendFramePoints(pos, col, count, replaceMode = false)
            }
        }

        val dtMs = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(1L)
        val fpsVal = (1000f / dtMs).coerceAtMost(60f).roundToInt()
        val coveredDeg = visitedSectors.count { it } * 10
        val pts = glPointCloud.getPointCount()
        runOnUiThread {
            tvStatsBadge.text = "${coveredDeg}° • ${pts / 1000}k pts"
            tvYoloBadge.text = if (dets.isEmpty()) {
                "AI ${fpsVal} FPS (${dtMs}ms) • ${String.format("%.1fm", centerDistM)}"
            } else {
                "${fpsVal} FPS • ${dets[0].label} ${String.format("%.1fm", dets[0].distanceMeters)} (+${dets.size - 1})"
            }
        }
    }

    private fun exportPlyToDownloads() {
        val ply = glPointCloud.exportPlyString()
        val fileName = "ActionVision_RoomScan_${System.currentTimeMillis()}.ply"
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                    put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                }
                val uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                if (uri != null) {
                    contentResolver.openOutputStream(uri)?.use { it.write(ply.toByteArray()) }
                }
            } else {
                val dir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
                File(dir, fileName).writeText(ply)
            }
            Toast.makeText(this, "Saved $fileName to Downloads", Toast.LENGTH_LONG).show()
        } catch (e: Exception) {
            Toast.makeText(this, "Export failed: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun checkForUpdates() {
        aiExecutor.execute {
            try {
                val url = URL("https://api.github.com/repos/leobillan/dji-action4-lidar-depth/releases/latest")
                val conn = (url.openConnection() as HttpURLConnection).apply {
                    connectTimeout = 4000
                    readTimeout = 4000
                    setRequestProperty("Accept", "application/vnd.github+json")
                }
                val body = conn.inputStream.bufferedReader().readText()
                val json = JSONObject(body)
                val latestTag = json.optString("tag_name", "v4.0.0")
                val htmlUrl = json.optString("html_url", "https://github.com/leobillan/dji-action4-lidar-depth/releases")
                val isNewer = latestTag != "v4.0.0" && latestTag.isNotEmpty()
                runOnUiThread {
                    if (isNewer) {
                        tvUpdateBanner.text = "✦ Update available: $latestTag — Tap to download"
                        updateBanner.setBackgroundResource(R.drawable.oneui_galaxy_ai_pill)
                        updateBanner.setOnClickListener {
                            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(htmlUrl)))
                        }
                    } else {
                        tvUpdateBanner.text = "✦ Up to date (v4.0.0 • Galaxy S25 120Hz)"
                    }
                }
            } catch (_: Throwable) {
                runOnUiThread {
                    tvUpdateBanner.text = "✦ v4.0.0 • Galaxy S25 One UI Edition"
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        rotSensor?.let { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
        glPointCloud.onResume()
    }

    override fun onPause() {
        super.onPause()
        sensorManager.unregisterListener(this)
        glPointCloud.onPause()
    }

    override fun onSensorChanged(event: SensorEvent?) {
        if (event?.sensor?.type == Sensor.TYPE_ROTATION_VECTOR || event?.sensor?.type == Sensor.TYPE_GAME_ROTATION_VECTOR) {
            SensorManager.getRotationMatrixFromVector(rotMatrix, event.values)
            SensorManager.getOrientation(rotMatrix, orientationAngles)
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
}
