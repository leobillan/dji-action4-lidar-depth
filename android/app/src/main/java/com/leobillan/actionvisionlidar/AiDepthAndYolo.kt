package com.leobillan.actionvisionlidar

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

class AiDepthAndYolo(context: Context) {

    private var midas: Interpreter? = null
    private var yolo: Interpreter? = null
    private var prevDepth: FloatArray? = null
    var aiStatus: String = "Loading..."
        private set

    private var midasInW = 256
    private var midasInH = 256
    private var yoloInW = 640
    private var yoloInH = 640
    private var yoloNchw = false

    private val cocoLabels = arrayOf(
        "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
        "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
        "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
        "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
        "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
        "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
        "dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
        "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
    )

    init {
        val opts = Interpreter.Options().apply {
            setNumThreads(6)
            setUseXNNPACK(true)
        }
        var mOk = false
        var yOk = false
        var errMsg = ""
        try {
            midas = Interpreter(loadAsset(context, "midas_small.tflite"), opts)
            val s = midas!!.getInputTensor(0).shape()
            if (s.size == 4) {
                midasInH = s[1]
                midasInW = s[2]
            }
            mOk = true
        } catch (t: Throwable) {
            errMsg += "M:${t.javaClass.simpleName} "
        }
        try {
            yolo = Interpreter(loadAsset(context, "yolov8n.tflite"), opts)
            val s = yolo!!.getInputTensor(0).shape()
            if (s.size == 4) {
                if (s[1] == 3) {
                    yoloNchw = true; yoloInH = s[2]; yoloInW = s[3]
                } else {
                    yoloNchw = false; yoloInH = s[1]; yoloInW = s[2]
                }
            }
            yOk = true
        } catch (t: Throwable) {
            errMsg += "Y:${t.javaClass.simpleName}"
        }
        aiStatus = if (mOk && yOk) "MiDaS + YOLOv8n OK" else errMsg.trim()
    }

    private fun loadAsset(context: Context, name: String): MappedByteBuffer {
        val fd = context.assets.openFd(name)
        FileInputStream(fd.fileDescriptor).use { fis ->
            return fis.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.length)
        }
    }

    fun isReady(): Boolean = midas != null

    fun estimateDepth(src: Bitmap): Pair<FloatArray, Pair<Int, Int>> {
        val interp = midas
        if (interp == null) {
            // Fallback fast luminance depth if model failed
            val w = 128; val h = 96
            val scaled = Bitmap.createScaledBitmap(src, w, h, true)
            val px = IntArray(w * h)
            scaled.getPixels(px, 0, w, 0, 0, w, h)
            val out = FloatArray(w * h)
            for (i in px.indices) {
                val c = px[i]
                val r = ((c shr 16) and 0xFF) / 255f
                val g = ((c shr 8) and 0xFF) / 255f
                val b = (c and 0xFF) / 255f
                out[i] = 0.299f * r + 0.587f * g + 0.114f * b
            }
            return Pair(out, Pair(w, h))
        }

        val w = midasInW
        val h = midasInH
        val scaled = Bitmap.createScaledBitmap(src, w, h, true)
        val pixels = IntArray(w * h)
        scaled.getPixels(pixels, 0, w, 0, 0, w, h)

        val input = ByteBuffer.allocateDirect(4 * w * h * 3).order(ByteOrder.nativeOrder())
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)
        for (p in pixels) {
            val r = (((p shr 16) and 0xFF) / 255f - mean[0]) / std[0]
            val g = (((p shr 8) and 0xFF) / 255f - mean[1]) / std[1]
            val b = ((p and 0xFF) / 255f - mean[2]) / std[2]
            input.putFloat(r)
            input.putFloat(g)
            input.putFloat(b)
        }
        input.rewind()

        val outShape = interp.getOutputTensor(0).shape()
        val outCount = outShape.fold(1) { acc, v -> acc * v }
        val output = ByteBuffer.allocateDirect(4 * outCount).order(ByteOrder.nativeOrder())
        interp.run(input, output)
        output.rewind()

        val raw = FloatArray(w * h)
        var mn = Float.MAX_VALUE
        var mx = -Float.MAX_VALUE
        for (i in raw.indices) {
            val v = output.float
            raw[i] = v
            if (v < mn) mn = v
            if (v > mx) mx = v
        }
        val span = max(1e-5f, mx - mn)
        val prev = prevDepth
        for (i in raw.indices) {
            val norm = ((raw[i] - mn) / span).coerceIn(0f, 1f)
            raw[i] = if (prev != null && prev.size == raw.size) {
                0.65f * norm + 0.35f * prev[i]
            } else {
                norm
            }
        }
        prevDepth = raw
        return Pair(raw, Pair(w, h))
    }

    fun detectObjects(src: Bitmap, depthMap: FloatArray, depthW: Int, depthH: Int): List<YoloDetection> {
        val interp = yolo ?: return emptyList()
        val w = yoloInW
        val h = yoloInH
        val scaled = Bitmap.createScaledBitmap(src, w, h, true)
        val pixels = IntArray(w * h)
        scaled.getPixels(pixels, 0, w, 0, 0, w, h)

        val input = ByteBuffer.allocateDirect(4 * w * h * 3).order(ByteOrder.nativeOrder())
        if (yoloNchw) {
            for (c in 0 until 3) {
                for (p in pixels) {
                    val v = when (c) {
                        0 -> ((p shr 16) and 0xFF) / 255f
                        1 -> ((p shr 8) and 0xFF) / 255f
                        else -> (p and 0xFF) / 255f
                    }
                    input.putFloat(v)
                }
            }
        } else {
            for (p in pixels) {
                input.putFloat(((p shr 16) and 0xFF) / 255f)
                input.putFloat(((p shr 8) and 0xFF) / 255f)
                input.putFloat((p and 0xFF) / 255f)
            }
        }
        input.rewind()

        val outShape = interp.getOutputTensor(0).shape()
        if (outShape.size != 3) return emptyList()
        val d1 = outShape[1]
        val d2 = outShape[2]
        val outBuf = ByteBuffer.allocateDirect(4 * d1 * d2).order(ByteOrder.nativeOrder())
        interp.run(input, outBuf)
        outBuf.rewind()
        val flat = FloatArray(d1 * d2)
        for (i in flat.indices) flat[i] = outBuf.float

        val channelsFirst = (d1 == 84) // [1, 84, N] vs [1, N, 84]
        val numBoxes = if (channelsFirst) d2 else d1
        val numAttrs = if (channelsFirst) d1 else d2
        if (numAttrs < 5) return emptyList()

        val candidates = ArrayList<YoloDetection>()
        for (i in 0 until numBoxes) {
            fun at(attr: Int): Float = if (channelsFirst) flat[attr * numBoxes + i] else flat[i * numAttrs + attr]
            var bestScore = 0f
            var bestCls = 0
            for (c in 4 until min(numAttrs, 84)) {
                val sc = at(c)
                if (sc > bestScore) {
                    bestScore = sc
                    bestCls = c - 4
                }
            }
            if (bestScore < 0.38f) continue

            var cx = at(0)
            var cy = at(1)
            var bw = at(2)
            var bh = at(3)
            if (cx > 2f || cy > 2f || bw > 2f || bh > 2f) {
                cx /= w.toFloat(); cy /= h.toFloat(); bw /= w.toFloat(); bh /= h.toFloat()
            }
            val l = (cx - bw * 0.5f).coerceIn(0f, 1f)
            val t = (cy - bh * 0.5f).coerceIn(0f, 1f)
            val r = (cx + bw * 0.5f).coerceIn(0f, 1f)
            val b = (cy + bh * 0.5f).coerceIn(0f, 1f)

            val dx = (cx * depthW).toInt().coerceIn(0, depthW - 1)
            val dy = (cy * depthH).toInt().coerceIn(0, depthH - 1)
            val invDepth = depthMap[dy * depthW + dx].coerceIn(0.05f, 1f)
            val distM = (0.45f / invDepth).coerceIn(0.3f, 15.0f)

            val label = if (bestCls in cocoLabels.indices) cocoLabels[bestCls] else "obj"
            candidates.add(YoloDetection(label, bestScore, RectF(l, t, r, b), distM))
        }

        // NMS
        candidates.sortByDescending { it.confidence }
        val kept = ArrayList<YoloDetection>()
        for (cand in candidates) {
            var overlap = false
            for (k in kept) {
                if (iou(cand.boxNorm, k.boxNorm) > 0.45f) {
                    overlap = true; break
                }
            }
            if (!overlap) kept.add(cand)
            if (kept.size >= 12) break
        }
        return kept
    }

    private fun iou(a: RectF, b: RectF): Float {
        val ix = max(0f, min(a.right, b.right) - max(a.left, b.left))
        val iy = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
        val inter = ix * iy
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union > 0f) inter / union else 0f
    }
}
