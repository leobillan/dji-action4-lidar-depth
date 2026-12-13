package com.leobillan.actionvisionlidar

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

data class YoloDetection(
    val label: String,
    val confidence: Float,
    val boxNorm: RectF,
    val distanceMeters: Float
)

class LidarOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var lidarBitmap: Bitmap? = null
    private var detections: List<YoloDetection> = emptyList()

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 5f
        color = Color.parseColor("#00D2FF")
    }
    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.parseColor("#CC17171A")
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 34f
        isFakeBoldText = true
    }

    fun updateFrame(bmp: Bitmap?, dets: List<YoloDetection>) {
        lidarBitmap = bmp
        detections = dets
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val bmp = lidarBitmap
        if (bmp != null) {
            canvas.drawBitmap(bmp, null, Rect(0, 0, width, height), null)
        }
        for (d in detections) {
            val left = d.boxNorm.left * width
            val top = d.boxNorm.top * height
            val right = d.boxNorm.right * width
            val bottom = d.boxNorm.bottom * height
            canvas.drawRoundRect(left, top, right, bottom, 18f, 18f, boxPaint)

            val tag = "${d.label} ${(d.confidence * 100).toInt()}% • ${String.format("%.1fm", d.distanceMeters)}"
            val tw = textPaint.measureText(tag)
            val labelTop = (top - 48f).coerceAtLeast(8f)
            canvas.drawRoundRect(left, labelTop, left + tw + 22f, labelTop + 42f, 12f, 12f, bgPaint)
            canvas.drawText(tag, left + 11f, labelTop + 31f, textPaint)
        }
    }
}
