package com.leobillan.actionvisionlidar

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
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
    private var cloudTags: List<CloudPriceTag> = emptyList()
    private var centerDistMeters: Float = 0f
    var onPriceTagTapped: ((CloudPriceTag) -> Unit)? = null

    private val hitRects = ArrayList<Pair<RectF, CloudPriceTag>>()

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 5f
        color = Color.parseColor("#00C6FF")
    }
    private val priceRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 5.5f
        color = Color.parseColor("#0381FE")
    }
    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.parseColor("#E617171A")
    }
    private val priceFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.parseColor("#EE2575FC")
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 32f
        isFakeBoldText = true
    }

    fun updateFrame(bmp: Bitmap?, dets: List<YoloDetection>, centerMeters: Float) {
        lidarBitmap = bmp
        detections = dets
        centerDistMeters = centerMeters
        postInvalidate()
    }

    fun updateCloudTags(tags: List<CloudPriceTag>) {
        cloudTags = tags
        postInvalidate()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.actionMasked == MotionEvent.ACTION_UP) {
            for ((rect, tag) in hitRects) {
                if (rect.contains(event.x, event.y)) {
                    onPriceTagTapped?.invoke(tag)
                    return true
                }
            }
        }
        return cloudTags.isNotEmpty()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val bmp = lidarBitmap
        if (bmp != null) {
            canvas.drawBitmap(bmp, null, Rect(0, 0, width, height), null)
        }
        if (width > 0 && height > 0 && centerDistMeters > 0f) {
            val cx = width * 0.5f
            val cy = height * 0.5f
            canvas.drawLine(cx - 18f, cy, cx + 18f, cy, boxPaint)
            canvas.drawLine(cx, cy - 18f, cx, cy + 18f, boxPaint)
            val distTxt = String.format("%.2fm", centerDistMeters)
            val tw = textPaint.measureText(distTxt)
            canvas.drawRoundRect(cx - tw * 0.5f - 12f, cy + 24f, cx + tw * 0.5f + 12f, cy + 64f, 14f, 14f, bgPaint)
            canvas.drawText(distTxt, cx - tw * 0.5f, cy + 54f, textPaint)
        }

        for (d in detections) {
            val left = d.boxNorm.left * width
            val top = d.boxNorm.top * height
            val right = d.boxNorm.right * width
            val bottom = d.boxNorm.bottom * height
            canvas.drawRoundRect(left, top, right, bottom, 20f, 20f, boxPaint)

            val tag = "${d.label} • ${String.format("%.1fm", d.distanceMeters)}"
            val tw = textPaint.measureText(tag)
            val labelTop = (top - 48f).coerceAtLeast(8f)
            canvas.drawRoundRect(left, labelTop, left + tw + 24f, labelTop + 42f, 21f, 21f, bgPaint)
            canvas.drawText(tag, left + 12f, labelTop + 31f, textPaint)
        }

        // Draw Cloud AI Circled Price Tags
        hitRects.clear()
        for (tag in cloudTags) {
            val left = tag.boxNorm.left * width
            val top = tag.boxNorm.top * height
            val right = tag.boxNorm.right * width
            val bottom = tag.boxNorm.bottom * height
            canvas.drawRoundRect(left, top, right, bottom, 26f, 26f, priceRingPaint)

            val pillText = "✦ ${tag.name} • ${tag.priceText}"
            val tw = textPaint.measureText(pillText)
            val px = ((left + right) * 0.5f - tw * 0.5f - 18f).coerceIn(10f, (width - tw - 46f).coerceAtLeast(10f))
            val py = (top - 56f).coerceAtLeast(12f)
            val pillRect = RectF(px, py, px + tw + 36f, py + 48f)
            canvas.drawRoundRect(pillRect, 24f, 24f, priceFillPaint)
            canvas.drawRoundRect(pillRect, 24f, 24f, boxPaint)
            canvas.drawText(pillText, px + 18f, py + 34f, textPaint)
            hitRects.add(Pair(pillRect, tag))
        }
    }
}
