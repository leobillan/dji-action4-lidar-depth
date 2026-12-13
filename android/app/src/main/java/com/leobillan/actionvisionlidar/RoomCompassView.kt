package com.leobillan.actionvisionlidar

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

class RoomCompassView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private val sectors = BooleanArray(36)
    private var headingDeg = 0f

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.parseColor("#B317171A")
    }
    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 8f
        color = Color.parseColor("#2E2E35")
    }
    private val activePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 8f
        strokeCap = Paint.Cap.BUTT
        color = Color.parseColor("#00D2FF")
    }
    private val needlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f
        strokeCap = Paint.Cap.ROUND
        color = Color.parseColor("#3E91FF")
    }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.WHITE
    }

    fun updateCoverage(visited: BooleanArray, yawDeg: Float) {
        System.arraycopy(visited, 0, sectors, 0, min(visited.size, sectors.size))
        headingDeg = yawDeg
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val cx = width * 0.5f
        val cy = height * 0.5f
        val r = min(cx, cy) - 10f
        if (r <= 4f) return

        canvas.drawCircle(cx, cy, r + 6f, bgPaint)
        canvas.drawCircle(cx, cy, r, ringPaint)

        val rect = RectF(cx - r, cy - r, cx + r, cy + r)
        for (i in 0 until 36) {
            if (sectors[i]) {
                val startAngle = i * 10f - 90f
                canvas.drawArc(rect, startAngle, 9f, false, activePaint)
            }
        }

        val rad = Math.toRadians((headingDeg - 90f).toDouble())
        val nx = cx + (r * 0.78f * cos(rad)).toFloat()
        val ny = cy + (r * 0.78f * sin(rad)).toFloat()
        canvas.drawLine(cx, cy, nx, ny, needlePaint)
        canvas.drawCircle(cx, cy, 4f, dotPaint)
    }
}
