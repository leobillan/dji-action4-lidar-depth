package com.leobillan.actionvisionlidar

import android.content.Context
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.max
import kotlin.math.min

class PointCloudGLView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : GLSurfaceView(context, attrs) {

    private val renderer: CloudRenderer
    private var lastX = 0f
    private var lastY = 0f
    private val scaleDetector: ScaleGestureDetector
    private val gestureDetector: GestureDetector

    init {
        setEGLContextClientVersion(3)
        renderer = CloudRenderer()
        setRenderer(renderer)
        renderMode = RENDERMODE_CONTINUOUSLY

        scaleDetector = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                renderer.distance = (renderer.distance / detector.scaleFactor).coerceIn(0.6f, 18f)
                return true
            }
        })

        gestureDetector = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
            override fun onDoubleTap(e: MotionEvent): Boolean {
                resetCamera()
                return true
            }
        })
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        gestureDetector.onTouchEvent(event)
        scaleDetector.onTouchEvent(event)
        if (!scaleDetector.isInProgress) {
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    lastX = event.x
                    lastY = event.y
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = event.x - lastX
                    val dy = event.y - lastY
                    lastX = event.x
                    lastY = event.y
                    renderer.yaw += dx * 0.35f
                    renderer.pitch = (renderer.pitch + dy * 0.35f).coerceIn(-85f, 85f)
                }
            }
        }
        return true
    }

    fun setPointSize(size: Float) {
        renderer.pointSize = size
    }

    fun clearPoints() {
        renderer.clear()
    }

    fun resetCamera() {
        renderer.yaw = 0f
        renderer.pitch = 12f
        renderer.distance = 3.8f
    }

    fun appendFramePoints(newPositions: FloatArray, newColors: FloatArray, count: Int, replaceMode: Boolean) {
        renderer.appendPoints(newPositions, newColors, count, replaceMode)
    }

    fun getPointCount(): Int = renderer.currentCount

    fun exportPlyString(): String = renderer.toPly()

    fun loadPlyString(ply: String): Int = renderer.fromPly(ply)

    private class CloudRenderer : Renderer {
        private val maxPoints = 250_000
        private val posArray = FloatArray(maxPoints * 3)
        private val colArray = FloatArray(maxPoints * 3)
        @Volatile var currentCount = 0
        @Volatile private var writeCursor = 0
        @Volatile private var dirty = true

        @Volatile var yaw = 0f
        @Volatile var pitch = 12f
        @Volatile var distance = 3.8f
        @Volatile var pointSize = 6.0f

        private var program = 0
        private var mvpHandle = 0
        private var sizeHandle = 0
        private var isLineHandle = 0
        private val projMatrix = FloatArray(16)
        private val viewMatrix = FloatArray(16)
        private val mvpMatrix = FloatArray(16)

        private val gridVertCount: Int
        private val gridPosBuffer: FloatBuffer
        private val gridColBuffer: FloatBuffer

        private var posBuffer: FloatBuffer = ByteBuffer.allocateDirect(maxPoints * 3 * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        private var colBuffer: FloatBuffer = ByteBuffer.allocateDirect(maxPoints * 3 * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()

        private val lock = Any()
        private val occupiedVoxels = HashSet<Long>(32768)

        private fun voxelKey(x: Float, y: Float, z: Float): Long {
            val qx = (kotlin.math.round(x * 33f).toLong() + 524288L) and 0xFFFFFL
            val qy = (kotlin.math.round(y * 33f).toLong() + 524288L) and 0xFFFFFL
            val qz = (kotlin.math.round(z * 33f).toLong() + 524288L) and 0xFFFFFL
            return (qx shl 40) or (qy shl 20) or qz
        }

        init {
            val gridPts = ArrayList<Float>()
            val gridCols = ArrayList<Float>()
            val yFloor = -1.2f
            for (i in -5..5) {
                val f = i.toFloat()
                val c = if (i == 0) 0.35f else 0.16f
                // Line along Z
                gridPts.addAll(listOf(f, yFloor, -5f, f, yFloor, 5f))
                gridCols.addAll(listOf(c, c + 0.06f, c + 0.14f, c, c + 0.06f, c + 0.14f))
                // Line along X
                gridPts.addAll(listOf(-5f, yFloor, f, 5f, yFloor, f))
                gridCols.addAll(listOf(c, c + 0.06f, c + 0.14f, c, c + 0.06f, c + 0.14f))
            }
            gridVertCount = gridPts.size / 3
            gridPosBuffer = ByteBuffer.allocateDirect(gridPts.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
                put(gridPts.toFloatArray()); position(0)
            }
            gridColBuffer = ByteBuffer.allocateDirect(gridCols.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
                put(gridCols.toFloatArray()); position(0)
            }
            seedDemoCloud()
        }

        private fun seedDemoCloud() {
            synchronized(lock) {
                var idx = 0
                for (i in 0 until 3600) {
                    val angle = (i % 120) * (Math.PI * 2.0 / 120.0)
                    val row = (i / 120) / 30.0 - 0.5
                    val r = 2.0 + 0.3 * kotlin.math.sin(angle * 4.0)
                    posArray[idx] = (r * kotlin.math.cos(angle)).toFloat()
                    posArray[idx + 1] = (row * 1.8).toFloat()
                    posArray[idx + 2] = (r * kotlin.math.sin(angle)).toFloat()
                    val v = (0.4f + 0.6f * ((row + 0.5).toFloat()))
                    colArray[idx] = 0.2f * v
                    colArray[idx + 1] = 0.8f * v
                    colArray[idx + 2] = 1.0f
                    idx += 3
                }
                currentCount = 3600
                writeCursor = 3600
                dirty = true
            }
        }

        fun clear() {
            synchronized(lock) {
                currentCount = 0
                writeCursor = 0
                occupiedVoxels.clear()
                dirty = true
            }
        }

        fun appendPoints(newPos: FloatArray, newCol: FloatArray, count: Int, replaceMode: Boolean) {
            synchronized(lock) {
                if (replaceMode) {
                    occupiedVoxels.clear()
                    val n = min(count, maxPoints)
                    System.arraycopy(newPos, 0, posArray, 0, n * 3)
                    System.arraycopy(newCol, 0, colArray, 0, n * 3)
                    currentCount = n
                    writeCursor = n
                } else {
                    for (i in 0 until count) {
                        val src = i * 3
                        val px = newPos[src]
                        val py = newPos[src + 1]
                        val pz = newPos[src + 2]
                        val key = voxelKey(px, py, pz)
                        if (!occupiedVoxels.add(key)) continue

                        val dst = writeCursor * 3
                        posArray[dst] = px
                        posArray[dst + 1] = py
                        posArray[dst + 2] = pz
                        colArray[dst] = newCol[src]
                        colArray[dst + 1] = newCol[src + 1]
                        colArray[dst + 2] = newCol[src + 2]
                        writeCursor = (writeCursor + 1) % maxPoints
                        if (currentCount < maxPoints) currentCount++
                    }
                }
                dirty = true
            }
        }

        fun fromPly(ply: String): Int {
            synchronized(lock) {
                val lines = ply.lines()
                val headerEnd = lines.indexOfFirst { it.trim() == "end_header" }
                if (headerEnd < 0) return 0
                currentCount = 0
                writeCursor = 0
                occupiedVoxels.clear()
                for (i in (headerEnd + 1) until lines.size) {
                    val parts = lines[i].trim().split(" ")
                    if (parts.size >= 6 && currentCount < maxPoints) {
                        val dst = writeCursor * 3
                        posArray[dst] = parts[0].toFloatOrNull() ?: continue
                        posArray[dst + 1] = parts[1].toFloatOrNull() ?: continue
                        posArray[dst + 2] = parts[2].toFloatOrNull() ?: continue
                        colArray[dst] = (parts[3].toIntOrNull() ?: 255) / 255f
                        colArray[dst + 1] = (parts[4].toIntOrNull() ?: 255) / 255f
                        colArray[dst + 2] = (parts[5].toIntOrNull() ?: 255) / 255f
                        writeCursor++
                        currentCount++
                    }
                }
                dirty = true
                return currentCount
            }
        }

        fun toPly(): String {
            synchronized(lock) {
                val sb = StringBuilder()
                sb.append("ply\nformat ascii 1.0\n")
                sb.append("element vertex $currentCount\n")
                sb.append("property float x\nproperty float y\nproperty float z\n")
                sb.append("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
                for (i in 0 until currentCount) {
                    val j = i * 3
                    val r = (colArray[j].coerceIn(0f, 1f) * 255).toInt()
                    val g = (colArray[j + 1].coerceIn(0f, 1f) * 255).toInt()
                    val b = (colArray[j + 2].coerceIn(0f, 1f) * 255).toInt()
                    sb.append("${posArray[j]} ${posArray[j + 1]} ${posArray[j + 2]} $r $g $b\n")
                }
                return sb.toString()
            }
        }

        override fun onSurfaceCreated(unused: GL10?, config: EGLConfig?) {
            GLES30.glClearColor(0.02f, 0.025f, 0.04f, 1f)
            GLES30.glEnable(GLES30.GL_DEPTH_TEST)

            val vs = """
                #version 300 es
                uniform mat4 uMVP;
                uniform float uPointSize;
                layout(location = 0) in vec3 aPos;
                layout(location = 1) in vec3 aCol;
                out vec3 vCol;
                void main() {
                    gl_Position = uMVP * vec4(aPos, 1.0);
                    gl_PointSize = max(1.5, uPointSize * (2.8 / max(0.4, gl_Position.w)));
                    vCol = aCol;
                }
            """.trimIndent()

            val fs = """
                #version 300 es
                precision mediump float;
                uniform float uIsLine;
                in vec3 vCol;
                out vec4 fragColor;
                void main() {
                    if (uIsLine < 0.5) {
                        vec2 c = gl_PointCoord - vec2(0.5);
                        if (dot(c, c) > 0.25) discard;
                    }
                    fragColor = vec4(vCol, 1.0);
                }
            """.trimIndent()

            val vShader = GLES30.glCreateShader(GLES30.GL_VERTEX_SHADER).also {
                GLES30.glShaderSource(it, vs); GLES30.glCompileShader(it)
            }
            val fShader = GLES30.glCreateShader(GLES30.GL_FRAGMENT_SHADER).also {
                GLES30.glShaderSource(it, fs); GLES30.glCompileShader(it)
            }
            program = GLES30.glCreateProgram().also {
                GLES30.glAttachShader(it, vShader)
                GLES30.glAttachShader(it, fShader)
                GLES30.glLinkProgram(it)
            }
            mvpHandle = GLES30.glGetUniformLocation(program, "uMVP")
            sizeHandle = GLES30.glGetUniformLocation(program, "uPointSize")
            isLineHandle = GLES30.glGetUniformLocation(program, "uIsLine")
        }

        override fun onSurfaceChanged(unused: GL10?, width: Int, height: Int) {
            GLES30.glViewport(0, 0, width, height)
            val aspect = width.toFloat() / max(1, height)
            Matrix.perspectiveM(projMatrix, 0, 58f, aspect, 0.1f, 60f)
        }

        override fun onDrawFrame(unused: GL10?) {
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
            val count: Int
            synchronized(lock) {
                count = currentCount
                if (dirty && count > 0) {
                    posBuffer.position(0)
                    posBuffer.put(posArray, 0, count * 3)
                    posBuffer.position(0)

                    colBuffer.position(0)
                    colBuffer.put(colArray, 0, count * 3)
                    colBuffer.position(0)
                    dirty = false
                }
            }
            if (count == 0) return

            Matrix.setIdentityM(viewMatrix, 0)
            Matrix.translateM(viewMatrix, 0, 0f, 0f, -distance)
            Matrix.rotateM(viewMatrix, 0, pitch, 1f, 0f, 0f)
            Matrix.rotateM(viewMatrix, 0, yaw, 0f, 1f, 0f)
            Matrix.multiplyMM(mvpMatrix, 0, projMatrix, 0, viewMatrix, 0)

            GLES30.glUseProgram(program)
            GLES30.glUniformMatrix4fv(mvpHandle, 1, false, mvpMatrix, 0)
            GLES30.glUniform1f(sizeHandle, pointSize)

            // Draw 1m x 1m LiDAR floor reference grid
            GLES30.glUniform1f(isLineHandle, 1f)
            GLES30.glEnableVertexAttribArray(0)
            GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, 12, gridPosBuffer)
            GLES30.glEnableVertexAttribArray(1)
            GLES30.glVertexAttribPointer(1, 3, GLES30.GL_FLOAT, false, 12, gridColBuffer)
            GLES30.glDrawArrays(GLES30.GL_LINES, 0, gridVertCount)

            // Draw 3D point cloud
            GLES30.glUniform1f(isLineHandle, 0f)
            GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, 12, posBuffer)
            GLES30.glVertexAttribPointer(1, 3, GLES30.GL_FLOAT, false, 12, colBuffer)
            GLES30.glDrawArrays(GLES30.GL_POINTS, 0, count)

            GLES30.glDisableVertexAttribArray(0)
            GLES30.glDisableVertexAttribArray(1)
        }
    }
}
