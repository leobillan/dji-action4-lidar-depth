package com.leobillan.actionvisionlidar

import android.graphics.Color
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

enum class LidarEffect(val title: String) {
    CRISP_BW("Crisp B&W LiDAR"),
    BW_LASER("B&W Laser Scan"),
    BW_EDGES("B&W Edge Points"),
    BW_INVERT("B&W Inverted"),
    VELODYNE_64("Velodyne 64-Beam"),
    OUSTER_OS1("Ouster OS1 Grid"),
    LIVOX_ROSETTE("Livox Rosette"),
    HESAI_ELEV("Hesai Elevation"),
    WAYMO_3D("Waymo 3D Cloud"),
    SLAM_FEATURES("SLAM Feature Map"),
    TOPO_CONTOUR("Topo Contours"),
    SURFACE_NORMALS("Surface Normals"),
    VOXEL_GRID("Voxel Occupancy"),
    RANGE_RINGS("Range Rings"),
    INTENSITY_REF("Reflectance"),
    THERMAL_DEPTH("Thermal Depth"),
    TURBO_JET("Turbo Depth"),
    PLASMA_SCAN("Plasma Scan"),
    CYBER_CYAN("Cyber Cyan"),
    MATRIX_GREEN("Matrix LiDAR"),
    AMBER_RADAR("Amber Radar"),
    VIOLET_PULSE("Violet Pulse"),
    TRUE_RGB("TrueColor 3D"),
    IR_NIGHT("IR Night Vision"),
    SONAR_WAVE("Sonar Sweep"),
    WIRE_MESH("Wireframe Dots"),
    SPARSE_SLAM("Sparse Keypoints"),
    DENSE_CLOUD("Dense Cloud"),
    FLOOR_PLANE("Floor Plane"),
    OBSTACLE_WARN("Obstacle Alert"),
    NIGHT_RTH("Nighttime RTH"),
    AUTONOMY_NAV("Autonomy Nav");

    fun colorFor(depth01: Float, r: Float, g: Float, b: Float, x: Int, y: Int, w: Int, h: Int): FloatArray {
        val d = depth01.coerceIn(0f, 1f)
        return when (this) {
            CRISP_BW, DENSE_CLOUD -> {
                val v = min(1f, d * 1.15f)
                floatArrayOf(v, v, v)
            }
            BW_LASER -> {
                val beam = if (y % 3 == 0) 1f else 0.12f
                floatArrayOf(d * beam, d * beam, d * beam)
            }
            BW_EDGES -> {
                val v = if (d > 0.45f) 1f else 0.15f
                floatArrayOf(v, v, v)
            }
            BW_INVERT -> {
                val v = 1f - d
                floatArrayOf(v, v, v)
            }
            VELODYNE_64 -> {
                val beam = if (y % 3 == 0) 1f else 0.18f
                floatArrayOf(0.05f * beam, (0.35f + 0.65f * d) * beam, 1f * beam)
            }
            OUSTER_OS1 -> {
                val gLine = if (x % 6 == 0 || y % 4 == 0) 1f else 0.3f
                floatArrayOf(0f, (0.5f + 0.5f * d) * gLine, 0.9f * gLine)
            }
            LIVOX_ROSETTE -> {
                val dx = x - w * 0.5f
                val dy = y - h * 0.5f
                val ring = if (abs(sin(hypot(dx, dy) * 0.35f)) > 0.3f) 1f else 0.22f
                floatArrayOf(0.15f * ring, 0.95f * d * ring, 0.78f * ring)
            }
            HESAI_ELEV -> floatArrayOf(d, 0.2f + 0.8f * (1f - abs(d - 0.5f) * 2f), 1f - d)
            WAYMO_3D -> floatArrayOf(0.2f + 0.8f * d, 0.75f, 1f - 0.5f * d)
            SLAM_FEATURES -> {
                val k = if ((x * 7 + y * 13) % 11 == 0) 1f else 0.2f
                floatArrayOf(0.1f * k, 1f * k, 0.45f * k)
            }
            TOPO_CONTOUR -> {
                val band = if (abs((d * 14f) % 1f - 0.5f) < 0.18f) 1f else 0.15f
                floatArrayOf(0.1f * band, (0.65f + 0.35f * d) * band, 1f * band)
            }
            SURFACE_NORMALS -> floatArrayOf(0.3f + 0.7f * (x.toFloat() / max(1, w)), 0.3f + 0.7f * (y.toFloat() / max(1, h)), 0.5f + 0.5f * d)
            VOXEL_GRID -> {
                val q = (d * 6f).toInt() / 6f
                floatArrayOf(0.2f + 0.8f * q, 0.6f, 1f - 0.6f * q)
            }
            RANGE_RINGS -> {
                val ring = if (abs((d * 10f) % 1f) < 0.22f) 1f else 0.25f
                floatArrayOf(0f, 0.9f * ring, 1f * ring)
            }
            INTENSITY_REF -> {
                val lum = 0.299f * r + 0.587f * g + 0.114f * b
                val v = min(1f, lum * 0.6f + d * 0.6f)
                floatArrayOf(v, v, v)
            }
            THERMAL_DEPTH, TURBO_JET -> {
                val rr = min(1f, max(0f, 1.5f - abs(d * 4f - 3f)))
                val gg = min(1f, max(0f, 1.5f - abs(d * 4f - 2f)))
                val bb = min(1f, max(0f, 1.5f - abs(d * 4f - 1f)))
                floatArrayOf(rr, gg, bb)
            }
            PLASMA_SCAN -> floatArrayOf(0.2f + 0.8f * d, 0.15f + 0.55f * d * d, 0.9f - 0.6f * d)
            CYBER_CYAN -> floatArrayOf(0f, 0.85f * d, 1f * (0.3f + 0.7f * d))
            MATRIX_GREEN -> floatArrayOf(0.05f, 0.3f + 0.7f * d, 0.12f)
            AMBER_RADAR -> floatArrayOf(1f * d, 0.62f * d, 0.05f)
            VIOLET_PULSE -> floatArrayOf(0.55f * d + 0.15f, 0.25f * d, 1f * (0.4f + 0.6f * d))
            TRUE_RGB -> floatArrayOf(r, g, b)
            IR_NIGHT -> floatArrayOf(0.15f, 0.35f + 0.65f * d, 0.2f)
            SONAR_WAVE -> {
                val s = if (d > 0.3f) 1f else 0.25f
                floatArrayOf(0f, 0.65f * s * d, 1f * s)
            }
            WIRE_MESH -> {
                val m = if (x % 4 == 0 || y % 4 == 0) 1f else 0.12f
                floatArrayOf(0.7f * m, 0.9f * m, 1f * m)
            }
            SPARSE_SLAM -> {
                val p = if ((x + y) % 5 == 0) 1f else 0.1f
                floatArrayOf(1f * p, 0.85f * p, 0.2f * p)
            }
            FLOOR_PLANE -> {
                if (y > h * 0.65f) floatArrayOf(0.1f, 0.9f, 0.4f) else floatArrayOf(0.3f * d, 0.5f * d, 0.8f * d)
            }
            OBSTACLE_WARN -> {
                if (d > 0.68f) floatArrayOf(1f, 0.2f, 0.2f) else floatArrayOf(0.2f * d, 0.7f * d, 0.9f * d)
            }
            NIGHT_RTH -> floatArrayOf(0.1f, 0.95f * d, 0.45f)
            AUTONOMY_NAV -> floatArrayOf(0.15f + 0.85f * (1f - d), 0.9f * d, 0.5f)
        }
    }

    fun toArgb(depth01: Float, r: Float, g: Float, b: Float, x: Int, y: Int, w: Int, h: Int): Int {
        val c = colorFor(depth01, r, g, b, x, y, w, h)
        return Color.rgb(
            (c[0].coerceIn(0f, 1f) * 255).toInt(),
            (c[1].coerceIn(0f, 1f) * 255).toInt(),
            (c[2].coerceIn(0f, 1f) * 255).toInt()
        )
    }
}
