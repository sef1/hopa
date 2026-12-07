package com.hopa.agent.decision.vlm

/**
 * Maps MAI-UI-2B normalized `[0, 999]` coordinates onto real display pixels,
 * accounting for display resolution, rotation, and optional system bar insets.
 */
object CoordinateMapper {
    const val SCALE_MAX = 999
    const val SCALE_SPAN = 1000.0

    fun toPixels(point: NormalizedPoint, geometry: DisplayGeometry): PixelPoint {
        require(geometry.width > 0 && geometry.height > 0) {
            "display dimensions must be positive (${geometry.width}x${geometry.height})"
        }
        val nx = point.x.coerceIn(0, SCALE_MAX) / SCALE_MAX.toDouble()
        val ny = point.y.coerceIn(0, SCALE_MAX) / SCALE_MAX.toDouble()

        val normRotation = ((geometry.rotationDegrees % 360) + 360) % 360
        // Screenshots captured in upright orientation already match logical
        // width/height; if physical dimensions are unrotated while display is
        // rotated 90/270, swap effective span first.
        val (logicalW, logicalH) = if (normRotation == 90 || normRotation == 270) {
            if (geometry.width < geometry.height) {
                geometry.height to geometry.width
            } else {
                geometry.width to geometry.height
            }
        } else {
            geometry.width to geometry.height
        }

        val (minX, maxX, minY, maxY) = if (geometry.mapWithinInsets) {
            val left = geometry.insets.left.coerceIn(0, logicalW - 1)
            val right = (logicalW - geometry.insets.right).coerceIn(left + 1, logicalW)
            val top = geometry.insets.top.coerceIn(0, logicalH - 1)
            val bottom = (logicalH - geometry.insets.bottom).coerceIn(top + 1, logicalH)
            intArrayOf(left, right - 1, top, bottom - 1)
        } else {
            intArrayOf(0, logicalW - 1, 0, logicalH - 1)
        }

        val px = (minX + nx * (maxX - minX)).toInt().coerceIn(0, logicalW - 1)
        val py = (minY + ny * (maxY - minY)).toInt().coerceIn(0, logicalH - 1)
        return PixelPoint(x = px, y = py)
    }

    private operator fun IntArray.component1(): Int = this[0]
    private operator fun IntArray.component2(): Int = this[1]
    private operator fun IntArray.component3(): Int = this[2]
    private operator fun IntArray.component4(): Int = this[3]
}
