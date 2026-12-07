package com.hopa.agent.decision.vlm

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Computes Qwen3-VL / MAI-UI-2B tile-budget target dimensions aligned to the
 * vision encoder patch-merge grid (`patch_size * spatial_merge_size = 32`).
 */
object TileBudgetScaler {
    fun targetSize(
        width: Int,
        height: Int,
        minPixels: Int = MaiUiConfig.DEFAULT_MIN_IMAGE_PIXELS,
        maxPixels: Int = MaiUiConfig.DEFAULT_MAX_IMAGE_PIXELS,
        patchAlign: Int = 32,
    ): Pair<Int, Int> {
        require(width > 0 && height > 0) { "image dimensions must be positive ($width x $height)" }
        val align = patchAlign.coerceAtLeast(1)
        val total = width.toLong() * height.toLong()

        var scaledW = width.toDouble()
        var scaledH = height.toDouble()
        if (total > maxPixels.toLong() && maxPixels > 0) {
            val scale = sqrt(maxPixels.toDouble() / total.toDouble())
            scaledW *= scale
            scaledH *= scale
        } else if (total < minPixels.toLong() && minPixels > 0) {
            val scale = sqrt(minPixels.toDouble() / total.toDouble())
            scaledW *= scale
            scaledH *= scale
        }

        var outW = max(align, (scaledW / align).roundToInt() * align)
        var outH = max(align, (scaledH / align).roundToInt() * align)

        // Ensure rounding up to patch grid didn't overshoot maxPixels.
        while (outW.toLong() * outH.toLong() > maxPixels.toLong() && (outW > align || outH > align)) {
            if (outW >= outH && outW > align) {
                outW = max(align, floor((outW - align).toDouble() / align).toInt() * align)
            } else if (outH > align) {
                outH = max(align, floor((outH - align).toDouble() / align).toInt() * align)
            } else {
                break
            }
        }
        // Ensure rounding down didn't undershoot minPixels when avoidable.
        if (outW.toLong() * outH.toLong() < minPixels.toLong() && maxPixels >= minPixels) {
            val bump = ceil(sqrt(minPixels.toDouble() / (outW.toDouble() * outH.toDouble())))
            val candW = ((outW * bump) / align).roundToInt() * align
            val candH = ((outH * bump) / align).roundToInt() * align
            if (candW.toLong() * candH.toLong() <= maxPixels.toLong()) {
                outW = max(align, candW)
                outH = max(align, candH)
            }
        }
        return outW to outH
    }
}
