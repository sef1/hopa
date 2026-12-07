package com.hopa.engine.llama

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import com.hopa.agent.decision.vlm.MaiUiConfig
import com.hopa.agent.decision.vlm.MaiUiImagePreprocessor
import com.hopa.agent.decision.vlm.PreprocessedImage
import com.hopa.agent.decision.vlm.TileBudgetScaler
import java.io.ByteArrayOutputStream
import java.util.Base64

/**
 * Android [Bitmap]-backed image downscaler targeting MAI-UI-2B's Qwen3-VL
 * tile budget before vision prefill.
 */
class AndroidImagePreprocessor : MaiUiImagePreprocessor {
    override fun preprocess(imageBytes: ByteArray, config: MaiUiConfig): PreprocessedImage {
        val t0 = SystemClock.elapsedRealtimeNanos()
        val decoded = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
            ?: return MaiUiImagePreprocessor.passThrough(imageBytes)
        val origW = decoded.width
        val origH = decoded.height
        val (targetW, targetH) = TileBudgetScaler.targetSize(
            width = origW,
            height = origH,
            minPixels = config.minImagePixels,
            maxPixels = config.maxImagePixels,
            patchAlign = config.patchAlign,
        )
        val scaled = if (targetW == origW && targetH == origH) {
            decoded
        } else {
            Bitmap.createScaledBitmap(decoded, targetW, targetH, true).also {
                decoded.recycle()
            }
        }
        val out = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, 88, out)
        scaled.recycle()
        val bytes = out.toByteArray()
        val ms = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
        return PreprocessedImage(
            base64 = Base64.getEncoder().encodeToString(bytes),
            mimeType = "image/jpeg",
            originalWidth = origW,
            originalHeight = origH,
            scaledWidth = targetW,
            scaledHeight = targetH,
            preprocessMs = ms,
        )
    }
}
