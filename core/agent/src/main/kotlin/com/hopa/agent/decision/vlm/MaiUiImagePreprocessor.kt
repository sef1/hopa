package com.hopa.agent.decision.vlm

import java.util.Base64

/**
 * Downscales screenshots to MAI-UI-2B's vision tile budget before prefill.
 * Platform modules provide `Bitmap` (Android) or `ImageIO` (JVM) implementations.
 */
interface MaiUiImagePreprocessor {
    fun preprocess(imageBytes: ByteArray, config: MaiUiConfig): PreprocessedImage

    companion object {
        fun detectMime(bytes: ByteArray): String = when {
            bytes.size >= 4 &&
                bytes[0] == 0x89.toByte() &&
                bytes[1] == 0x50.toByte() &&
                bytes[2] == 0x4E.toByte() &&
                bytes[3] == 0x47.toByte() -> "image/png"
            bytes.size >= 3 &&
                bytes[0] == 0xFF.toByte() &&
                bytes[1] == 0xD8.toByte() &&
                bytes[2] == 0xFF.toByte() -> "image/jpeg"
            else -> "image/png"
        }

        fun passThrough(bytes: ByteArray, width: Int = 0, height: Int = 0): PreprocessedImage {
            val t0 = System.nanoTime()
            val encoded = Base64.getEncoder().encodeToString(bytes)
            val ms = (System.nanoTime() - t0) / 1_000_000.0
            return PreprocessedImage(
                base64 = encoded,
                mimeType = detectMime(bytes),
                originalWidth = width,
                originalHeight = height,
                scaledWidth = width,
                scaledHeight = height,
                preprocessMs = ms,
            )
        }
    }
}
