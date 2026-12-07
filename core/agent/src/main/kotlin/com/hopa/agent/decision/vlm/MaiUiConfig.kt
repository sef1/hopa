package com.hopa.agent.decision.vlm

/**
 * Typed configuration for the 4-bit quantized MAI-UI-2B fallback VLM and
 * primary scorer routing thresholds. All fields can be populated from
 * environment variables, Java system properties, a `.properties` file, or
 * Android settings.
 */
data class MaiUiConfig(
    val llmGgufPath: String = "",
    val mmprojGgufPath: String = "",
    val modelName: String = "MAI-UI-2B",
    val quantization: String = "Q4_K_M",
    val threads: Int = 4,
    val contextSize: Int = 4096,
    val gpuLayers: Int = 0,
    val temperature: Float = 0.0f,
    val topP: Float = 0.8f,
    val topK: Int = 20,
    val maxTokens: Int = 384,
    val preload: Boolean = false,
    val maxHistoryImages: Int = 2,
    val maxImagePixels: Int = DEFAULT_MAX_IMAGE_PIXELS,
    val minImagePixels: Int = DEFAULT_MIN_IMAGE_PIXELS,
    val patchAlign: Int = 32,
    val primaryConfidenceThreshold: Double = 0.30,
    val primaryMinMargin: Double = 0.10,
    val fallbackOnPrimaryAppFailure: Boolean = true,
    val fallbackOnUnresolvedAction: Boolean = true,
    val fallbackOnMultiStepUi: Boolean = true,
    val primaryMaxStepForSingleShot: Int = 3,
    val maxSteps: Int = 15,
    val loopRepeatThreshold: Int = 3,
    val redactTelemetryText: Boolean = false,
    val redactTypedPayloads: Boolean = true,
) {
    val clampedHistoryImages: Int
        get() = maxHistoryImages.coerceIn(1, 3)

    fun isConfigured(): Boolean = llmGgufPath.isNotBlank() && mmprojGgufPath.isNotBlank()

    fun validateMmprojPrecision(): String? {
        val lower = mmprojGgufPath.lowercase()
        if (lower.isBlank()) return "mmproj_gguf_path is blank"
        val bad4Bit = listOf("q4_0", "q4_1", "q4_k", "iq4_", "q2_k", "q3_k")
        if (bad4Bit.any { lower.contains(it) }) {
            return "mmproj must use F16 or Q8_0 (not 4-bit quantization): $mmprojGgufPath"
        }
        return null
    }

    companion object {
        const val DEFAULT_MIN_IMAGE_PIXELS = 256 * 32 * 32
        const val DEFAULT_MAX_IMAGE_PIXELS = 768 * 32 * 32

        fun fromEnvAndProperties(
            props: Map<String, String> = emptyMap(),
            env: Map<String, String> = System.getenv(),
        ): MaiUiConfig {
            fun get(propKey: String, envKey: String): String? = props[propKey]?.takeIf { it.isNotBlank() }
                ?: System.getProperty(propKey)?.takeIf { it.isNotBlank() }
                ?: env[envKey]?.takeIf { it.isNotBlank() }

            val defaults = MaiUiConfig()
            return defaults.copy(
                llmGgufPath = get("hopa.maiui.llm_gguf_path", "HOPA_MAI_UI_LLM_GGUF") ?: defaults.llmGgufPath,
                mmprojGgufPath = get("hopa.maiui.mmproj_gguf_path", "HOPA_MAI_UI_MMPROJ_GGUF")
                    ?: defaults.mmprojGgufPath,
                modelName = get("hopa.maiui.model_name", "HOPA_MAI_UI_MODEL_NAME") ?: defaults.modelName,
                quantization = get("hopa.maiui.quantization", "HOPA_MAI_UI_QUANTIZATION")
                    ?: defaults.quantization,
                threads = get("hopa.maiui.threads", "HOPA_MAI_UI_THREADS")?.toIntOrNull() ?: defaults.threads,
                contextSize = get("hopa.maiui.context_size", "HOPA_MAI_UI_CTX")?.toIntOrNull()
                    ?: defaults.contextSize,
                gpuLayers = get("hopa.maiui.gpu_layers", "HOPA_MAI_UI_GPU_LAYERS")?.toIntOrNull()
                    ?: defaults.gpuLayers,
                temperature = get("hopa.maiui.temperature", "HOPA_MAI_UI_TEMPERATURE")?.toFloatOrNull()
                    ?: defaults.temperature,
                topP = get("hopa.maiui.top_p", "HOPA_MAI_UI_TOP_P")?.toFloatOrNull() ?: defaults.topP,
                topK = get("hopa.maiui.top_k", "HOPA_MAI_UI_TOP_K")?.toIntOrNull() ?: defaults.topK,
                maxTokens = get("hopa.maiui.max_tokens", "HOPA_MAI_UI_MAX_TOKENS")?.toIntOrNull()
                    ?: defaults.maxTokens,
                preload = get("hopa.maiui.preload", "HOPA_MAI_UI_PRELOAD")?.toBooleanStrictOrNull()
                    ?: defaults.preload,
                maxHistoryImages = get("hopa.maiui.max_history_images", "HOPA_MAI_UI_HISTORY_IMAGES")
                    ?.toIntOrNull()?.coerceIn(1, 3) ?: defaults.maxHistoryImages,
                maxImagePixels = get("hopa.maiui.max_image_pixels", "HOPA_MAI_UI_MAX_PIXELS")?.toIntOrNull()
                    ?: defaults.maxImagePixels,
                primaryConfidenceThreshold = get("hopa.maiui.confidence_threshold", "HOPA_MAI_UI_CONFIDENCE_THRESHOLD")
                    ?.toDoubleOrNull() ?: defaults.primaryConfidenceThreshold,
                primaryMinMargin = get("hopa.maiui.min_margin", "HOPA_MAI_UI_MIN_MARGIN")?.toDoubleOrNull()
                    ?: defaults.primaryMinMargin,
                maxSteps = get("hopa.maiui.max_steps", "HOPA_MAI_UI_MAX_STEPS")?.toIntOrNull()
                    ?: defaults.maxSteps,
                redactTelemetryText = get("hopa.maiui.redact_logs", "HOPA_MAI_UI_REDACT_LOGS")
                    ?.toBooleanStrictOrNull() ?: defaults.redactTelemetryText,
            )
        }
    }
}
