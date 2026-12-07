package com.hopa.contracts.telemetry

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

enum class ModelRole(val wire: String) {
    PRIMARY_SCORER("primary_scorer"),
    FALLBACK_VLM("fallback_vlm"),
    LOCAL_LLM("local_llm"),
    CLOUD_LLM("cloud_llm"),
}

@Serializable
data class ModelRuntimeMetrics(
    @SerialName("image_preprocess_ms") val imagePreprocessMs: Double? = null,
    @SerialName("prefill_ms") val prefillMs: Double? = null,
    @SerialName("decode_ms") val decodeMs: Double? = null,
    @SerialName("prompt_tokens") val promptTokens: Int? = null,
    @SerialName("generated_tokens") val generatedTokens: Int? = null,
    @SerialName("tokens_per_sec") val tokensPerSec: Double? = null,
)

@Serializable
data class ModelCallRecord(
    val timestamp: String,
    @SerialName("request_id") val requestId: String,
    @SerialName("step_index") val stepIndex: Int,
    @SerialName("model_name") val modelName: String,
    @SerialName("model_role") val modelRole: String,
    val quantization: String,
    @SerialName("total_runtime_ms") val totalRuntimeMs: Double,
    @SerialName("image_preprocess_ms") val imagePreprocessMs: Double? = null,
    @SerialName("prefill_ms") val prefillMs: Double? = null,
    @SerialName("decode_ms") val decodeMs: Double? = null,
    @SerialName("prompt_tokens") val promptTokens: Int? = null,
    @SerialName("generated_tokens") val generatedTokens: Int? = null,
    @SerialName("tokens_per_sec") val tokensPerSec: Double? = null,
    @SerialName("fallback_triggered") val fallbackTriggered: Boolean = false,
    @SerialName("fallback_reason") val fallbackReason: String? = null,
    @SerialName("model_response") val modelResponse: String,
)

data class ModelTelemetryContext(
    val requestId: String = "untracked",
    val stepIndex: Int = 0,
    val fallbackTriggered: Boolean = false,
    val fallbackReason: String? = null,
)

fun interface MonotonicClock {
    fun elapsedNanos(): Long
}

interface ModelTelemetrySink {
    fun record(entry: ModelCallRecord)
}
