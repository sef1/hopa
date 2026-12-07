package com.hopa.runlog.telemetry

import com.hopa.contracts.model.ModelPort
import com.hopa.contracts.model.ModelReply
import com.hopa.contracts.model.ModelRequest
import com.hopa.contracts.model.ModelWithGrammar
import com.hopa.contracts.telemetry.ModelRole
import com.hopa.contracts.telemetry.ModelRuntimeMetrics
import com.hopa.contracts.telemetry.ModelTelemetryContext

/**
 * Telemetry wrapper around any [ModelPort] or [ModelWithGrammar] (`MAI-UI-2B`,
 * local Llama GGUF, or cloud OpenAI-compatible client).
 */
class TimedModelPort(
    private val delegate: ModelPort,
    private val timer: ModelCallTimer,
    private val modelNameProvider: () -> String,
    private val modelRole: ModelRole,
    private val quantizationProvider: () -> String,
    private val contextProvider: () -> ModelTelemetryContext = {
        ModelTelemetryScope.current() ?: ModelTelemetryContext()
    },
) : ModelWithGrammar {

    override suspend fun complete(request: ModelRequest): ModelReply = completeWithTiming(request, grammar = null)

    override suspend fun complete(request: ModelRequest, grammar: String): ModelReply =
        completeWithTiming(request, grammar = grammar)

    private suspend fun completeWithTiming(request: ModelRequest, grammar: String?): ModelReply {
        val context = contextProvider()
        return timer.measureSuspend(
            modelName = modelNameProvider(),
            modelRole = modelRole,
            quantization = quantizationProvider(),
            context = context,
            extractMetrics = { reply -> metricsOf(request, reply) },
            extractResponse = { reply -> reply.text },
        ) {
            if (grammar != null && delegate is ModelWithGrammar) {
                delegate.complete(request, grammar)
            } else {
                delegate.complete(request)
            }
        }.value
    }

    private fun metricsOf(request: ModelRequest, reply: ModelReply): ModelRuntimeMetrics? {
        val existing = reply.telemetry
        val preprocessMs = existing?.imagePreprocessMs ?: request.preprocessMs
        if (existing != null) {
            return if (preprocessMs != null && existing.imagePreprocessMs == null) {
                existing.copy(imagePreprocessMs = preprocessMs)
            } else {
                existing
            }
        }
        val hasTokens = reply.usage.totalTokens > 0 ||
            reply.usage.promptTokens > 0 ||
            reply.usage.completionTokens > 0
        if (!hasTokens && preprocessMs == null) {
            return null
        }
        return ModelRuntimeMetrics(
            imagePreprocessMs = preprocessMs,
            promptTokens = reply.usage.promptTokens.takeIf { it > 0 },
            generatedTokens = reply.usage.completionTokens.takeIf { it > 0 },
        )
    }
}
