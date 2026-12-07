package com.hopa.runlog.telemetry

import com.hopa.contracts.telemetry.ModelCallRecord
import com.hopa.contracts.telemetry.ModelRole
import com.hopa.contracts.telemetry.ModelRuntimeMetrics
import com.hopa.contracts.telemetry.ModelTelemetryContext
import com.hopa.contracts.telemetry.ModelTelemetrySink
import com.hopa.contracts.telemetry.MonotonicClock
import java.time.Instant
import kotlin.math.roundToLong

/**
 * Shared monotonic timing and structured telemetry wrapper around any model
 * invocation (scorer, VLM, local LLM, or cloud LLM).
 */
class ModelCallTimer(
    private val sink: ModelTelemetrySink,
    private val clock: MonotonicClock = MonotonicClock { System.nanoTime() },
    private val wallClockIso: () -> String = { Instant.now().toString() },
) {
    data class MeasuredOutput<T>(
        val value: T,
        val record: ModelCallRecord,
    )

    fun <T> measureBlocking(
        modelName: String,
        modelRole: ModelRole,
        quantization: String,
        context: ModelTelemetryContext = ModelTelemetryScope.current() ?: ModelTelemetryContext(),
        extractMetrics: (T) -> ModelRuntimeMetrics? = { null },
        extractResponse: (T) -> String,
        block: () -> T,
    ): MeasuredOutput<T> {
        val t0 = clock.elapsedNanos()
        val value: T = try {
            block()
        } catch (t: Throwable) {
            val elapsedMs = roundMs((clock.elapsedNanos() - t0) / 1_000_000.0)
            emit(
                context = context,
                modelName = modelName,
                modelRole = modelRole,
                quantization = quantization,
                totalRuntimeMs = elapsedMs,
                metrics = null,
                response = "ERROR: ${t.javaClass.simpleName}: ${t.message.orEmpty()}",
            )
            throw t
        }
        val elapsedMs = roundMs((clock.elapsedNanos() - t0) / 1_000_000.0)
        val metrics = extractMetrics(value)
        val record = emit(
            context = context,
            modelName = modelName,
            modelRole = modelRole,
            quantization = quantization,
            totalRuntimeMs = elapsedMs,
            metrics = metrics,
            response = extractResponse(value),
        )
        return MeasuredOutput(value = value, record = record)
    }

    suspend fun <T> measureSuspend(
        modelName: String,
        modelRole: ModelRole,
        quantization: String,
        context: ModelTelemetryContext = ModelTelemetryScope.current() ?: ModelTelemetryContext(),
        extractMetrics: (T) -> ModelRuntimeMetrics? = { null },
        extractResponse: (T) -> String,
        block: suspend () -> T,
    ): MeasuredOutput<T> {
        val t0 = clock.elapsedNanos()
        val value: T = try {
            block()
        } catch (t: Throwable) {
            val elapsedMs = roundMs((clock.elapsedNanos() - t0) / 1_000_000.0)
            emit(
                context = context,
                modelName = modelName,
                modelRole = modelRole,
                quantization = quantization,
                totalRuntimeMs = elapsedMs,
                metrics = null,
                response = "ERROR: ${t.javaClass.simpleName}: ${t.message.orEmpty()}",
            )
            throw t
        }
        val elapsedMs = roundMs((clock.elapsedNanos() - t0) / 1_000_000.0)
        val metrics = extractMetrics(value)
        val record = emit(
            context = context,
            modelName = modelName,
            modelRole = modelRole,
            quantization = quantization,
            totalRuntimeMs = elapsedMs,
            metrics = metrics,
            response = extractResponse(value),
        )
        return MeasuredOutput(value = value, record = record)
    }

    fun emit(
        context: ModelTelemetryContext,
        modelName: String,
        modelRole: ModelRole,
        quantization: String,
        totalRuntimeMs: Double,
        metrics: ModelRuntimeMetrics?,
        response: String,
    ): ModelCallRecord {
        val record = ModelCallRecord(
            timestamp = wallClockIso(),
            requestId = context.requestId,
            stepIndex = context.stepIndex,
            modelName = modelName,
            modelRole = modelRole.wire,
            quantization = quantization,
            totalRuntimeMs = roundMs(totalRuntimeMs),
            imagePreprocessMs = metrics?.imagePreprocessMs?.let(::roundMs),
            prefillMs = metrics?.prefillMs?.let(::roundMs),
            decodeMs = metrics?.decodeMs?.let(::roundMs),
            promptTokens = metrics?.promptTokens,
            generatedTokens = metrics?.generatedTokens,
            tokensPerSec = metrics?.tokensPerSec?.let(::roundThreeDecimals),
            fallbackTriggered = context.fallbackTriggered,
            fallbackReason = context.fallbackReason,
            modelResponse = response,
        )
        sink.record(record)
        return record
    }

    fun roundMs(value: Double): Double = roundThreeDecimals(value)

    private fun roundThreeDecimals(value: Double): Double = (value * 1000.0).roundToLong() / 1000.0
}
