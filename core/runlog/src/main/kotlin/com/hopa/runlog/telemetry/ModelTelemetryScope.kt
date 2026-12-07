package com.hopa.runlog.telemetry

import com.hopa.contracts.telemetry.ModelTelemetryContext
import kotlinx.coroutines.asContextElement
import kotlinx.coroutines.withContext
import kotlin.coroutines.CoroutineContext

/**
 * Coroutine-safe ambient telemetry metadata so nested [ActionScorer] and
 * [ModelPort] calls inherit `request_id`, `step_index`, and fallback status
 * without altering their public signatures.
 */
object ModelTelemetryScope {
    private val local = ThreadLocal<ModelTelemetryContext?>()

    fun current(): ModelTelemetryContext? = local.get()

    fun element(context: ModelTelemetryContext): CoroutineContext = local.asContextElement(value = context)

    suspend fun <T> withTelemetry(context: ModelTelemetryContext, block: suspend () -> T): T =
        withContext(element(context)) { block() }

    fun <T> withBlockingTelemetry(context: ModelTelemetryContext, block: () -> T): T {
        val previous = local.get()
        local.set(context)
        return try {
            block()
        } finally {
            local.set(previous)
        }
    }
}
