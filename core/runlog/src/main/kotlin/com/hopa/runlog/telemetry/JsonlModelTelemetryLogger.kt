package com.hopa.runlog.telemetry

import com.hopa.contracts.telemetry.ModelCallRecord
import com.hopa.contracts.telemetry.ModelTelemetrySink
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File

/**
 * Structured JSONL telemetry logger for every model call (`mmbert` primary
 * scorer, `MAI-UI-2B` fallback VLM, local/cloud LLMs).
 */
class JsonlModelTelemetryLogger(
    private val file: File? = null,
    private val redactSensitiveText: Boolean = false,
    private val redactTypedPayloads: Boolean = false,
    private val maxInMemoryRecords: Int = 500,
    private val onLine: (String) -> Unit = {},
) : ModelTelemetrySink {
    private val lock = Any()
    private val history = ArrayDeque<ModelCallRecord>()

    private val json = Json {
        encodeDefaults = true
        explicitNulls = true
    }

    override fun record(entry: ModelCallRecord) {
        val sanitized = sanitize(entry)
        val line = json.encodeToString(sanitized)
        synchronized(lock) {
            if (maxInMemoryRecords > 0) {
                while (history.size >= maxInMemoryRecords) {
                    history.removeFirst()
                }
                history.addLast(sanitized)
            }
            if (file != null) {
                file.parentFile?.mkdirs()
                file.appendText(line + "\n", Charsets.UTF_8)
            }
        }
        onLine(line)
    }

    fun records(): List<ModelCallRecord> = synchronized(lock) { history.toList() }

    fun formatJsonLine(entry: ModelCallRecord): String = json.encodeToString(sanitize(entry))

    private fun sanitize(entry: ModelCallRecord): ModelCallRecord = if (redactSensitiveText) {
        entry.copy(
            modelResponse = TelemetryTextRedactor.redact(
                text = entry.modelResponse,
                redactTypedPayloads = redactTypedPayloads,
            ),
        )
    } else {
        entry
    }

    fun clear() {
        synchronized(lock) {
            history.clear()
        }
    }
}
