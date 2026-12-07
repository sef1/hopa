package com.hopa.runlog.telemetry

import com.hopa.contracts.model.ActionScorer
import com.hopa.contracts.model.ModelMessage
import com.hopa.contracts.model.ModelPort
import com.hopa.contracts.model.ModelReply
import com.hopa.contracts.model.ModelRequest
import com.hopa.contracts.model.ModelUsage
import com.hopa.contracts.telemetry.ModelCallRecord
import com.hopa.contracts.telemetry.ModelRole
import com.hopa.contracts.telemetry.ModelRuntimeMetrics
import com.hopa.contracts.telemetry.ModelTelemetryContext
import com.hopa.contracts.telemetry.MonotonicClock
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File

class ModelTelemetryLoggerTest {

    @Test
    fun records_uniform_schema_for_primary_scorer_and_fallback_vlm_and_redacts_secrets(@TempDir tempDir: File) =
        runBlocking {
            var fakeNanos = 1_000_000_000L
            val clock = MonotonicClock {
                fakeNanos += 12_500_000L
                fakeNanos
            }
            val logFile = File(tempDir, "model_calls.jsonl")
            val logger = JsonlModelTelemetryLogger(
                file = logFile,
                redactSensitiveText = true,
                redactTypedPayloads = true,
            )
            val timer = ModelCallTimer(
                sink = logger,
                clock = clock,
                wallClockIso = { "2026-12-07T09:00:00Z" },
            )

            val scorer = TimedActionScorer(
                delegate = ActionScorer { _, _, candidates ->
                    FloatArray(candidates.size) { if (it == 0) 2.5f else -1.0f }
                },
                timer = timer,
            )
            ModelTelemetryScope.withTelemetry(
                ModelTelemetryContext(requestId = "req-42", stepIndex = 0),
            ) {
                scorer.score("Open Settings", "Settings | Wi-Fi", listOf("click Settings", "navigate back"))
            }

            val vlm = TimedModelPort(
                delegate = object : ModelPort {
                    override suspend fun complete(request: ModelRequest): ModelReply = ModelReply(
                        text = """<thinking>Type password token bearer abcdef123456</thinking>
<tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"secret-pin-9999"}}</tool_call>""",
                        usage = ModelUsage(promptTokens = 620, completionTokens = 28, totalTokens = 648),
                        telemetry = ModelRuntimeMetrics(
                            imagePreprocessMs = 14.2,
                            prefillMs = 410.5,
                            decodeMs = 680.1,
                            promptTokens = 620,
                            generatedTokens = 28,
                            tokensPerSec = 41.17,
                        ),
                    )
                },
                timer = timer,
                modelNameProvider = { "MAI-UI-2B" },
                modelRole = ModelRole.FALLBACK_VLM,
                quantizationProvider = { "Q4_K_M" },
            )
            ModelTelemetryScope.withTelemetry(
                ModelTelemetryContext(
                    requestId = "req-42",
                    stepIndex = 1,
                    fallbackTriggered = true,
                    fallbackReason = "low_confidence",
                ),
            ) {
                vlm.complete(ModelRequest(messages = listOf(ModelMessage("user", "Enter password"))))
            }

            val lines = logFile.readLines()
            assertEquals(2, lines.size)

            val scorerJson = Json.parseToJsonElement(lines[0]).jsonObject
            val requiredKeys = setOf(
                "timestamp", "request_id", "step_index", "model_name", "model_role",
                "quantization", "total_runtime_ms", "image_preprocess_ms", "prefill_ms",
                "decode_ms", "prompt_tokens", "generated_tokens", "tokens_per_sec",
                "fallback_triggered", "fallback_reason", "model_response",
            )
            assertTrue(scorerJson.keys.containsAll(requiredKeys))
            assertEquals("req-42", scorerJson["request_id"]!!.jsonPrimitive.content)
            assertEquals(0, scorerJson["step_index"]!!.jsonPrimitive.int)
            assertEquals("primary_scorer", scorerJson["model_role"]!!.jsonPrimitive.content)
            assertEquals("fp32", scorerJson["quantization"]!!.jsonPrimitive.content)
            assertEquals(12.5, scorerJson["total_runtime_ms"]!!.jsonPrimitive.double)
            assertFalse(scorerJson["fallback_triggered"]!!.jsonPrimitive.boolean)

            val vlmJson = Json.parseToJsonElement(lines[1]).jsonObject
            assertTrue(vlmJson.keys.containsAll(requiredKeys))
            assertEquals("fallback_vlm", vlmJson["model_role"]!!.jsonPrimitive.content)
            assertEquals("Q4_K_M", vlmJson["quantization"]!!.jsonPrimitive.content)
            assertEquals(14.2, vlmJson["image_preprocess_ms"]!!.jsonPrimitive.double)
            assertEquals(410.5, vlmJson["prefill_ms"]!!.jsonPrimitive.double)
            assertEquals(680.1, vlmJson["decode_ms"]!!.jsonPrimitive.double)
            assertEquals(620, vlmJson["prompt_tokens"]!!.jsonPrimitive.int)
            assertEquals(28, vlmJson["generated_tokens"]!!.jsonPrimitive.int)
            assertEquals(41.17, vlmJson["tokens_per_sec"]!!.jsonPrimitive.double)
            assertTrue(vlmJson["fallback_triggered"]!!.jsonPrimitive.boolean)
            assertEquals("low_confidence", vlmJson["fallback_reason"]!!.jsonPrimitive.content)
            val resp = vlmJson["model_response"]!!.jsonPrimitive.content
            assertFalse(resp.contains("secret-pin-9999"))
            assertFalse(resp.contains("abcdef123456"))
            assertTrue(resp.contains("[redacted]"))
        }

    @Test
    fun timed_model_port_sets_preprocess_ms_and_format_redacts(@TempDir tempDir: File) = runBlocking {
        var fakeNanos = 1_000_000_000L
        val clock = MonotonicClock {
            fakeNanos += 20_000_000L
            fakeNanos
        }
        val logger = JsonlModelTelemetryLogger(
            file = File(tempDir, "telemetry.jsonl"),
            redactSensitiveText = true,
            redactTypedPayloads = true,
        )
        val timer = ModelCallTimer(
            sink = logger,
            clock = clock,
            wallClockIso = { "2026-12-07T09:05:00Z" },
        )
        val port = TimedModelPort(
            delegate = object : ModelPort {
                override suspend fun complete(request: ModelRequest): ModelReply = ModelReply(
                    text = """{"action":"type","text":"secret-otp-4321"}""",
                    telemetry = ModelRuntimeMetrics(
                        imagePreprocessMs = null,
                        prefillMs = 120.0,
                        decodeMs = 80.0,
                        promptTokens = 256,
                        generatedTokens = 16,
                        tokensPerSec = 200.0,
                    ),
                )
            },
            timer = timer,
            modelNameProvider = { "MAI-UI-2B" },
            modelRole = ModelRole.FALLBACK_VLM,
            quantizationProvider = { "Q4_K_M" },
        )

        port.complete(
            ModelRequest(
                messages = listOf(ModelMessage("user", "Enter OTP")),
                preprocessMs = 18.75,
            ),
        )
        val recorded = logger.records().single()
        assertEquals(18.75, recorded.imagePreprocessMs)

        val formatted = logger.formatJsonLine(
            ModelCallRecord(
                timestamp = "2026-12-07T09:05:00Z",
                requestId = "req-99",
                stepIndex = 0,
                modelName = "MAI-UI-2B",
                modelRole = "fallback_vlm",
                quantization = "Q4_K_M",
                totalRuntimeMs = 20.0,
                modelResponse = """<tool_call>{"action":"type","text":"my-pin-9876"}</tool_call>""",
            ),
        )
        assertFalse(formatted.contains("my-pin-9876"))
        assertTrue(formatted.contains("[redacted]"))
    }
}
