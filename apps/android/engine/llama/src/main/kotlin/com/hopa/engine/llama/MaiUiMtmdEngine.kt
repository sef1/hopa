package com.hopa.engine.llama

import android.os.PowerManager
import android.os.SystemClock
import com.hopa.agent.decision.vlm.MaiUiConfig
import com.hopa.contracts.json.HopaJson
import com.hopa.contracts.model.ModelPort
import com.hopa.contracts.model.ModelReply
import com.hopa.contracts.model.ModelRequest
import com.hopa.contracts.model.ModelUsage
import com.hopa.contracts.telemetry.ModelRuntimeMetrics
import com.hopa.inference.local.ModelNotLoaded
import java.io.Closeable
import java.io.File
import java.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/**
 * Lazy-loaded multimodal `llama.cpp` (`libmtmd`) engine for 4-bit quantized
 * MAI-UI-2B (`Q4_K_M` GGUF + `F16`/`Q8_0` `mmproj`).
 *
 * Designed for 8 GB Android devices alongside `mmbert`: weights load lazily on
 * first fallback (unless [MaiUiConfig.preload] is enabled) and [release] tears
 * down both the `mtmd_context` and `llama_context`/`llama_model` cleanly under
 * memory pressure.
 */
class MaiUiMtmdEngine(
    private val configProvider: () -> MaiUiConfig,
    private val thermalStatus: () -> Int = { 0 },
) : ModelPort, Closeable {

    private val lock = Mutex()
    private var handle: Long = 0L
    private var loadedSignature: String = ""

    fun isLoaded(): Boolean = handle != 0L

    fun cancel() {
        if (libraryLoaded) nativeCancel()
    }

    suspend fun preloadIfConfigured() {
        val cfg = configProvider()
        if (!cfg.preload || !cfg.isConfigured()) return
        withContext(Dispatchers.Default) {
            lock.withLock {
                ensureLoaded(cfg)
            }
        }
    }

    fun release() {
        if (handle != 0L) {
            nativeFree(handle)
            handle = 0L
            loadedSignature = ""
        }
    }

    override fun close() {
        release()
    }

    override suspend fun complete(request: ModelRequest): ModelReply = withContext(Dispatchers.Default) {
        lock.withLock {
            if (thermalStatus() >= PowerManager.THERMAL_STATUS_SEVERE) {
                throw ModelNotLoaded(
                    "Device thermal status is severe; skipping MAI-UI-2B fallback until cool.",
                )
            }
            val cfg = configProvider()
            validateConfig(cfg)?.let { reason -> throw ModelNotLoaded(reason) }
            if (!ensureLoaded(cfg)) {
                throw ModelNotLoaded(
                    "Failed to load MAI-UI-2B (${cfg.llmGgufPath} + ${cfg.mmprojGgufPath}).",
                )
            }

            val marker = nativeMediaMarker(handle).ifBlank { "<__media__>" }
            val roles = request.messages.map { it.role }.toTypedArray()
            val contents = request.messages.map { msg ->
                if (marker != "<__media__>") msg.content.replace("<__media__>", marker) else msg.content
            }.toTypedArray()
            val prompt = runCatching { nativeApplyTemplate(handle, roles, contents) }
                .getOrDefault("")
                .ifBlank {
                    contents.zip(roles).joinToString("\n\n") { (c, r) -> "$r: $c" } + "\n\nassistant:"
                }

            val imageBuffers = request.images.map { b64 ->
                Base64.getDecoder().decode(b64)
            }.toTypedArray()

            val t0 = SystemClock.elapsedRealtimeNanos()
            val rawJson = nativeCompleteMultimodal(
                handle = handle,
                prompt = prompt,
                imageBuffers = imageBuffers,
                maxTokens = minOf(request.maxTokens, cfg.maxTokens),
                temperature = cfg.temperature,
                topP = cfg.topP,
                topK = cfg.topK,
                repeatPenalty = 1.0f,
            )
            val wallMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
            parseNativeReply(rawJson, wallMs, request.preprocessMs)
        }
    }

    private fun parseNativeReply(rawJson: String, wallMs: Double, preprocessMs: Double?): ModelReply {
        val obj = runCatching { HopaJson.element.parseToJsonElement(rawJson).jsonObject }.getOrNull()
            ?: return ModelReply(text = rawJson)
        val err = obj["error"]?.jsonPrimitive?.contentOrNull
        if (!err.isNullOrBlank()) {
            throw IllegalStateException("MAI-UI-2B native inference error: $err")
        }
        val text = obj["text"]?.jsonPrimitive?.contentOrNull.orEmpty()
        val prefillMs = obj["prefill_ms"]?.jsonPrimitive?.doubleOrNull
        val decodeMs = obj["decode_ms"]?.jsonPrimitive?.doubleOrNull
        val promptTok = obj["prompt_tokens"]?.jsonPrimitive?.intOrNull ?: 0
        val genTok = obj["generated_tokens"]?.jsonPrimitive?.intOrNull ?: 0
        val tokSec = obj["tokens_per_sec"]?.jsonPrimitive?.doubleOrNull
            ?: if (wallMs > 0.0 && genTok > 0) genTok * 1000.0 / wallMs else null

        return ModelReply(
            text = text,
            usage = ModelUsage(
                promptTokens = promptTok,
                completionTokens = genTok,
                totalTokens = promptTok + genTok,
            ),
            telemetry = ModelRuntimeMetrics(
                imagePreprocessMs = preprocessMs,
                prefillMs = prefillMs,
                decodeMs = decodeMs,
                promptTokens = promptTok,
                generatedTokens = genTok,
                tokensPerSec = tokSec,
            ),
        )
    }

    private fun ensureLoaded(cfg: MaiUiConfig): Boolean {
        val sig = "${cfg.llmGgufPath}|${cfg.mmprojGgufPath}|${cfg.contextSize}|${cfg.threads}|${cfg.gpuLayers}"
        if (handle != 0L && loadedSignature == sig) return true
        release()
        if (!libraryLoaded) return false
        handle = nativeLoad(
            llmPath = cfg.llmGgufPath,
            mmprojPath = cfg.mmprojGgufPath,
            contextTokens = cfg.contextSize,
            threads = cfg.threads,
            gpuLayers = cfg.gpuLayers,
            minImageTokens = 0,
            maxImageTokens = 0,
        )
        if (handle == 0L) return false
        loadedSignature = sig
        return true
    }

    private fun validateConfig(cfg: MaiUiConfig): String? {
        if (!cfg.isConfigured()) {
            return "MAI-UI-2B is not configured (set llm_gguf_path and mmproj_gguf_path)."
        }
        cfg.validateMmprojPrecision()?.let { return it }
        validateGgufFile(cfg.llmGgufPath, "llm_gguf_path")?.let { return it }
        validateGgufFile(cfg.mmprojGgufPath, "mmproj_gguf_path")?.let { return it }
        return null
    }

    private fun validateGgufFile(path: String, label: String): String? {
        val file = File(path)
        if (!file.isFile) return "$label does not exist: $path"
        if (file.length() < MIN_GGUF_BYTES) return "$label is truncated (<1 MB): $path"
        val magic = ByteArray(4)
        val n = runCatching { file.inputStream().use { it.read(magic) } }.getOrDefault(0)
        if (n != 4 || String(magic, Charsets.US_ASCII) != "GGUF") {
            return "$label is not a valid GGUF file: $path"
        }
        return null
    }

    private external fun nativeLoad(
        llmPath: String,
        mmprojPath: String,
        contextTokens: Int,
        threads: Int,
        gpuLayers: Int,
        minImageTokens: Int,
        maxImageTokens: Int,
    ): Long

    private external fun nativeFree(handle: Long)

    private external fun nativeCancel()

    private external fun nativeMediaMarker(handle: Long): String

    private external fun nativeApplyTemplate(
        handle: Long,
        roles: Array<String>,
        contents: Array<String>,
    ): String

    private external fun nativeCompleteMultimodal(
        handle: Long,
        prompt: String,
        imageBuffers: Array<ByteArray>,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        repeatPenalty: Float,
    ): String

    private companion object {
        const val MIN_GGUF_BYTES = 1L * 1024 * 1024

        val libraryLoaded: Boolean = runCatching {
            System.loadLibrary("hopa_llama")
        }.isSuccess
    }
}
