package com.hopa.engine.llama

import android.content.Context
import android.os.SystemClock
import com.hopa.agent.decision.vlm.MaiUiConfig
import java.io.File
import java.util.Properties

/**
 * Resolves [MaiUiConfig] from (in precedence order):
 *  1. explicit overrides / Java system properties (`hopa.maiui.*`)
 *  2. environment variables (`HOPA_MAI_UI_*`)
 *  3. `<filesDir>/mai_ui.properties` (or `externalFilesDir/mai_ui/mai_ui.properties`)
 *  4. auto-discovered GGUF + F16/Q8_0 mmproj files under `<filesDir>/models` or `mai_ui/`
 */
object MaiUiConfigLoader {
    private val PREFERRED_MMPROJ = listOf(
        "MAI-UI-2B.mmproj-Q8_0.gguf",
        "MAI-UI-2B.mmproj-f16.gguf",
        "MAI-UI-2B.mmproj-F16.gguf",
    )

    fun load(context: Context): MaiUiConfig {
        val propsMap = mutableMapOf<String, String>()
        val candidates = listOfNotNull(
            File(context.filesDir, "mai_ui.properties"),
            context.getExternalFilesDir(null)?.let { File(it, "mai_ui/mai_ui.properties") },
        )
        for (file in candidates) {
            if (file.isFile) {
                runCatching {
                    val p = Properties()
                    file.inputStream().use(p::load)
                    for (key in p.stringPropertyNames()) {
                        propsMap[key] = p.getProperty(key)
                    }
                }
            }
        }
        val base = MaiUiConfig.fromEnvAndProperties(props = propsMap)
        val searchDirs = listOfNotNull(
            File(context.filesDir, "mai_ui"),
            File(context.filesDir, "models"),
            context.getExternalFilesDir(null)?.let { File(it, "mai_ui") },
        )
        val llm = base.llmGgufPath.ifBlank { discoverLlm(searchDirs).orEmpty() }
        val mmproj = base.mmprojGgufPath.ifBlank { discoverMmproj(searchDirs).orEmpty() }
        val threads = if (propsMap.containsKey("hopa.maiui.threads")) {
            base.threads
        } else {
            Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
        }
        return base.copy(
            llmGgufPath = llm,
            mmprojGgufPath = mmproj,
            threads = threads,
        )
    }

    fun monotonicNanos(): Long = SystemClock.elapsedRealtimeNanos()

    private fun discoverLlm(dirs: List<File>): String? {
        for (dir in dirs) {
            val files = dir.listFiles()?.filter { it.isFile && it.name.endsWith(".gguf") }.orEmpty()
            files.firstOrNull {
                it.name.contains("MAI-UI-2B", ignoreCase = true) &&
                    !it.name.contains("mmproj", ignoreCase = true)
            }?.let { return it.absolutePath }
        }
        return null
    }

    private fun discoverMmproj(dirs: List<File>): String? {
        for (dir in dirs) {
            for (preferred in PREFERRED_MMPROJ) {
                val exact = File(dir, preferred)
                if (exact.isFile) return exact.absolutePath
            }
            val files = dir.listFiles()?.filter {
                it.isFile &&
                    it.name.contains("mmproj", ignoreCase = true) &&
                    it.name.endsWith(".gguf")
            }.orEmpty()
            files.firstOrNull { file ->
                val lower = file.name.lowercase()
                lower.contains("f16") || lower.contains("q8_0")
            }?.let { return it.absolutePath }
        }
        return null
    }
}
