package com.hopa.runlog.telemetry

import com.hopa.contracts.model.ActionScorer
import com.hopa.contracts.telemetry.ModelRole
import com.hopa.contracts.telemetry.ModelTelemetryContext
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray

/**
 * Telemetry wrapper around any [ActionScorer] (e.g. `mmbert` / `sef1` scorer).
 */
class TimedActionScorer(
    private val delegate: ActionScorer,
    private val timer: ModelCallTimer,
    private val modelName: String = "mmbert-small-ui-scorer",
    private val quantization: String = "fp32",
    private val modelRole: ModelRole = ModelRole.PRIMARY_SCORER,
    private val contextProvider: () -> ModelTelemetryContext = {
        ModelTelemetryScope.current() ?: ModelTelemetryContext()
    },
) : ActionScorer {

    override fun score(goal: String, screen: String, candidates: List<String>): FloatArray {
        val context = contextProvider()
        return timer.measureBlocking(
            modelName = modelName,
            modelRole = modelRole,
            quantization = quantization,
            context = context,
            extractResponse = { scores -> formatScores(candidates, scores) },
        ) {
            delegate.score(goal, screen, candidates)
        }.value
    }

    private fun formatScores(candidates: List<String>, scores: FloatArray): String {
        val bestIdx = scores.indices.maxByOrNull { scores[it] } ?: -1
        val payload = buildJsonObject {
            put("candidate_count", candidates.size)
            if (bestIdx in candidates.indices) {
                put("top_candidate", candidates[bestIdx])
                put("top_score", scores[bestIdx].toDouble())
            }
            putJsonArray("scores") {
                scores.forEach { score -> add(kotlinx.serialization.json.JsonPrimitive(score.toDouble())) }
            }
        }
        return Json.encodeToString(payload)
    }
}
