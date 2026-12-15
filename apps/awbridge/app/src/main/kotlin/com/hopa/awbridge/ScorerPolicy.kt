package com.hopa.awbridge

import com.hopa.agent.decision.Decision
import com.hopa.agent.decision.DecisionInput
import com.hopa.agent.decision.DecisionOutcome
import com.hopa.agent.decision.DecisionPolicy
import com.hopa.agent.decision.tree.ScorerConfidence
import com.hopa.agent.decision.vlm.DisplayGeometry
import com.hopa.agent.decision.vlm.FallbackReason
import com.hopa.agent.decision.vlm.MaiUiActionAdapter
import com.hopa.agent.decision.vlm.MaiUiConfig
import com.hopa.agent.decision.vlm.MaiUiOutputParser
import com.hopa.agent.decision.vlm.MaiUiParsedResponse
import com.hopa.contracts.ports.InstalledApp
import com.hopa.contracts.telemetry.ModelRole
import com.hopa.contracts.telemetry.ModelTelemetryContext
import com.hopa.contracts.wire.Action
import com.hopa.contracts.wire.ActionKind
import com.hopa.contracts.wire.Observation
import com.hopa.contracts.wire.ObservationNode
import com.hopa.runlog.telemetry.ModelCallTimer
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put

/** One way forward on the current screen, before scoring. */
data class Cand(val id: String, val action: Action?, val kind: String, val node: ObservationNode?, val text: String?)

/** Why a node could not become a candidate; counted so unsupported cases are explicit. */
data class Unsupported(val ref: String, val reason: String)

class CandidateBuilder {
    private fun walk(n: ObservationNode, out: MutableList<ObservationNode>) {
        out += n
        n.children.forEach { walk(it, out) }
    }

    fun isEditable(n: ObservationNode) = n.type.contains("EditText", true) || n.type.equals("edit", true)

    /**
     * The candidate set the checkpoint was trained on: visible interactable nodes
     * (the harness drops nodes with no text/description/hint/resource id), plus the
     * fixed actions. How a chosen candidate becomes an Action is resolved later.
     */
    fun build(obs: Observation): List<Cand> {
        val nodes = mutableListOf<ObservationNode>()
        walk(obs.tree, nodes)
        val out = mutableListOf<Cand>()
        for (n in nodes) {
            if (!n.visible || !n.enabled || n.ref.isBlank() || n.ref == "root") continue
            if (!(n.clickable || n.scrollable || isEditable(n))) continue
            out += Cand("node:${n.ref}", null, "node", n, null)
        }
        for (d in listOf("up", "down", "left", "right")) {
            out += Cand("scroll:$d", Action(kind = "ui.scroll", direction = d), "scroll", null, null)
        }
        out += Cand("back", Action(kind = "ui.back"), "back", null, null)
        out += Cand("home", Action(kind = "ui.home"), "home", null, null)
        out += Cand("open_app", null, "open_app", null, null)
        out += Cand("finish", null, "finish", null, null)
        return out
    }
}

/**
 * The checkpoint ranks; HOPA's loop executes. Scores come from the peer so the
 * GGUF scorer stays outside this process, with optional fallback to MAI-UI-2B
 * (`vlm.decide`) when confidence is low, an action/app is unresolved, or primary
 * execution fails.
 */
class ScorerPolicy(
    private val rpc: RpcChannel,
    private val fallbackEnabled: Boolean = false,
    private val config: MaiUiConfig = MaiUiConfig(),
    private val timer: ModelCallTimer? = null,
    private val runId: String = "aw-run",
) : DecisionPolicy {
    override val name: String = if (fallbackEnabled) "external-ranker+mai-ui-2b" else "external-ranker"
    private val builder = CandidateBuilder()
    private var unresolvedTotal = 0
    private var cachedInstalledApps: List<InstalledApp>? = null

    private fun describe(c: Cand): JsonObject = buildJsonObject {
        put("id", c.id)
        put("kind", c.kind)
        put("ref", c.node?.ref)
        put("editable", c.node?.let { builder.isEditable(it) } ?: false)
        put("direction", c.action?.direction)
    }

    /** Turn the ranked pick into an Action, or null with the reason when no source exists. */
    private suspend fun resolve(goal: String, c: Cand): Pair<Decision?, String?> {
        when (c.kind) {
            "node" -> {
                val n = c.node!!
                if (builder.isEditable(n)) {
                    val r = rpc.call("text.propose", buildJsonObject {
                        put("goal", goal); put("ref", n.ref)
                    })
                    val t = r["text"]?.jsonPrimitive?.contentOrNull
                        ?: return null to "no text for editable ${n.ref}"
                    return Decision.Act(Action(kind = "ui.type", ref = n.ref, text = t)) to null
                }
                return Decision.Act(Action(kind = "ui.tap", ref = n.ref)) to null
            }
            "open_app" -> {
                val r = rpc.call("app.propose", buildJsonObject { put("goal", goal) })
                val a = r["app"]?.jsonPrimitive?.contentOrNull ?: return null to "no app for goal"
                return Decision.Act(Action(kind = "ui.launch", app = a)) to null
            }
            "finish" -> {
                val a = rpc.call("answer.propose", buildJsonObject { put("goal", goal) })
                return Decision.Say(a["answer"]?.jsonPrimitive?.contentOrNull.orEmpty()) to null
            }
            else -> return Decision.Act(c.action!!) to null
        }
    }

    override suspend fun decide(input: DecisionInput): DecisionOutcome {
        val obs = input.observation ?: return DecisionOutcome(Decision.NoPath, policy = name)
        if (input.atStepLimit) return DecisionOutcome(Decision.Say("step limit"), policy = name)
        val goal = input.context.goal

        if (fallbackEnabled && config.fallbackOnPrimaryAppFailure && input.previousExecutionFailed) {
            return invokeVlmFallback(input, obs, FallbackReason.PRIMARY_EXECUTION_FAILED)
        }

        val cands = builder.build(obs)
        val t0 = System.nanoTime()
        val reply = rpc.call("scorer.rank", buildJsonObject {
            put("goal", goal)
            put("step", input.step)
            put("app", obs.app)
            put("candidates", JsonArray(cands.map { describe(it) }))
        })
        val scorerMs = (System.nanoTime() - t0) / 1_000_000.0
        // Honor an explicit fallback directive from the scorer (e.g. vlm-only sends
        // {"fallback": true, "fallback_reason": "..."} with no scores) before reading
        // scores, so the custom reason is not swallowed by the scores path.
        if (fallbackEnabled && reply["fallback"]?.jsonPrimitive?.booleanOrNull == true) {
            val reasonStr = reply["fallback_reason"]?.jsonPrimitive?.contentOrNull
            val reason = FallbackReason.entries.firstOrNull { it.wire == reasonStr }
                ?: FallbackReason.SCORER_UNAVAILABLE
            return invokeVlmFallback(input, obs, reason)
        }
        val scores = reply["scores"]?.jsonArray?.map { it.jsonPrimitive.content.toDouble() }
            ?: return if (fallbackEnabled) {
                invokeVlmFallback(input, obs, FallbackReason.SCORER_UNAVAILABLE)
            } else {
                DecisionOutcome(Decision.NoPath, policy = name)
            }
        if (scores.size != cands.size) {
            if (fallbackEnabled) {
                return invokeVlmFallback(input, obs, FallbackReason.SCORER_UNAVAILABLE)
            }
            require(scores.size == cands.size) { "scorer returned ${scores.size} scores for ${cands.size} candidates" }
        }

        // Quantization label reflects the published scorer GGUF (c1_last_f32.gguf).
        timer?.emit(
            context = ModelTelemetryContext(requestId = runId, stepIndex = input.step),
            modelName = "mmbert-small-ui-scorer",
            modelRole = ModelRole.PRIMARY_SCORER,
            quantization = "fp32",
            totalRuntimeMs = scorerMs,
            metrics = null,
            response = reply.toString(),
        )

        if (fallbackEnabled) {
            val assessment = ScorerConfidence.assess(
                scores = scores,
                minConfidence = config.primaryConfidenceThreshold,
                minMargin = config.primaryMinMargin,
            )
            when (assessment.missReason) {
                "low_confidence" -> return invokeVlmFallback(input, obs, FallbackReason.LOW_CONFIDENCE)
                "low_margin" -> return invokeVlmFallback(input, obs, FallbackReason.LOW_MARGIN)
                "no_finite_scores" -> return invokeVlmFallback(input, obs, FallbackReason.UNRESOLVED_ACTION)
            }
        }

        val order = cands.indices.sortedWith(compareByDescending<Int> { scores[it] }.thenBy { it })
        val skipped = mutableListOf<String>()
        for (i in order) {
            if (scores[i] <= -1e29 || scores[i].isNaN()) continue
            val (decision, why) = resolve(goal, cands[i])
            if (decision == null) {
                skipped += "${cands[i].id}: $why"
                unresolvedTotal++
                continue
            }
            rpc.notify("policy", buildJsonObject {
                put("step", input.step)
                put("candidates", cands.size)
                put("picked", cands[i].id)
                put("score", scores[i])
                put("rank", skipped.size)
                put("skipped_unresolved", JsonArray(skipped.map { JsonPrimitive(it) }))
                put("unresolved_total", unresolvedTotal)
            })
            return DecisionOutcome(decision, policy = name)
        }
        if (fallbackEnabled) {
            val reason = if (skipped.any { it.contains("no app for goal") }) {
                FallbackReason.NO_MATCHING_APP
            } else {
                FallbackReason.UNRESOLVED_ACTION
            }
            return invokeVlmFallback(input, obs, reason)
        }
        return DecisionOutcome(Decision.NoPath, policy = name)
    }

    private suspend fun invokeVlmFallback(
        input: DecisionInput,
        obs: Observation,
        reason: FallbackReason,
    ): DecisionOutcome {
        val t0 = System.nanoTime()
        val reply = runCatching {
            rpc.call("vlm.decide", buildJsonObject {
                put("goal", input.context.goal)
                put("step", input.step)
                put("app", obs.app)
                put("reason", reason.wire)
                put("width", obs.screenSize.width)
                put("height", obs.screenSize.height)
                put("rotation", obs.rotation)
                put("screen_hash", input.screenHash ?: "")
                put("screenshot_b64", input.screenshot ?: "")
                input.previousFailureReason?.let { put("previous_failure_reason", it) }
                if (input.launchedApps.isNotEmpty()) {
                    put("launched_apps", JsonArray(input.launchedApps.map { JsonPrimitive(it) }))
                }
                val lastUserNote = input.notes.lastOrNull { it.role == "user" }?.content
                if (input.previousFailureReason?.startsWith("already_launched:") == true &&
                    !lastUserNote.isNullOrBlank()
                ) {
                    put("note", lastUserNote)
                }
            })
        }.getOrElse { err ->
            return DecisionOutcome(
                Decision.NoPath,
                raw = "vlm.decide failed: ${err.message}",
                policy = name,
            )
        }
        val wallMs = (System.nanoTime() - t0) / 1_000_000.0
        val rawText = reply["raw_response"]?.jsonPrimitive?.contentOrNull.orEmpty()
        timer?.emit(
            context = ModelTelemetryContext(
                requestId = runId,
                stepIndex = input.step,
                fallbackTriggered = true,
                fallbackReason = reason.wire,
            ),
            modelName = reply["model_name"]?.jsonPrimitive?.contentOrNull ?: config.modelName,
            modelRole = ModelRole.FALLBACK_VLM,
            quantization = reply["quantization"]?.jsonPrimitive?.contentOrNull ?: config.quantization,
            totalRuntimeMs = reply["total_runtime_ms"]?.jsonPrimitive?.doubleOrNull ?: wallMs,
            metrics = com.hopa.contracts.telemetry.ModelRuntimeMetrics(
                imagePreprocessMs = reply["image_preprocess_ms"]?.jsonPrimitive?.doubleOrNull,
                prefillMs = reply["prefill_ms"]?.jsonPrimitive?.doubleOrNull,
                decodeMs = reply["decode_ms"]?.jsonPrimitive?.doubleOrNull,
                promptTokens = reply["prompt_tokens"]?.jsonPrimitive?.intOrNull,
                generatedTokens = reply["generated_tokens"]?.jsonPrimitive?.intOrNull,
                tokensPerSec = reply["tokens_per_sec"]?.jsonPrimitive?.doubleOrNull,
            ),
            response = rawText.ifBlank { reply.toString() },
        )

        val stop = reply["stop"]?.jsonPrimitive?.booleanOrNull == true
        val confirmationRequired = reply["confirmation_required"]?.jsonPrimitive?.booleanOrNull == true
        if (stop) {
            val reasonStr = reply["reason"]?.jsonPrimitive?.contentOrNull
            if (confirmationRequired) {
                val question = reply["question"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
                    ?: "Confirm this action before continuing (${reasonStr ?: "needs confirmation"})."
                return DecisionOutcome(
                    Decision.Ask(answer = question, options = listOf("Allow", "Deny")),
                    raw = rawText,
                    policy = "mai-ui-2b",
                )
            }
            val msg = when (reasonStr) {
                "vlm_loop_detected" -> "MAI-UI-2B repeated the same action on an unchanged screen; stopping."
                "max_steps_reached" -> "MAI-UI-2B reached its step cap."
                else -> reasonStr ?: "MAI-UI-2B stopped."
            }
            return DecisionOutcome(Decision.Say(answer = msg), raw = rawText, policy = "mai-ui-2b")
        }
        val actionObj = reply["action"] as? JsonObject
        val thinking = reply["thinking"]?.jsonPrimitive?.contentOrNull.orEmpty()
        val parsed = actionObj?.let { obj ->
            runCatching { MaiUiOutputParser.parseActionObject(obj, thinking = thinking) }.getOrNull()
        } ?: rawText.takeIf { it.isNotBlank() }?.let { raw ->
            runCatching { MaiUiOutputParser.parse(raw) }.getOrNull()
        }

        if (parsed == null) {
            val direct = directPixelDecision(actionObj)
                ?: return DecisionOutcome(Decision.NoPath, raw = rawText.ifBlank { null }, policy = name)
            rpc.notify("policy", buildJsonObject {
                put("step", input.step)
                put("picked", "mai-ui-2b:${direct.second}")
                put("fallback", true)
                put("fallback_reason", reason.wire)
            })
            return DecisionOutcome(direct.first, raw = rawText.ifBlank { null }, policy = "mai-ui-2b")
        }

        val geometry = input.displayGeometry ?: DisplayGeometry(
            width = obs.screenSize.width.takeIf { it > 0 } ?: 1080,
            height = obs.screenSize.height.takeIf { it > 0 } ?: 2400,
            rotationDegrees = obs.rotation * 90,
        )
        val installedApps = input.context.installedApps.ifEmpty {
            cachedInstalledApps ?: runCatching {
                (rpc.call("device.apps")["apps"] as? JsonArray ?: JsonArray(emptyList())).map { el ->
                    val o = el.jsonObject
                    InstalledApp(o["package"]!!.jsonPrimitive.content, o["label"]!!.jsonPrimitive.content)
                }
            }.getOrDefault(emptyList()).also { cachedInstalledApps = it }
        }
        val adapted = MaiUiActionAdapter.toDecision(
            parsed = parsed,
            geometry = geometry,
            installedApps = installedApps,
            screenText = obs.text,
            deferConfirmationToExecutor = true,
        )
        val finalDecision = applyStructuredOverrides(adapted.decision, actionObj)
        rpc.notify("policy", buildJsonObject {
            put("step", input.step)
            put("picked", "mai-ui-2b:${parsed.action.action.wire}")
            put("fallback", true)
            put("fallback_reason", reason.wire)
        })
        return DecisionOutcome(finalDecision, raw = rawText.ifBlank { null }, policy = "mai-ui-2b")
    }

    private fun parseIntPair(element: kotlinx.serialization.json.JsonElement?): Pair<Int, Int>? {
        val arr = element as? JsonArray ?: return null
        if (arr.size != 2) return null
        val x = arr[0].jsonPrimitive.intOrNull ?: arr[0].jsonPrimitive.doubleOrNull?.toInt() ?: return null
        val y = arr[1].jsonPrimitive.intOrNull ?: arr[1].jsonPrimitive.doubleOrNull?.toInt() ?: return null
        return x to y
    }

    private fun applyStructuredOverrides(decision: Decision, actionObj: JsonObject?): Decision {
        if (decision !is Decision.Act || actionObj == null) return decision
        var act = decision.action
        val refOverride = actionObj["ref"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        if (act.ref.isNullOrBlank() && refOverride != null) {
            act = act.copy(ref = refOverride)
        }
        val pxCoord = parseIntPair(actionObj["pixel_coordinate"])
        val pxStart = parseIntPair(actionObj["pixel_start_coordinate"])
        val pxEnd = parseIntPair(actionObj["pixel_end_coordinate"])
        act = when (act.kind) {
            ActionKind.UI_TAP.wire, ActionKind.UI_LONG_PRESS.wire ->
                if (pxCoord != null) act.copy(x = pxCoord.first, y = pxCoord.second) else act
            ActionKind.UI_SWIPE.wire -> {
                val start = pxStart ?: pxCoord
                act.copy(
                    x = start?.first ?: act.x,
                    y = start?.second ?: act.y,
                    toX = pxEnd?.first ?: act.toX,
                    toY = pxEnd?.second ?: act.toY,
                )
            }
            else -> act
        }
        return decision.copy(action = act)
    }

    private fun directPixelDecision(actionObj: JsonObject?): Pair<Decision, String>? {
        if (actionObj == null) return null
        val wire = actionObj["action"]?.jsonPrimitive?.contentOrNull?.lowercase()?.trim() ?: return null
        val kind = when (wire) {
            "click" -> ActionKind.UI_TAP.wire
            "long_press" -> ActionKind.UI_LONG_PRESS.wire
            else -> return null
        }
        val px = parseIntPair(actionObj["pixel_coordinate"]) ?: return null
        val ref = actionObj["ref"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        return Decision.Act(Action(kind = kind, ref = ref, x = px.first, y = px.second)) to wire
    }
}
