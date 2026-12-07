package com.hopa.agent.decision.vlm

import com.hopa.agent.decision.Decision
import com.hopa.agent.decision.DecisionInput
import com.hopa.agent.decision.DecisionOutcome
import com.hopa.agent.decision.DecisionPolicy
import com.hopa.agent.prompt.ScreenRenderer
import com.hopa.contracts.error.ErrorCodes
import com.hopa.contracts.error.HopaError
import com.hopa.contracts.model.ModelPort
import com.hopa.contracts.model.ModelRequest
import com.hopa.contracts.telemetry.ModelTelemetryContext
import com.hopa.runlog.telemetry.ModelTelemetryScope
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.Base64

/**
 * Fallback vision-language GUI agent policy backed by 4-bit quantized
 * `MAI-UI-2B` (`Q4_K_M` GGUF + `F16`/`Q8_0` `mmproj`).
 *
 * Enforces:
 * - Lazy / on-demand model invocation on fallback only
 * - Tile-budget screenshot downscaling before vision prefill
 * - Sliding multimodal context window (`1..3` screenshots; older steps as text)
 * - Resilient `<thinking>` + `<tool_call>` parsing & `0-999` coordinate mapping
 * - `max_steps` cap, unchanged-screen-hash loop guard, and `ask_user` /
 *   destructive-action confirmation hook
 */
class MaiUiDecisionPolicy(
    private val model: ModelPort,
    private val configProvider: () -> MaiUiConfig,
    private val preprocessor: MaiUiImagePreprocessor = object : MaiUiImagePreprocessor {
        override fun preprocess(imageBytes: ByteArray, config: MaiUiConfig): PreprocessedImage =
            MaiUiImagePreprocessor.passThrough(imageBytes)
    },
    private val confirmationHook: ((MaiUiAction, String) -> Boolean)? = null,
    private val deferConfirmationToExecutor: Boolean = true,
    private val screenRenderer: ScreenRenderer = ScreenRenderer(),
    private val mediaMarker: String = "<__media__>",
) : DecisionPolicy {
    override val name: String = "mai-ui-2b"

    private val stateLock = Mutex()
    private val trajectories = mutableMapOf<String, MutableList<MaiUiTrajectoryStep>>()
    private val seenActionScreenPairs = mutableMapOf<String, MutableMap<String, Int>>()

    suspend fun decideWithReason(input: DecisionInput, fallbackReason: FallbackReason): DecisionOutcome =
        stateLock.withLock {
            val cfg = configProvider()
            if (input.atStepLimit || input.step >= cfg.maxSteps) {
                return@withLock DecisionOutcome(
                    decision = Decision.Say("Stopped: reached MAI-UI-2B max_steps (${cfg.maxSteps})."),
                    policy = name,
                )
            }
            val b64Shot = input.screenshot
            if (b64Shot.isNullOrBlank()) {
                return@withLock DecisionOutcome(Decision.NoPath, policy = name)
            }
            val rawBytes = runCatching { Base64.getDecoder().decode(b64Shot) }.getOrNull()
                ?: return@withLock DecisionOutcome(Decision.NoPath, policy = name)

            val pre = preprocessor.preprocess(rawBytes, cfg)
            val runKey = input.context.goal + "|" + (input.notes.size / 10)
            val history = trajectories.getOrPut(runKey) { mutableListOf() }
            val appLabels = input.context.installedApps
                .map { it.label.ifBlank { it.packageName } }
                .filter { it.isNotBlank() }

            val (messages, images) = MaiUiPrompt.buildWindow(
                goal = input.context.goal,
                history = history,
                currentScreenshotBase64 = pre.base64,
                availableApps = appLabels,
                maxImagesInContext = cfg.clampedHistoryImages,
                mediaMarker = mediaMarker,
            )

            val telemetryCtx = (ModelTelemetryScope.current() ?: ModelTelemetryContext()).copy(
                stepIndex = input.step,
                fallbackTriggered = true,
                fallbackReason = fallbackReason.wire,
            )

            val reply = runCatching {
                ModelTelemetryScope.withTelemetry(telemetryCtx) {
                    model.complete(
                        ModelRequest(
                            messages = messages,
                            maxTokens = cfg.maxTokens,
                            images = images,
                        ),
                    )
                }
            }.getOrElse { err ->
                return@withLock DecisionOutcome(
                    decision = Decision.Failed(
                        HopaError(ErrorCodes.MODEL, "MAI-UI-2B inference failed: ${err.message}"),
                    ),
                    policy = name,
                )
            }

            val parsed = runCatching { MaiUiOutputParser.parse(reply.text) }.getOrElse { err ->
                return@withLock DecisionOutcome(
                    decision = Decision.Failed(
                        HopaError(ErrorCodes.SCHEMA, "MAI-UI-2B parse failed: ${err.message}"),
                    ),
                    usage = reply.usage,
                    raw = reply.text,
                    policy = name,
                )
            }

            val geometry = input.displayGeometry ?: DisplayGeometry(
                width = input.observation?.screenSize?.width?.takeIf { it > 0 } ?: 1080,
                height = input.observation?.screenSize?.height?.takeIf { it > 0 } ?: 2400,
                rotationDegrees = (input.observation?.rotation ?: 0) * 90,
            )
            val screenText = input.observation?.let(screenRenderer::render).orEmpty()
            val adapted = MaiUiActionAdapter.toDecision(
                parsed = parsed,
                geometry = geometry,
                installedApps = input.context.installedApps,
                screenText = screenText,
                confirmationHook = confirmationHook,
                deferConfirmationToExecutor = deferConfirmationToExecutor,
            )

            if (adapted.decision is Decision.Act) {
                val sig = actionSignature(adapted.decision.action, input.screenHash)
                val counts = seenActionScreenPairs.getOrPut(runKey) { mutableMapOf() }
                val nextCount = (counts[sig] ?: 0) + 1
                counts[sig] = nextCount
                if (nextCount >= cfg.loopRepeatThreshold) {
                    return@withLock DecisionOutcome(
                        decision = Decision.Say(
                            answer = "Stopped: MAI-UI-2B repeated the same action on an unchanged screen.",
                            error = HopaError(ErrorCodes.BLOCKED, "vlm_loop_detected"),
                        ),
                        usage = reply.usage,
                        raw = reply.text,
                        policy = name,
                    )
                }
            }

            history += MaiUiTrajectoryStep(
                stepIndex = input.step,
                thinking = parsed.thinking,
                rawToolCallJson = serializeCompactToolCall(parsed.action),
                screenshotBase64 = pre.base64,
            )
            // Bound in-memory trajectory screenshots so memory stays tight.
            val keepImages = cfg.clampedHistoryImages
            if (history.size > keepImages) {
                for (idx in 0 until (history.size - keepImages)) {
                    history[idx] = history[idx].copy(screenshotBase64 = null)
                }
            }

            return@withLock DecisionOutcome(
                decision = adapted.decision,
                usage = reply.usage,
                raw = reply.text,
                policy = name,
            )
        }

    override suspend fun decide(input: DecisionInput): DecisionOutcome =
        decideWithReason(input, FallbackReason.UNRESOLVED_ACTION)

    fun reset() {
        trajectories.clear()
        seenActionScreenPairs.clear()
    }

    private fun actionSignature(action: com.hopa.contracts.wire.Action, screenHash: String?): String =
        "${action.kind}|${action.x},${action.y}|${action.toX},${action.toY}|" +
            "${action.text}|${action.app}|${screenHash.orEmpty()}"

    private fun serializeCompactToolCall(action: MaiUiAction): String = kotlinx.serialization.json.Json.encodeToString(
        kotlinx.serialization.json.JsonObject.serializer(),
        kotlinx.serialization.json.buildJsonObject {
            put("name", kotlinx.serialization.json.JsonPrimitive("mobile_use"))
            put(
                "arguments",
                kotlinx.serialization.json.Json.encodeToJsonElement(MaiUiAction.serializer(), action),
            )
        },
    )
}
