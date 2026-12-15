package com.hopa.agent.loop

import com.hopa.agent.action.ActionExecutor
import com.hopa.agent.action.AddEventToTyped
import com.hopa.agent.action.CalendarPayload
import com.hopa.agent.action.MapsLink
import com.hopa.agent.classify.ActionKindRules
import com.hopa.agent.decision.Decision
import com.hopa.agent.decision.DecisionInput
import com.hopa.agent.decision.DecisionPolicy
import com.hopa.agent.decision.DecisionRuntime
import com.hopa.agent.decision.vlm.DisplayGeometry
import com.hopa.agent.prompt.ScreenRenderer
import com.hopa.agent.turn.Handoff
import com.hopa.catalog.routing.CatalogRoutes
import com.hopa.catalog.store.CatalogSnapshot
import com.hopa.contracts.error.ErrorCodes
import com.hopa.contracts.error.HopaError
import com.hopa.contracts.json.ObservationHasher
import com.hopa.contracts.model.ModelMessage
import com.hopa.contracts.model.ModelUsage
import com.hopa.contracts.ports.Clock
import com.hopa.contracts.ports.DevicePort
import com.hopa.contracts.telemetry.ModelTelemetryContext
import com.hopa.contracts.turn.TurnContext
import com.hopa.contracts.turn.TurnResult
import com.hopa.contracts.wire.ActionKind
import com.hopa.contracts.wire.Observation
import com.hopa.contracts.wire.ObservationNode
import com.hopa.contracts.wire.RunRecord
import com.hopa.contracts.wire.ScreenSize
import com.hopa.decision.ActionCandidate
import com.hopa.decision.ActionClass
import com.hopa.decision.Verb
import com.hopa.runlog.store.RunRecorder
import com.hopa.runlog.telemetry.ModelTelemetryScope

/**
 * The step loop. One question per pass: what is the next move?
 *
 * The answer comes from a [DecisionPolicy], not from a model: a graph, a rule
 * layer and a language model all answer with the same [Decision], so the loop
 * never learns which one spoke. A policy that knows no safe next step says
 * [Decision.NoPath] and its caller tries the next one.
 */
class AgentLoop(
    /** Where the next move comes from; a single policy or a chain of them. */
    private val policy: DecisionPolicy,
    private val device: DevicePort,
    private val executor: ActionExecutor,
    private val recorder: RunRecorder,
    private val clock: Clock,
    private val screenRenderer: ScreenRenderer = ScreenRenderer(),
    private val config: LoopConfig = LoopConfig(),
    private val webAvailable: Boolean = false,
    /** The app in front can be a browser, but there is no hidden browser. */
    private val visibleWeb: Boolean = false,
    /** The tables this turn routes and names apps with. */
    private val knowledge: CatalogSnapshot,
    /**
     * The decision layers. In shadow mode they vote into the run log and the
     * policy still decides; nothing here changes what executes.
     */
    private val decisions: DecisionRuntime? = null,
    /** Stop once the turn has spent more than this; 0 disables the cap. */
    private val maxTokensPerTurn: Int = 0,
    /** Capture redacted frames for on-device VLM fallback even when cloud vision is off. */
    private val captureScreenshotForFallback: Boolean = false,
) {
    suspend fun run(
        runId: String,
        traceId: String,
        context: TurnContext,
        /** One line after each action, e.g. "Maps · step 2", for the live UI. */
        onProgress: ((String) -> Unit)? = null,
        /** Called before each step; Stop/Refresh handles a takeover. */
        beforeStep: suspend () -> StepGate = { StepGate.Proceed },
        isCancelled: () -> Boolean = { false },
    ): TurnResult {
        try {
            return executeLoop(runId, traceId, context, onProgress, beforeStep, isCancelled)
        } finally {
            policy.endRun(runId)
        }
    }

    private suspend fun executeLoop(
        runId: String,
        traceId: String,
        context: TurnContext,
        onProgress: ((String) -> Unit)?,
        beforeStep: suspend () -> StepGate,
        isCancelled: () -> Boolean,
    ): TurnResult {
        var observation = runCatching { device.observe() }.getOrNull()
        val targets = CatalogRoutes.targets(context.installedApps, context.platform, knowledge)
        val names = targets
            .filter { it.bundle.isNotBlank() }
            .associate { it.bundle.lowercase() to it.display }

        val records = mutableListOf<RunRecord>()
        val narration = mutableListOf<String>()
        val steps = mutableListOf<String>()
        val launched = mutableSetOf<String>()
        val functionResults = mutableListOf<com.hopa.contracts.turn.AppFunctionResult>()

        // What earlier steps did; the policy turns this into messages.
        val notes = mutableListOf<ModelMessage>()
        // Which policies answered a step: the receipt names the path from this.
        val used = mutableSetOf<String>()
        var usage = ModelUsage()
        var previousExecutionFailed = false
        var previousFailureReason: String? = null
        val actionScreenHashes = mutableListOf<String>()

        fun finish(answer: String, options: List<String> = emptyList(), error: HopaError? = null): TurnResult {
            return TurnResult(
                answer = answer,
                records = records,
                narration = narration,
                options = options,
                error = error,
                usage = usage,
                sources = used.toSet(),
                functionResults = functionResults,
            )
        }

        repeat(config.maxSteps) { step ->
            if (isCancelled()) {
                return finish("Stopped.")
            }
            when (beforeStep()) {
                StepGate.Stop -> {
                    return finish(
                        answer = "The turn was paused and not resumed.",
                        error = HopaError(ErrorCodes.BLOCKED, "takeover not resumed"),
                    )
                }

                StepGate.Refresh -> {
                    observation = runCatching { device.observe() }.getOrNull() ?: observation
                }

                StepGate.Proceed -> Unit
            }
            val frames = if (context.vision || captureScreenshotForFallback) {
                runCatching { device.screenshotForVision() }.getOrNull()?.let { bytes ->
                    listOf(java.util.Base64.getEncoder().encodeToString(bytes))
                }.orEmpty()
            } else {
                emptyList()
            }
            val currentScreenHash = observation?.let { ObservationHasher.hashOf(it) }
            val currentGeometry = observation?.let { obs ->
                obs.screenSize
                    .takeIf { it.width > 0 && it.height > 0 }
                    ?.let { size ->
                        DisplayGeometry(
                            width = size.width,
                            height = size.height,
                            rotationDegrees = obs.rotation * 90,
                        )
                    }
            }

            val outcome = ModelTelemetryScope.withTelemetry(
                ModelTelemetryContext(requestId = runId, stepIndex = step),
            ) {
                policy.decide(
                    DecisionInput(
                        context = context,
                        observation = observation,
                        step = step,
                        notes = notes.toList(),
                        webAvailable = webAvailable,
                        visibleWeb = visibleWeb,
                        screenshot = frames.firstOrNull(),
                        launchedApps = launched.toSet(),
                        previousExecutionFailed = previousExecutionFailed,
                        previousFailureReason = previousFailureReason,
                        screenHash = currentScreenHash,
                        displayGeometry = currentGeometry,
                        runId = runId,
                    ),
                )
            }
            usage = usage.plus(outcome.usage)
            if (maxTokensPerTurn > 0 && usage.totalTokens > maxTokensPerTurn) {
                return finish(
                    answer = "I stopped: this turn reached its $maxTokensPerTurn-token budget.",
                    error = HopaError(ErrorCodes.BUDGET, "per-turn token budget reached"),
                )
            }
            outcome.policy?.let { used += it }
            outcome.raw?.let { notes += ModelMessage("assistant", it) }

            when (val decision = outcome.decision) {
                is Decision.Failed -> return finish(
                    answer = "I could not decide the next step: ${decision.error.message}. " +
                        "Check the provider and the screen.",
                    error = decision.error,
                )

                Decision.NoPath -> return finish(
                    answer = "I could not find a safe next step on this screen, so I stopped.",
                    error = HopaError(ErrorCodes.BLOCKED, "no path for this screen"),
                )

                is Decision.Say -> return finish(decision.answer, error = decision.error)

                is Decision.Ask -> return finish(decision.answer, options = decision.options)

                is Decision.Act -> Unit
            }

            val requested = outcome.decision.action
            val screenText = observation?.let(screenRenderer::render).orEmpty()
            val action = MapsLink.rewrite(
                CalendarPayload.rewrite(
                    AddEventToTyped.rewrite(
                        requested,
                        context.goal,
                        screenText,
                        context.installedApps.map { it.packageName.lowercase() }.toSet(),
                    ),
                    context.goal,
                    screenText,
                ),
                context.goal,
            )
            // A model sentence written for the old action ("tap save") is wrong
            // once the code swaps in another action; let it answer after the result.
            val then = outcome.decision.then.takeIf { action == requested }

            // Every active layer votes here. The selected one applies only for
            // the classes the runtime allows, and only to change the step, never
            // the approval: a payment still goes through the gate.
            val run = decisions?.observe(
                runId = runId,
                step = step,
                action = action,
                screen = observation?.let(screenRenderer::render).orEmpty(),
                history = steps.toList(),
                goal = context.goal,
                candidates = listOf(ActionCandidate("proposed", action)),
            )
            val chosen = run?.decision
            if (chosen != null && decisions.appliesTo(ActionClass.of(action.kindOrNull()))) {
                when (chosen.verb) {
                    Verb.ACT -> Unit

                    Verb.VERIFY -> {
                        observation = runCatching { device.observe() }.getOrNull() ?: observation
                        observation?.let {
                            notes += ModelMessage("user", "LOOK AGAIN\n" + screenRenderer.render(it))
                        }
                        return@repeat
                    }

                    Verb.WAIT -> return finish("I am waiting: ${chosen.trace}")

                    Verb.ASK -> return finish("I need your go-ahead before this step. ${chosen.trace}")

                    Verb.ESCALATE -> return finish(
                        answer = "I need you to take over: ${chosen.trace}",
                        error = HopaError(ErrorCodes.BLOCKED, chosen.reason),
                    )
                }
            }

            val signature = "${action.kind}|${action.ref}|${action.text}|${action.app}|${action.x},${action.y}"
            val screenPair = "$signature|${currentScreenHash.orEmpty()}"

            fun recordAndCheckRepeat(): TurnResult? {
                if (action.kindOrNull() !in ActionKindRules.READ_ONLY) {
                    steps += signature
                    if (!currentScreenHash.isNullOrBlank()) {
                        actionScreenHashes += screenPair
                    }
                }
                if ((currentScreenHash.isNullOrBlank() && steps.count { it == signature } >= 3) ||
                    (!currentScreenHash.isNullOrBlank() && actionScreenHashes.count { it == screenPair } >= 3)
                ) {
                    // Tapping the same field forever is a failure, not progress.
                    return finish(
                        answer = "I kept repeating the same step, so I stopped. " +
                            "The screen did not react the way I expected.",
                        error = HopaError(ErrorCodes.BLOCKED, "repeated action: ${action.kind}"),
                    )
                }
                return null
            }

            if (action.kind == "ui.launch") {
                val app = action.app.orEmpty()
                val fgApp = observation?.app.orEmpty()
                val sameOrUnknownForeground = fgApp.isBlank() || fgApp.equals(app, ignoreCase = true)
                if (app.isNotEmpty() && sameOrUnknownForeground && !launched.add(app)) {
                    // The command already put this app in front: its answer is the
                    // turn, not a reason to ask again until the step limit.
                    if (then != null) {
                        return finish(then)
                    }
                    notes += ModelMessage(
                        "user",
                        "The app $app is already in the foreground. Do not launch it again; " +
                            "read SCREEN TREE and continue.",
                    )
                    previousExecutionFailed = true
                    previousFailureReason = "already_launched:$app"
                    recordAndCheckRepeat()?.let { return it }
                    return@repeat
                }
            }

            recordAndCheckRepeat()?.let { return it }
            if (isCancelled()) {
                return finish("Stopped.")
            }
            // A pinned run has no web surface: the off-screen browser would
            // load a page nobody can see. The prompt already says so, but a
            // model that ignores it must not borrow the hidden display.
            if (!webAvailable && action.kindOrNull() in WEB_ACTIONS) {
                notes += ModelMessage(
                    "user",
                    "There is no web surface in this run. Do not call web.navigate, " +
                        "web.read, web.click or web.type; act on the app in front or " +
                        "answer without the web.",
                )
                return@repeat
            }
            val before = observation ?: emptyObservation()
            val result = executor.execute(
                runId = runId,
                step = step,
                traceId = traceId,
                action = action,
                before = before,
            )
            records += result.record
            // A no is final. When the person declines an action the turn ends
            // here; carrying on would put the same payment question back on
            // screen for the next step. safety.md and CONTRIBUTING.md both say
            // a denied action stops the run and is never retried.
            if (result.record.error == ErrorCodes.REFUSED) {
                narration += RunNarrator.line(
                    action,
                    result.record.executed,
                    result.record.error,
                    names,
                )
                return finish(result.text.ifBlank { "I did not run that." })
            }
            val actionApp = action.app
            if (actionApp != null) {
                val label = names[actionApp.lowercase()] ?: actionApp
                onProgress?.invoke("$label \u00B7 step ${records.size}")
            }
            if (!result.record.executed && context.stopOnAppFailure) {
                val app = actionApp?.let { names[it.lowercase()] ?: it } ?: "the app"
                return finish(
                    answer = "Stopped at $app: " +
                        result.text.ifBlank { result.record.error ?: "the step failed" },
                    error = HopaError(ErrorCodes.DEVICE, result.record.error ?: "step failed"),
                )
            }
            if (action.kind == "ui.launch") {
                if (!result.record.executed) {
                    action.app?.takeIf { it.isNotBlank() }?.let { launched.remove(it) }
                }
                val handoff = Handoff.of(screenRenderer.render(before))
                if (!handoff.empty) {
                    notes += ModelMessage(
                        "user",
                        "HANDOFF from the previous app: ${handoff.line}. " +
                            "Use these facts; do not invent different ones.",
                    )
                }
            }
            if (action.kind == "app.function") {
                functionResults += com.hopa.contracts.turn.AppFunctionResult(
                    app = action.app.orEmpty(),
                    function = action.ref.orEmpty(),
                    status = if (result.record.executed) {
                        "ok"
                    } else {
                        "failed"
                    },
                    payload = result.text.take(MAX_FUNCTION_PAYLOAD),
                )
                val createdEvent = result.record.executed &&
                    action.ref.orEmpty().contains("createEvent", ignoreCase = true)
                notes += ModelMessage(
                    "user",
                    if (result.record.executed) {
                        "The typed call ${action.ref.orEmpty()} ran. Do not call it again. " +
                            (
                                if (createdEvent) {
                                    "The app created and saved the event; say it is on the " +
                                        "calendar and never ask the person to save it. "
                                } else {
                                    ""
                                }
                                ) +
                            "Answer in plain language using the payload above."
                    } else {
                        "The typed call ${action.ref.orEmpty()} failed: " +
                            result.text.ifBlank { result.record.error.orEmpty() } +
                            ". If the missing value is not in this conversation, do not " +
                            "retry; report the app's message in plain language."
                    },
                )
            }
            narration += RunNarrator.line(action, result.record.executed, result.record.error, names)
            previousExecutionFailed = !result.record.executed ||
                (action.kind == "ui.launch" && !result.record.verified)
            previousFailureReason = if (previousExecutionFailed) {
                result.record.error ?: if (action.kind == "ui.launch") "launch_unverified" else "step_failed"
            } else {
                null
            }
            observation = result.observation
            clock.sleep(config.settleMillis)
            notes += ModelMessage("user", screenRenderer.render(result.observation))
            if (result.text.isNotEmpty()) {
                notes += ModelMessage("user", result.text)
            }
            // The policy said this action finishes the goal: answer and stop -
            // but only when the action actually ran. A failed launch must not
            // keep the policy's success sentence.
            if (then != null) {
                if (!result.record.executed) {
                    return finish(
                        answer = "I did not run that. " +
                            result.text.ifBlank { "the step failed (${result.record.error})" },
                        error = HopaError(ErrorCodes.DEVICE, result.record.error ?: "step failed"),
                    )
                }
                return finish(then)
            }
        }

        if (isCancelled()) {
            return finish("Stopped.")
        }
        val final = policy.decide(
            DecisionInput(
                context = context,
                observation = observation,
                step = config.maxSteps,
                notes = notes.toList(),
                webAvailable = webAvailable,
                visibleWeb = visibleWeb,
                atStepLimit = true,
            ),
        )
        usage = usage.plus(final.usage)
        final.policy?.let { used += it }
        return when (val decision = final.decision) {
            is Decision.Say -> finish(decision.answer, error = decision.error)

            is Decision.Ask -> finish(decision.answer, options = decision.options)

            else -> finish(
                answer = "I stopped after ${config.maxSteps} steps.",
                error = HopaError(ErrorCodes.TIMEOUT, "step limit"),
            )
        }
    }

    private companion object {
        /** Enough for the card; the full JSON stays in the answer if needed. */
        const val MAX_FUNCTION_PAYLOAD = 800

        val WEB_ACTIONS = setOf(
            ActionKind.WEB_NAVIGATE,
            ActionKind.WEB_READ,
            ActionKind.WEB_CLICK,
            ActionKind.WEB_TYPE,
        )
    }

    private fun emptyObservation(): Observation = Observation(
        id = "obs-empty",
        timestamp = clock.nowMillis(),
        screenSize = ScreenSize(width = 0, height = 0),
        tree = ObservationNode(type = "root"),
    )
}
