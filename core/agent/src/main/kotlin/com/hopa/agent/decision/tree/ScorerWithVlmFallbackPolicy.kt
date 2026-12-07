package com.hopa.agent.decision.tree

import com.hopa.agent.decision.Decision
import com.hopa.agent.decision.DecisionInput
import com.hopa.agent.decision.DecisionOutcome
import com.hopa.agent.decision.DecisionPolicy
import com.hopa.agent.decision.vlm.FallbackReason
import com.hopa.agent.decision.vlm.MaiUiConfig
import com.hopa.agent.decision.vlm.MaiUiDecisionPolicy
import com.hopa.contracts.telemetry.ModelTelemetryContext
import com.hopa.runlog.telemetry.ModelTelemetryScope

/**
 * Primary `mmbert` / `sef1` decision policy with automatic fallback to
 * quantized `MAI-UI-2B` when:
 *  1. `mmbert` confidence or margin falls below configured thresholds,
 *  2. no matching app/action is resolved by the primary scorer, or
 *  3. primary app activation failed or the task requires multi-step in-app UI
 *     navigation beyond the primary scorer's window.
 */
class ScorerWithVlmFallbackPolicy(
    private val primary: TreeRankerDecisionPolicy,
    private val fallback: MaiUiDecisionPolicy?,
    private val configProvider: () -> MaiUiConfig = { MaiUiConfig() },
    private val fallbackEnabled: suspend () -> Boolean = { fallback != null },
    private val onRoute: (String) -> Unit = {},
) : DecisionPolicy {
    override val name: String = "tree+mai-ui-2b"

    data class RoutingDecision(
        val outcome: DecisionOutcome,
        val fallbackTriggered: Boolean,
        val fallbackReason: FallbackReason?,
    )

    override suspend fun decide(input: DecisionInput): DecisionOutcome = decideWithRouting(input).outcome

    override fun endRun(runId: String) {
        primary.endRun(runId)
        fallback?.endRun(runId)
    }

    suspend fun decideWithRouting(input: DecisionInput): RoutingDecision {
        val cfg = configProvider()
        val canFallback = fallback != null && runCatching { fallbackEnabled() }.getOrDefault(false)

        if (cfg.fallbackOnPrimaryAppFailure && input.previousExecutionFailed) {
            return invokeFallback(input, FallbackReason.PRIMARY_EXECUTION_FAILED, canFallback)
        }

        if (cfg.fallbackOnMultiStepUi && input.step > cfg.primaryMaxStepForSingleShot) {
            return invokeFallback(input, FallbackReason.MULTI_STEP_NAVIGATION, canFallback)
        }

        val baseCtx = (ModelTelemetryScope.current() ?: ModelTelemetryContext()).copy(
            stepIndex = input.step,
            fallbackTriggered = false,
            fallbackReason = null,
        )
        val eval = ModelTelemetryScope.withTelemetry(baseCtx) {
            primary.evaluate(input)
        }

        if (eval.outcome.decision !is Decision.NoPath) {
            onRoute("primary:${eval.topCandidate ?: "act"} p=${eval.topProbability}")
            return RoutingDecision(
                outcome = eval.outcome,
                fallbackTriggered = false,
                fallbackReason = null,
            )
        }

        val reason = mapMissReason(eval.missReason, cfg)
        if (reason == null || !canFallback) {
            return RoutingDecision(
                outcome = eval.outcome,
                fallbackTriggered = false,
                fallbackReason = reason,
            )
        }

        return invokeFallback(input, reason, canFallback)
    }

    private suspend fun invokeFallback(
        input: DecisionInput,
        reason: FallbackReason,
        canFallback: Boolean,
    ): RoutingDecision {
        val vlm = fallback
        if (!canFallback || vlm == null) {
            return RoutingDecision(
                outcome = DecisionOutcome(Decision.NoPath, policy = name),
                fallbackTriggered = false,
                fallbackReason = reason,
            )
        }
        onRoute("fallback:${reason.wire} step=${input.step}")
        val outcome = vlm.decideWithReason(input, reason)
        return RoutingDecision(
            outcome = outcome,
            fallbackTriggered = true,
            fallbackReason = reason,
        )
    }

    private fun mapMissReason(missReason: String?, cfg: MaiUiConfig): FallbackReason? = when (missReason) {
        "low_confidence" -> FallbackReason.LOW_CONFIDENCE
        "low_margin" -> FallbackReason.LOW_MARGIN
        "no_finite_scores" -> if (cfg.fallbackOnUnresolvedAction) FallbackReason.UNRESOLVED_ACTION else null
        "scorer_unavailable", "scorer_timeout_or_error", "incomplete_scores" -> FallbackReason.SCORER_UNAVAILABLE
        "step_beyond_primary_window" -> if (cfg.fallbackOnMultiStepUi) FallbackReason.MULTI_STEP_NAVIGATION else null
        "unresolved_action", "empty_type_payload", "typing_not_requested",
        "insufficient_candidates", "risky_action", "no_observation",
        -> if (cfg.fallbackOnUnresolvedAction) FallbackReason.UNRESOLVED_ACTION else null
        else -> null
    }
}
