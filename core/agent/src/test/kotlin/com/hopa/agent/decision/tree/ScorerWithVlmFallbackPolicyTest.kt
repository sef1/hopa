package com.hopa.agent.decision.tree

import com.hopa.agent.decision.Decision
import com.hopa.agent.decision.DecisionInput
import com.hopa.agent.decision.vlm.FallbackReason
import com.hopa.agent.decision.vlm.MaiUiConfig
import com.hopa.agent.decision.vlm.MaiUiDecisionPolicy
import com.hopa.contracts.model.ActionScorer
import com.hopa.contracts.model.ModelPort
import com.hopa.contracts.model.ModelReply
import com.hopa.contracts.model.ModelRequest
import com.hopa.contracts.model.ModelUsage
import com.hopa.contracts.telemetry.ModelRole
import com.hopa.contracts.telemetry.ModelRuntimeMetrics
import com.hopa.contracts.turn.TurnContext
import com.hopa.contracts.wire.Observation
import com.hopa.contracts.wire.ObservationNode
import com.hopa.contracts.wire.ScreenSize
import com.hopa.runlog.telemetry.JsonlModelTelemetryLogger
import com.hopa.runlog.telemetry.ModelCallTimer
import com.hopa.runlog.telemetry.TimedActionScorer
import com.hopa.runlog.telemetry.TimedModelPort
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.Base64

class ScorerWithVlmFallbackPolicyTest {

    private fun sampleScreen() = Observation(
        id = "screen-1",
        timestamp = 0L,
        screenSize = ScreenSize(1080, 2400),
        tree = ObservationNode(
            type = "root",
            children = listOf(
                ObservationNode(
                    ref = "n1",
                    type = "Button",
                    text = "Settings",
                    clickable = true,
                    bounds = listOf(0, 100, 300, 200),
                ),
                ObservationNode(
                    ref = "n2",
                    type = "Button",
                    text = "Gallery",
                    clickable = true,
                    bounds = listOf(0, 220, 300, 320),
                ),
            ),
        ),
    )

    @Test
    fun primary_hit_does_not_invoke_vlm_and_keeps_vlm_lazy() = runBlocking {
        var vlmCalled = false
        val logger = JsonlModelTelemetryLogger()
        val timer = ModelCallTimer(logger)
        val scorer = TimedActionScorer(
            delegate = ActionScorer { _, _, cands ->
                FloatArray(cands.size) { if (cands[it] == "click Settings") 8f else 0f }
            },
            timer = timer,
        )
        val policy = ScorerWithVlmFallbackPolicy(
            primary = TreeRankerDecisionPolicy(scorer = { scorer }),
            fallback = MaiUiDecisionPolicy(
                model = object : ModelPort {
                    override suspend fun complete(request: ModelRequest): ModelReply {
                        vlmCalled = true
                        return ModelReply("")
                    }
                },
                configProvider = { MaiUiConfig() },
            ),
        )

        val result = policy.decideWithRouting(
            DecisionInput(
                context = TurnContext(goal = "Open Settings"),
                observation = sampleScreen(),
                step = 1,
                screenshot = Base64.getEncoder().encodeToString(byteArrayOf(1, 2, 3)),
            ),
        )

        assertFalse(result.fallbackTriggered)
        assertFalse(vlmCalled)
        assertEquals("ui.tap", (result.outcome.decision as Decision.Act).action.kind)
        assertEquals(1, logger.records().size)
        assertEquals("primary_scorer", logger.records()[0].modelRole)
        assertFalse(logger.records()[0].fallbackTriggered)
    }

    @Test
    fun low_confidence_and_execution_failure_trigger_vlm_fallback() = runBlocking {
        val logger = JsonlModelTelemetryLogger()
        val timer = ModelCallTimer(logger)
        val scorer = TimedActionScorer(
            delegate = ActionScorer { _, _, cands -> FloatArray(cands.size) { 0f } },
            timer = timer,
        )
        val vlmPort = TimedModelPort(
            delegate = object : ModelPort {
                override suspend fun complete(request: ModelRequest): ModelReply = ModelReply(
                    text = "<thinking>Tap Settings</thinking>" +
                        """<tool_call>{"name":"mobile_use",""" +
                        """"arguments":{"action":"click","coordinate":[500,300]}}</tool_call>""",
                    usage = ModelUsage(promptTokens = 400, completionTokens = 20, totalTokens = 420),
                    telemetry = ModelRuntimeMetrics(
                        imagePreprocessMs = 5.0,
                        prefillMs = 180.0,
                        decodeMs = 310.0,
                        promptTokens = 400,
                        generatedTokens = 20,
                        tokensPerSec = 64.5,
                    ),
                )
            },
            timer = timer,
            modelNameProvider = { "MAI-UI-2B" },
            modelRole = ModelRole.FALLBACK_VLM,
            quantizationProvider = { "Q4_K_M" },
        )
        val policy = ScorerWithVlmFallbackPolicy(
            primary = TreeRankerDecisionPolicy(scorer = { scorer }),
            fallback = MaiUiDecisionPolicy(
                model = vlmPort,
                configProvider = { MaiUiConfig() },
            ),
        )
        val shot = Base64.getEncoder().encodeToString(byteArrayOf(7, 8, 9))

        val lowConf = policy.decideWithRouting(
            DecisionInput(
                context = TurnContext(goal = "Find flights"),
                observation = sampleScreen(),
                step = 1,
                screenshot = shot,
            ),
        )
        assertTrue(lowConf.fallbackTriggered)
        assertEquals(FallbackReason.LOW_CONFIDENCE, lowConf.fallbackReason)
        val act1 = lowConf.outcome.decision as Decision.Act
        assertEquals("ui.tap", act1.action.kind)
        assertEquals(540, act1.action.x)
        assertEquals(720, act1.action.y)

        val execFail = policy.decideWithRouting(
            DecisionInput(
                context = TurnContext(goal = "Find flights"),
                observation = sampleScreen(),
                step = 2,
                screenshot = shot,
                previousExecutionFailed = true,
                previousFailureReason = "launch_unverified",
            ),
        )
        assertTrue(execFail.fallbackTriggered)
        assertEquals(FallbackReason.PRIMARY_EXECUTION_FAILED, execFail.fallbackReason)

        val records = logger.records()
        assertEquals(3, records.size)
        assertEquals("primary_scorer", records[0].modelRole)
        assertEquals("fallback_vlm", records[1].modelRole)
        assertEquals("low_confidence", records[1].fallbackReason)
        assertEquals("fallback_vlm", records[2].modelRole)
        assertEquals("primary_execution_failed", records[2].fallbackReason)
    }
}
