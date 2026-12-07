package com.hopa.agent.decision.vlm

import com.hopa.agent.decision.Decision
import com.hopa.agent.decision.DecisionInput
import com.hopa.contracts.model.ModelPort
import com.hopa.contracts.model.ModelReply
import com.hopa.contracts.model.ModelRequest
import com.hopa.contracts.ports.InstalledApp
import com.hopa.contracts.turn.TurnContext
import com.hopa.contracts.wire.Observation
import com.hopa.contracts.wire.ObservationNode
import com.hopa.contracts.wire.ScreenSize
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.Base64

class MaiUiSlidingWindowAndSafetyTest {

    @Test
    fun sliding_window_caps_images_at_1_to_3_and_keeps_earlier_turns_as_text() {
        val history = (0..3).map { step ->
            MaiUiTrajectoryStep(
                stepIndex = step,
                thinking = "step $step plan",
                rawToolCallJson = """{"name":"mobile_use","arguments":{"action":"click","coordinate":[100,200]}}""",
                screenshotBase64 = "img-$step",
            )
        }
        val (messages, images) = MaiUiPrompt.buildWindow(
            goal = "Book flight",
            history = history,
            currentScreenshotBase64 = "img-4",
            maxImagesInContext = 2,
        )

        assertEquals(listOf("img-3", "img-4"), images)
        val assistantMsgs = messages.filter { it.role == "assistant" }
        assertEquals(4, assistantMsgs.size)
        assertTrue(assistantMsgs[0].content.contains("step 0 plan"))
        assertEquals(2, messages.count { it.content == "<__media__>" })
    }

    @Test
    fun tile_budget_scaler_aligns_dimensions_to_patch_grid() {
        val (w, h) = TileBudgetScaler.targetSize(
            width = 1440,
            height = 3120,
            minPixels = 256 * 32 * 32,
            maxPixels = 768 * 32 * 32,
            patchAlign = 32,
        )
        assertEquals(0, w % 32)
        assertEquals(0, h % 32)
        assertTrue(w * h <= 768 * 32 * 32)
        assertTrue(w * h >= 256 * 32 * 32)
    }

    @Test
    fun intercepts_ask_user_and_destructive_actions_and_detects_loops() = runBlocking {
        var replyText = "<thinking>Ask user</thinking>" +
            """<tool_call>{"name":"mobile_use","arguments":{"action":"ask_user","text":"Which city?"}}</tool_call>"""
        val vlm = object : ModelPort {
            override suspend fun complete(request: ModelRequest): ModelReply = ModelReply(text = replyText)
        }
        val policy = MaiUiDecisionPolicy(
            model = vlm,
            configProvider = { MaiUiConfig(maxSteps = 5, loopRepeatThreshold = 3) },
            deferConfirmationToExecutor = false,
        )
        val shot = Base64.getEncoder().encodeToString(byteArrayOf(1, 2, 3, 4))
        val obs = Observation(
            id = "obs1",
            timestamp = 0L,
            screenSize = ScreenSize(1080, 2400),
            tree = ObservationNode(type = "root"),
            text = "Checkout Total $25.00 Pay",
        )
        val input = DecisionInput(
            context = TurnContext(
                goal = "Pay order",
                installedApps = listOf(InstalledApp("com.example.shop", "Shop")),
            ),
            observation = obs,
            step = 0,
            screenshot = shot,
            screenHash = "hash-same",
        )

        val askOutcome = policy.decideWithReason(input, FallbackReason.LOW_CONFIDENCE)
        assertTrue(askOutcome.decision is Decision.Ask)
        assertEquals("Which city?", (askOutcome.decision as Decision.Ask).answer)

        // Destructive payment click intercepted when confirmationHook declines/absent
        replyText = "<thinking>Tap Pay button</thinking>" +
            """<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[500,800]}}</tool_call>"""
        val payOutcome = policy.decideWithReason(input.copy(step = 1), FallbackReason.LOW_CONFIDENCE)
        assertTrue(payOutcome.decision is Decision.Ask)

        // Loop detection aborts when same non-destructive action repeats on unchanged screenHash
        policy.reset()
        replyText = "<thinking>Open Settings</thinking>" +
            """<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[120,240]}}</tool_call>"""
        val safeObs = obs.copy(text = "Home Screen")
        val safeInput = input.copy(context = TurnContext(goal = "Open Settings"), observation = safeObs)
        assertTrue(
            policy.decideWithReason(safeInput.copy(step = 0), FallbackReason.LOW_CONFIDENCE).decision is Decision.Act,
        )
        assertTrue(
            policy.decideWithReason(safeInput.copy(step = 1), FallbackReason.LOW_CONFIDENCE).decision is Decision.Act,
        )
        val third = policy.decideWithReason(safeInput.copy(step = 2), FallbackReason.LOW_CONFIDENCE)
        assertTrue(third.decision is Decision.Say)
        assertTrue((third.decision as Decision.Say).answer.contains("repeated"))
    }

    @Test
    fun long_trajectory_past_10_steps_keeps_single_run_and_isolates_runs() = runBlocking {
        val seenRequests = mutableListOf<ModelRequest>()
        val vlm = object : ModelPort {
            override suspend fun complete(request: ModelRequest): ModelReply {
                seenRequests += request
                val coord = 100 + seenRequests.size
                return ModelReply(
                    text = "<thinking>step ${seenRequests.size} tap</thinking>" +
                        """<tool_call>{"name":"mobile_use","arguments":""" +
                        """{"action":"click","coordinate":[$coord,300]}}</tool_call>""",
                )
            }
        }
        val customPreprocessor = object : MaiUiImagePreprocessor {
            override fun preprocess(imageBytes: ByteArray, config: MaiUiConfig): PreprocessedImage = PreprocessedImage(
                base64 = Base64.getEncoder().encodeToString(imageBytes),
                mimeType = "image/png",
                originalWidth = 1080,
                originalHeight = 2400,
                scaledWidth = 512,
                scaledHeight = 896,
                preprocessMs = 14.5,
            )
        }
        val policy = MaiUiDecisionPolicy(
            model = vlm,
            configProvider = { MaiUiConfig(maxSteps = 25, loopRepeatThreshold = 3, maxHistoryImages = 2) },
            preprocessor = customPreprocessor,
            deferConfirmationToExecutor = false,
        )
        val shot = Base64.getEncoder().encodeToString(byteArrayOf(7, 8, 9))
        val obs = Observation(
            id = "obs-long",
            timestamp = 0L,
            screenSize = ScreenSize(1080, 2400),
            tree = ObservationNode(type = "root"),
            text = "Settings",
        )

        // Steps 0..11 under run-long-1 must stay in the same bucket across step 10 boundary.
        for (stepIdx in 0..11) {
            val out = policy.decideWithReason(
                DecisionInput(
                    context = TurnContext(goal = "Open Settings"),
                    observation = obs,
                    step = stepIdx,
                    runId = "run-long-1",
                    screenshot = shot,
                    screenHash = "h-$stepIdx",
                ),
                FallbackReason.LOW_CONFIDENCE,
            )
            assertTrue(out.decision is Decision.Act)
        }
        val step11Req = seenRequests[11]
        assertEquals(14.5, step11Req.preprocessMs)
        assertEquals(11, step11Req.messages.count { it.role == "assistant" })
        assertTrue(step11Req.messages.any { it.role == "assistant" && it.content.contains("step 1 tap") })

        // Distinct runId with identical goal starts cleanly with zero leaked history.
        val concurrentOut = policy.decideWithReason(
            DecisionInput(
                context = TurnContext(goal = "Open Settings"),
                observation = obs,
                step = 0,
                runId = "run-other",
                screenshot = shot,
                screenHash = "h-0",
            ),
            FallbackReason.LOW_CONFIDENCE,
        )
        assertTrue(concurrentOut.decision is Decision.Act)
        assertEquals(0, seenRequests[12].messages.count { it.role == "assistant" })

        // endRun clears trajectory and loop-detection counters so same runId starts fresh.
        policy.endRun("run-long-1")
        policy.endRun("run-other")
        val afterEndOut = policy.decideWithReason(
            DecisionInput(
                context = TurnContext(goal = "Open Settings"),
                observation = obs,
                step = 0,
                runId = "run-long-1",
                screenshot = shot,
                screenHash = "h-0",
            ),
            FallbackReason.LOW_CONFIDENCE,
        )
        assertTrue(afterEndOut.decision is Decision.Act)
        assertEquals(0, seenRequests[13].messages.count { it.role == "assistant" })
    }
}
