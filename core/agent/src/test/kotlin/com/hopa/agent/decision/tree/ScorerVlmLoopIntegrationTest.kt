package com.hopa.agent.decision.tree

import com.hopa.agent.action.ActionExecutor
import com.hopa.agent.action.ApprovalPolicy
import com.hopa.agent.decision.vlm.MaiUiConfig
import com.hopa.agent.decision.vlm.MaiUiDecisionPolicy
import com.hopa.agent.loop.AgentLoop
import com.hopa.agent.loop.LoopConfig
import com.hopa.catalog.data.ApprovalPolicyData
import com.hopa.catalog.store.CatalogSnapshot
import com.hopa.contracts.approval.ApprovalGateway
import com.hopa.contracts.approval.ApprovalRequest
import com.hopa.contracts.model.ActionScorer
import com.hopa.contracts.model.ModelPort
import com.hopa.contracts.model.ModelReply
import com.hopa.contracts.model.ModelRequest
import com.hopa.contracts.model.ModelUsage
import com.hopa.contracts.ports.Clock
import com.hopa.contracts.ports.DevicePort
import com.hopa.contracts.ports.InstalledApp
import com.hopa.contracts.telemetry.ModelRole
import com.hopa.contracts.telemetry.ModelRuntimeMetrics
import com.hopa.contracts.turn.TurnContext
import com.hopa.contracts.wire.Observation
import com.hopa.contracts.wire.ObservationNode
import com.hopa.contracts.wire.ScreenSize
import com.hopa.runlog.record.RunRecordFactory
import com.hopa.runlog.store.InMemoryRunRecorder
import com.hopa.runlog.telemetry.JsonlModelTelemetryLogger
import com.hopa.runlog.telemetry.ModelCallTimer
import com.hopa.runlog.telemetry.TimedActionScorer
import com.hopa.runlog.telemetry.TimedModelPort
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Dry-run end-to-end integration test driving `AgentLoop` + `ActionExecutor`
 * across:
 *   Step 0 -> `mmbert` scorer confident hit (`click Flights`)
 *   Step 1 -> `mmbert` low-confidence miss -> `MAI-UI-2B` fallback (`type` search)
 *   Step 2 -> `MAI-UI-2B` `answer` completion
 * Prints structured JSONL model timing & response logs.
 */
class ScorerVlmLoopIntegrationTest {

    @Test
    fun dry_run_full_loop_emits_unified_timing_and_response_logs() = runBlocking {
        val printedLines = mutableListOf<String>()
        val logger = JsonlModelTelemetryLogger(onLine = { line ->
            printedLines += line
            println("[TELEMETRY] $line")
        })
        val timer = ModelCallTimer(logger)

        var stepStage = 0
        val device = object : DevicePort {
            override suspend fun observe(): Observation = when (stepStage) {
                0 -> Observation(
                    id = "obs-0",
                    timestamp = 1L,
                    screenSize = ScreenSize(1080, 2400),
                    app = "com.hopa.launcher",
                    tree = ObservationNode(
                        type = "root",
                        children = listOf(
                            ObservationNode(
                                ref = "n1",
                                type = "Button",
                                text = "Flights",
                                clickable = true,
                                bounds = listOf(100, 300, 400, 400),
                            ),
                            ObservationNode(
                                ref = "n2",
                                type = "Button",
                                text = "Notes",
                                clickable = true,
                                bounds = listOf(100, 450, 400, 550),
                            ),
                        ),
                    ),
                )
                1 -> Observation(
                    id = "obs-1",
                    timestamp = 2L,
                    screenSize = ScreenSize(1080, 2400),
                    app = "com.example.flights",
                    tree = ObservationNode(
                        type = "root",
                        children = listOf(
                            ObservationNode(
                                ref = "e1",
                                type = "EditText",
                                text = "Destination",
                                clickable = true,
                                bounds = listOf(80, 200, 980, 300),
                            ),
                            ObservationNode(
                                ref = "b1",
                                type = "Button",
                                text = "Search",
                                clickable = true,
                                bounds = listOf(80, 340, 980, 440),
                            ),
                        ),
                    ),
                )
                else -> Observation(
                    id = "obs-2",
                    timestamp = 3L,
                    screenSize = ScreenSize(1080, 2400),
                    app = "com.example.flights",
                    text = "Flight LY315 TLV -> LHR $420",
                    tree = ObservationNode(
                        type = "root",
                        children = listOf(ObservationNode(ref = "t1", type = "TextView", text = "LY315 $420")),
                    ),
                )
            }

            override suspend fun tap(ref: String?, x: Int?, y: Int?) {
                stepStage = 1
            }

            override suspend fun type(text: String, ref: String?) {
                stepStage = 2
            }

            override suspend fun swipe(fromX: Int, fromY: Int, toX: Int, toY: Int, velocity: Int) = Unit
            override suspend fun pressBack() = Unit
            override suspend fun pressHome() = Unit
            override suspend fun launch(packageName: String) {
                stepStage = 1
            }

            override suspend fun stop(packageName: String) = Unit
            override suspend fun foreground(): String = "com.example.flights"
            override suspend fun screenshot(): ByteArray = byteArrayOf(1, 2, 3, 4)
            override suspend fun screenshotForVision(): ByteArray = screenshot()
            override suspend fun apps(): List<InstalledApp> = listOf(
                InstalledApp("com.example.flights", "Flights"),
            )
        }

        val scorer = TimedActionScorer(
            delegate = ActionScorer { _, _, cands ->
                if (stepStage == 0) {
                    FloatArray(cands.size) { if (cands[it] == "click Flights") 9f else 0f }
                } else {
                    FloatArray(cands.size) { 0f }
                }
            },
            timer = timer,
        )

        var vlmCalls = 0
        val vlmPort = TimedModelPort(
            delegate = object : ModelPort {
                override suspend fun complete(request: ModelRequest): ModelReply {
                    vlmCalls++
                    return if (vlmCalls == 1) {
                        ModelReply(
                            text = "<thinking>Enter London</thinking>" +
                                """<tool_call>{"name":"mobile_use",""" +
                                """"arguments":{"action":"type","text":"London"}}</tool_call>""",
                            usage = ModelUsage(promptTokens = 512, completionTokens = 24, totalTokens = 536),
                            telemetry = ModelRuntimeMetrics(
                                imagePreprocessMs = 11.4,
                                prefillMs = 240.0,
                                decodeMs = 420.0,
                                promptTokens = 512,
                                generatedTokens = 24,
                                tokensPerSec = 57.14,
                            ),
                        )
                    } else {
                        ModelReply(
                            text = "<thinking>Flight LY315 visible</thinking>" +
                                """<tool_call>{"name":"mobile_use","arguments":""" +
                                """{"action":"answer","text":"Found flight LY315 TLV to LHR for $420."}}""" +
                                "</tool_call>",
                            usage = ModelUsage(promptTokens = 540, completionTokens = 30, totalTokens = 570),
                            telemetry = ModelRuntimeMetrics(
                                imagePreprocessMs = 10.8,
                                prefillMs = 255.0,
                                decodeMs = 490.0,
                                promptTokens = 540,
                                generatedTokens = 30,
                                tokensPerSec = 61.22,
                            ),
                        )
                    }
                }
            },
            timer = timer,
            modelNameProvider = { "MAI-UI-2B" },
            modelRole = ModelRole.FALLBACK_VLM,
            quantizationProvider = { "Q4_K_M" },
        )

        val primary = TreeRankerDecisionPolicy(
            scorer = { scorer },
            firstStep = 0,
            lastStep = 3,
        )
        val fallback = MaiUiDecisionPolicy(
            model = vlmPort,
            configProvider = { MaiUiConfig(maxSteps = 6) },
        )
        val policy = ScorerWithVlmFallbackPolicy(primary = primary, fallback = fallback)

        val clock = object : Clock {
            var t = 1000L
            override fun nowMillis(): Long = t++
            override suspend fun sleep(millis: Long) = Unit
        }
        val recorder = InMemoryRunRecorder()
        val executor = ActionExecutor(
            device = device,
            browser = null,
            system = null,
            sandbox = null,
            policy = { ApprovalPolicy(autonomous = true) },
            approval = object : ApprovalGateway {
                override suspend fun approve(request: ApprovalRequest): Boolean = true
            },
            recorder = recorder,
            factory = RunRecordFactory(clock),
            clock = clock,
        )
        val loop = AgentLoop(
            policy = policy,
            device = device,
            executor = executor,
            recorder = recorder,
            clock = clock,
            config = LoopConfig(maxSteps = 6, settleMillis = 0),
            knowledge = CatalogSnapshot("test", emptyList(), emptyList(), ApprovalPolicyData, emptyList()),
            captureScreenshotForFallback = true,
        )

        val result = loop.run(
            runId = "dry-run-001",
            traceId = "trace-001",
            context = TurnContext(goal = "Search flights to London"),
        )

        assertEquals("Found flight LY315 TLV to LHR for \$420.", result.answer)
        assertEquals(2, result.records.size)
        assertEquals("ui.tap", result.records[0].action.kind)
        assertEquals("ui.type", result.records[1].action.kind)
        assertTrue(recorder.verify("dry-run-001"))

        val records = logger.records()
        assertEquals(5, records.size)
        assertEquals("primary_scorer", records[0].modelRole)
        assertEquals("primary_scorer", records[1].modelRole)
        assertEquals("fallback_vlm", records[2].modelRole)
        assertEquals("low_confidence", records[2].fallbackReason)
        assertEquals("primary_scorer", records[3].modelRole)
        assertEquals("fallback_vlm", records[4].modelRole)
        assertEquals(5, printedLines.size)
    }
}
