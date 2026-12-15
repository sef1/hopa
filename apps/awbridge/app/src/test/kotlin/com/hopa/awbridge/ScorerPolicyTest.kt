package com.hopa.awbridge

import com.hopa.agent.action.ActionExecutor
import com.hopa.agent.action.ApprovalPolicy
import com.hopa.agent.decision.Decision
import com.hopa.agent.decision.DecisionInput
import com.hopa.contracts.error.ErrorCodes
import com.hopa.contracts.model.ModelMessage
import com.hopa.contracts.ports.DevicePort
import com.hopa.contracts.ports.InstalledApp
import com.hopa.contracts.turn.TurnContext
import com.hopa.contracts.wire.Action
import com.hopa.contracts.wire.Observation
import com.hopa.contracts.wire.ObservationNode
import com.hopa.contracts.wire.ScreenSize
import com.hopa.runlog.record.RunRecordFactory
import com.hopa.runlog.store.InMemoryRunRecorder
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import kotlinx.serialization.json.put
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.io.PrintStream
import kotlin.concurrent.thread

class ScorerPolicyTest {

    private fun startMockRpc(handler: (String, JsonObject) -> JsonObject): Pair<RpcChannel, Thread> {
        val bridgeOut = PipedOutputStream()
        val peerIn = PipedInputStream(bridgeOut)
        val peerOut = PipedOutputStream()
        val bridgeIn = PipedInputStream(peerOut)
        val json = Json { ignoreUnknownKeys = true }

        val server = thread(isDaemon = true) {
            val reader = peerIn.bufferedReader(Charsets.UTF_8)
            val writer = PrintStream(peerOut, true, "UTF-8")
            while (true) {
                val line = reader.readLine() ?: break
                val msg = json.parseToJsonElement(line).jsonObject
                if (msg["event"] != null) continue
                val id = msg["id"]!!.jsonPrimitive.long
                val method = msg["method"]!!.jsonPrimitive.content
                val params = msg["params"]?.jsonObject ?: JsonObject(emptyMap())
                val result = handler(method, params)
                val reply = buildJsonObject {
                    put("id", id)
                    put("result", result)
                }
                writer.println(json.encodeToString(JsonObject.serializer(), reply))
                writer.flush()
            }
        }
        return RpcChannel(bridgeIn.bufferedReader(Charsets.UTF_8), PrintStream(bridgeOut, true, "UTF-8")) to server
    }

    private fun sampleObservation(): Observation = Observation(
        id = "obs-1",
        timestamp = 0L,
        screenSize = ScreenSize(1080, 2400),
        tree = ObservationNode(type = "root"),
        text = "Launcher",
    )

    @Test
    fun malformed_scorer_count_routes_to_vlm_fallback_and_resolves_open_package_from_device_apps() = runBlocking {
        val methodsCalled = mutableListOf<String>()
        val (rpc, server) = startMockRpc { method, _ ->
            methodsCalled += method
            when (method) {
                "scorer.rank" -> buildJsonObject {
                    // Wrong array length vs candidate count
                    put("scores", buildJsonArray { add(JsonPrimitive(0.5)) })
                }
                "vlm.decide" -> buildJsonObject {
                    put(
                        "raw_response",
                        "<thinking>Open Settings</thinking>" +
                            """<tool_call>{"name":"mobile_use","arguments":{"action":"open","text":"Settings"}}</tool_call>""",
                    )
                }
                "device.apps" -> buildJsonObject {
                    put(
                        "apps",
                        buildJsonArray {
                            add(
                                buildJsonObject {
                                    put("package", "com.android.settings")
                                    put("label", "Settings")
                                },
                            )
                        },
                    )
                }
                else -> JsonObject(emptyMap())
            }
        }

        val policy = ScorerPolicy(rpc = rpc, fallbackEnabled = true)
        val outcome = policy.decide(
            DecisionInput(
                context = TurnContext(goal = "Open Settings", installedApps = emptyList()),
                observation = sampleObservation(),
                step = 0,
            ),
        )
        server.join(200)

        assertEquals("mai-ui-2b", outcome.policy)
        assertTrue(outcome.decision is Decision.Act)
        val action = (outcome.decision as Decision.Act).action
        assertEquals("ui.launch", action.kind)
        assertEquals("com.android.settings", action.app)
        assertEquals(listOf("scorer.rank", "vlm.decide", "device.apps"), methodsCalled)
    }

    @Test
    fun malformed_scorer_count_throws_when_fallback_disabled() {
        val (rpc, server) = startMockRpc { method, _ ->
            when (method) {
                "scorer.rank" -> buildJsonObject {
                    put("scores", buildJsonArray { add(JsonPrimitive(0.5)) })
                }
                else -> JsonObject(emptyMap())
            }
        }
        val policy = ScorerPolicy(rpc = rpc, fallbackEnabled = false)
        assertThrows(IllegalArgumentException::class.java) {
            runBlocking {
                policy.decide(
                    DecisionInput(
                        context = TurnContext(goal = "Open Settings"),
                        observation = sampleObservation(),
                        step = 0,
                    ),
                )
            }
        }
        server.join(200)
    }

    @Test
    fun scorer_fallback_directive_without_scores_routes_to_vlm() = runBlocking {
        val methodsCalled = mutableListOf<String>()
        val (rpc, server) = startMockRpc { method, _ ->
            methodsCalled += method
            when (method) {
                "scorer.rank" -> buildJsonObject {
                    put("fallback", JsonPrimitive(true))
                    put("fallback_reason", JsonPrimitive("scorer_unavailable"))
                }
                "vlm.decide" -> buildJsonObject {
                    put(
                        "raw_response",
                        "<thinking>Tap Wi-Fi</thinking>" +
                            """<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[500,500]}}</tool_call>""",
                    )
                }
                else -> JsonObject(emptyMap())
            }
        }
        val policy = ScorerPolicy(rpc = rpc, fallbackEnabled = true)
        val outcome = policy.decide(
            DecisionInput(
                context = TurnContext(goal = "Turn wifi off", installedApps = emptyList()),
                observation = sampleObservation(),
                step = 0,
            ),
        )
        server.join(200)
        assertEquals("mai-ui-2b", outcome.policy)
        assertTrue(outcome.decision is Decision.Act)
        assertEquals(listOf("scorer.rank", "vlm.decide", "device.apps"), methodsCalled)
    }

    @Test
    fun vlm_stop_with_confirmation_returns_ask() = runBlocking {
        val (rpc, server) = startMockRpc { method, _ ->
            when (method) {
                "scorer.rank" -> buildJsonObject {
                    put("fallback", JsonPrimitive(true))
                    put("fallback_reason", JsonPrimitive("scorer_unavailable"))
                }
                "vlm.decide" -> buildJsonObject {
                    put("stop", JsonPrimitive(true))
                    put("confirmation_required", JsonPrimitive(true))
                    put("reason", JsonPrimitive("ask_user"))
                    put("question", JsonPrimitive("Which contact?"))
                }
                else -> JsonObject(emptyMap())
            }
        }
        val policy = ScorerPolicy(rpc = rpc, fallbackEnabled = true)
        val outcome = policy.decide(
            DecisionInput(
                context = TurnContext(goal = "Add contact"),
                observation = sampleObservation(),
                step = 0,
            ),
        )
        server.join(200)
        assertTrue(outcome.decision is Decision.Ask)
        assertEquals("Which contact?", (outcome.decision as Decision.Ask).answer)
    }

    @Test
    fun vlm_stop_without_confirmation_returns_say() = runBlocking {
        val (rpc, server) = startMockRpc { method, _ ->
            when (method) {
                "scorer.rank" -> buildJsonObject {
                    put("fallback", JsonPrimitive(true))
                    put("fallback_reason", JsonPrimitive("scorer_unavailable"))
                }
                "vlm.decide" -> buildJsonObject {
                    put("stop", JsonPrimitive(true))
                    put("reason", JsonPrimitive("vlm_loop_detected"))
                }
                else -> JsonObject(emptyMap())
            }
        }
        val policy = ScorerPolicy(rpc = rpc, fallbackEnabled = true)
        val outcome = policy.decide(
            DecisionInput(
                context = TurnContext(goal = "Turn wifi off"),
                observation = sampleObservation(),
                step = 0,
            ),
        )
        server.join(200)
        assertTrue(outcome.decision is Decision.Say)
        assertEquals(
            "MAI-UI-2B repeated the same action on an unchanged screen; stopping.",
            (outcome.decision as Decision.Say).answer,
        )
    }

    @Test
    fun vlm_system_button_enter_and_menu_route_to_ui_key_actions() = runBlocking {
        for (button in listOf("enter", "menu")) {
            val (rpc, server) = startMockRpc { method, _ ->
                when (method) {
                    "scorer.rank" -> buildJsonObject {
                        put("fallback", JsonPrimitive(true))
                        put("fallback_reason", JsonPrimitive("scorer_unavailable"))
                    }
                    "vlm.decide" -> buildJsonObject {
                        put(
                            "raw_response",
                            "<thinking>Press $button</thinking>" +
                                """<tool_call>{"name":"mobile_use","arguments":{"action":"system_button","button":"$button"}}</tool_call>""",
                        )
                    }
                    "device.apps" -> buildJsonObject { put("apps", buildJsonArray {}) }
                    else -> JsonObject(emptyMap())
                }
            }
            val policy = ScorerPolicy(rpc = rpc, fallbackEnabled = true)
            val outcome = policy.decide(
                DecisionInput(
                    context = TurnContext(goal = "Submit or open menu"),
                    observation = sampleObservation(),
                    step = 0,
                ),
            )
            server.join(200)
            assertTrue(outcome.decision is Decision.Act, "expected Act for $button, got ${outcome.decision}")
            val action = (outcome.decision as Decision.Act).action
            assertEquals("ui.key", action.kind)
            assertEquals(button, action.text)
        }
    }

    @Test
    fun rpc_device_press_key_sends_device_key_rpc_for_enter_and_menu() = runBlocking {
        val sent = mutableListOf<Pair<String, String?>>()
        val (rpc, server) = startMockRpc { method, params ->
            sent += method to params["key"]?.jsonPrimitive?.content
            JsonObject(emptyMap())
        }
        val device = RpcDevice(rpc)
        device.pressKey("enter")
        device.pressKey("menu")
        server.join(200)

        assertEquals(listOf("device.key" to "enter", "device.key" to "menu"), sent)
    }

    @Test
    fun vlm_honors_structured_action_ref_and_pixel_coords_with_raw_fallback() = runBlocking {
        var lastVlmParams: JsonObject? = null
        val (rpc, server) = startMockRpc { method, params ->
            when (method) {
                "scorer.rank" -> buildJsonObject {
                    put("fallback", JsonPrimitive(true))
                    put("fallback_reason", JsonPrimitive("unresolved_action"))
                }
                "vlm.decide" -> {
                    lastVlmParams = params
                    buildJsonObject {
                        put("thinking", JsonPrimitive("Type expense name"))
                        put(
                            "action",
                            buildJsonObject {
                                put("action", JsonPrimitive("type"))
                                put("text", JsonPrimitive("Coffee"))
                                put("ref", JsonPrimitive("i3"))
                            },
                        )
                        // Deliberately empty raw_response to verify structured action works directly.
                        put("raw_response", JsonPrimitive(""))
                    }
                }
                else -> JsonObject(emptyMap())
            }
        }
        val policy = ScorerPolicy(rpc = rpc, fallbackEnabled = true)
        val outcome = policy.decide(
            DecisionInput(
                context = TurnContext(goal = "Add expense", installedApps = listOf(InstalledApp("com.app", "App"))),
                observation = sampleObservation(),
                step = 1,
                launchedApps = setOf("com.app"),
                previousFailureReason = "already_launched:com.app",
                notes = listOf(ModelMessage("user", "The app com.app is already in the foreground.")),
            ),
        )
        server.join(200)

        assertTrue(outcome.decision is Decision.Act)
        val action = (outcome.decision as Decision.Act).action
        assertEquals("ui.type", action.kind)
        assertEquals("Coffee", action.text)
        assertEquals("i3", action.ref)
        assertEquals("already_launched:com.app", lastVlmParams?.get("previous_failure_reason")?.jsonPrimitive?.content)
        assertTrue(lastVlmParams?.get("note")?.jsonPrimitive?.content?.contains("already in the foreground") == true)
    }

    @Test
    fun vlm_falls_back_to_raw_response_when_structured_action_is_incomplete() = runBlocking {
        val (rpc, server) = startMockRpc { method, _ ->
            when (method) {
                "scorer.rank" -> buildJsonObject {
                    put("fallback", JsonPrimitive(true))
                    put("fallback_reason", JsonPrimitive("unresolved_action"))
                }
                "vlm.decide" -> buildJsonObject {
                    put(
                        "action",
                        buildJsonObject {
                            // Missing required text -> falls back to raw_response
                            put("action", JsonPrimitive("open"))
                        },
                    )
                    put(
                        "raw_response",
                        "<thinking>Tap button</thinking>" +
                            """<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[500,500]}}</tool_call>""",
                    )
                }
                else -> JsonObject(emptyMap())
            }
        }
        val policy = ScorerPolicy(rpc = rpc, fallbackEnabled = true)
        val outcome = policy.decide(
            DecisionInput(
                context = TurnContext(goal = "Tap", installedApps = listOf(InstalledApp("com.app", "App"))),
                observation = sampleObservation(),
                step = 0,
            ),
        )
        server.join(200)

        assertTrue(outcome.decision is Decision.Act)
        val action = (outcome.decision as Decision.Act).action
        assertEquals("ui.tap", action.kind)
        assertEquals(540, action.x)
        assertEquals(1200, action.y)
    }

    @Test
    fun auto_approve_allows_payment_screen_actions_while_default_stays_fail_closed() = runBlocking {
        val defaultCmd = Json.parseToJsonElement("""{"cmd":"run","goal":"Add expense"}""").jsonObject
        val falseCmd = Json.parseToJsonElement(
            """{"cmd":"run","goal":"Add expense","auto_approve":false}""",
        ).jsonObject
        val trueCmd = Json.parseToJsonElement(
            """{"cmd":"run","goal":"Add expense","auto_approve":true}""",
        ).jsonObject

        assertFalse(parseAutoApprove(defaultCmd))
        assertFalse(parseAutoApprove(falseCmd))
        assertTrue(parseAutoApprove(trueCmd))

        val paymentScreen = Observation(
            id = "obs-pay",
            timestamp = 0L,
            screenSize = ScreenSize(1080, 2400),
            tree = ObservationNode(type = "root"),
            text = "Pro Expense\nTotal $0.00\nPurchase",
        )
        val tapPlus = Action(kind = "ui.tap", x = 950, y = 2150)

        val tapped = mutableListOf<Pair<Int?, Int?>>()
        val fakeDevice = object : DevicePort {
            override suspend fun observe(): Observation = paymentScreen
            override suspend fun tap(ref: String?, x: Int?, y: Int?) { tapped += x to y }
            override suspend fun type(text: String, ref: String?) = Unit
            override suspend fun swipe(fromX: Int, fromY: Int, toX: Int, toY: Int, velocity: Int) = Unit
            override suspend fun pressBack() = Unit
            override suspend fun pressHome() = Unit
            override suspend fun launch(packageName: String) = Unit
            override suspend fun stop(packageName: String) = Unit
            override suspend fun foreground(): String = "com.expense"
            override suspend fun screenshot(): ByteArray? = null
            override suspend fun apps(): List<InstalledApp> = emptyList()
        }

        val (rpc, server) = startMockRpc { _, _ -> JsonObject(emptyMap()) }
        val clock = SystemClock()

        val denyRecorder = InMemoryRunRecorder()
        val denyExec = ActionExecutor(
            device = fakeDevice,
            browser = null,
            system = null,
            sandbox = null,
            policy = { ApprovalPolicy(autonomous = true) },
            approval = approvalGatewayFor(autoApprove = false, rpc = rpc),
            recorder = denyRecorder,
            factory = RunRecordFactory(clock),
            clock = clock,
        )
        val denied = denyExec.execute("run-deny", 0, "t-deny", tapPlus, paymentScreen)
        assertFalse(denied.record.executed)
        assertEquals(ErrorCodes.REFUSED, denied.record.error)
        assertTrue(tapped.isEmpty())

        val allowRecorder = InMemoryRunRecorder()
        val allowExec = ActionExecutor(
            device = fakeDevice,
            browser = null,
            system = null,
            sandbox = null,
            policy = { ApprovalPolicy(autonomous = true) },
            approval = approvalGatewayFor(autoApprove = true, rpc = rpc),
            recorder = allowRecorder,
            factory = RunRecordFactory(clock),
            clock = clock,
        )
        val allowed = allowExec.execute("run-allow", 0, "t-allow", tapPlus, paymentScreen)
        server.join(200)

        assertTrue(allowed.record.executed)
        assertEquals(true, allowed.record.approved)
        assertEquals("payment", allowed.record.classification)
        assertEquals(null, allowed.record.error)
        assertEquals(listOf<Pair<Int?, Int?>>(950 to 2150), tapped)
    }
}
