package com.hopa.awbridge

import com.hopa.agent.decision.Decision
import com.hopa.agent.decision.DecisionInput
import com.hopa.contracts.turn.TurnContext
import com.hopa.contracts.wire.Observation
import com.hopa.contracts.wire.ObservationNode
import com.hopa.contracts.wire.ScreenSize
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
    fun cpu_only_files_hint_selects_a_ranked_document_via_long_press() = runBlocking {
        val row = ObservationNode(ref = "i0", type = "TextView", id = "com.google.android.documentsui:id/item_root", clickable = true)
        val obs = sampleObservation().copy(app = "com.google.android.documentsui", tree = ObservationNode(type = "root", children = listOf(row)))
        val (rpc, _) = startMockRpc { method, _ ->
            assertEquals("scorer.rank", method)
            buildJsonObject {
                put("long_press_ref", "i0")
                put("scores", buildJsonArray {
                    add(JsonPrimitive(50_000_000))
                    repeat(8) { add(JsonPrimitive(-1e30)) }
                })
            }
        }
        val outcome = ScorerPolicy(rpc, fallbackEnabled = false).decide(
            DecisionInput(context = TurnContext(goal = "Delete a single test file"), observation = obs, step = 0),
        )
        val action = (outcome.decision as Decision.Act).action
        assertEquals("ui.longPress", action.kind)
        assertEquals("i0", action.ref)
    }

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
}
