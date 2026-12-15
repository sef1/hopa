package com.hopa.agent.action

import com.hopa.contracts.error.ErrorCodes
import com.hopa.contracts.ports.DevicePort
import com.hopa.contracts.ports.InstalledApp
import com.hopa.contracts.ports.SystemPort
import com.hopa.contracts.testing.FakeApproval
import com.hopa.contracts.testing.FakeClock
import com.hopa.contracts.testing.FakeDevice
import com.hopa.contracts.turn.ExecutionResult
import com.hopa.contracts.turn.ProviderCallOutcome
import com.hopa.contracts.turn.ProviderCallPort
import com.hopa.contracts.turn.ProviderCallRequest
import com.hopa.contracts.turn.ProviderOperationInfo
import com.hopa.contracts.wire.Action
import com.hopa.contracts.wire.Observation
import com.hopa.runlog.record.RunRecordFactory
import com.hopa.runlog.store.InMemoryRunRecorder
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ActionExecutorTest {
    @Test
    fun a_denied_payment_is_recorded_as_refused() = runBlocking {
        val harness = Harness(allow = false)
        val result = harness.execute(Action(kind = "payment.checkout"))

        assertFalse(result.record.executed)
        assertEquals("payment", result.record.classification)
        assertEquals(false, result.record.approved)
        assertEquals(ErrorCodes.REFUSED, result.record.error)
        assertEquals(1, harness.approval.asked)
    }

    @Test
    fun a_missing_capability_is_recorded_as_unsupported() = runBlocking {
        val harness = Harness(allow = false)
        val result = harness.execute(Action(kind = "web.navigate", url = "https://example.com"))

        assertFalse(result.record.executed)
        assertEquals(ErrorCodes.UNSUPPORTED, result.record.error)
        assertEquals(0, harness.approval.asked)
    }

    @Test
    fun a_changed_screen_verifies_the_action() = runBlocking {
        val harness = Harness(allow = false, changingTap = true)
        val result = harness.execute(Action(kind = "ui.tap", ref = "e1"))

        assertTrue(result.record.executed)
        assertTrue(result.record.verified)
        assertNotEquals(result.record.beforeHash, result.record.afterHash)
    }

    @Test
    fun an_approved_payment_runs_and_is_recorded_as_payment() = runBlocking {
        val harness = Harness(allow = true)
        val result = harness.execute(Action(kind = "payment.pay", ref = "e1", text = "42.00"))

        assertTrue(result.record.executed)
        assertEquals("payment", result.record.classification)
        assertEquals(true, result.record.approved)
        assertEquals(null, result.record.error)
        assertEquals(1, harness.approval.asked)
    }

    @Test
    fun a_tap_that_changes_nothing_is_not_verified() = runBlocking {
        val harness = Harness(allow = false, changingTap = false)
        val result = harness.execute(Action(kind = "ui.tap", ref = "e1"))

        assertTrue(result.record.executed)
        assertFalse(result.record.verified)
    }

    @Test
    fun double_tap_and_long_press_use_their_own_gestures() = runBlocking {
        val harness = Harness(allow = false)
        harness.execute(Action(kind = "ui.doubleTap", ref = "e1"))
        harness.execute(Action(kind = "ui.longPress", ref = "e1"))

        assertEquals(1, harness.device.doubleTaps)
        assertEquals(1, harness.device.longPresses)
        assertEquals(0, harness.device.taps)
    }

    @Test
    fun key_action_presses_enter_and_menu_on_device() = runBlocking {
        val harness = Harness(allow = true)
        val enterResult = harness.execute(Action(kind = "ui.key", text = "enter"))
        val menuResult = harness.execute(Action(kind = "ui.key", text = "menu"))

        assertTrue(enterResult.record.executed)
        assertTrue(enterResult.record.verified)
        assertTrue(menuResult.record.executed)
        assertTrue(menuResult.record.verified)
        assertEquals(listOf("enter", "menu"), harness.device.pressedKeys)
    }

    @Test
    fun default_device_port_press_key_rejects_unsupported_keys_cleanly() = runBlocking {
        val clock = FakeClock()
        val recorder = InMemoryRunRecorder()
        val minimalDevice = object : DevicePort {
            override suspend fun observe(): Observation = FakeDevice.sample()
            override suspend fun tap(ref: String?, x: Int?, y: Int?) = Unit
            override suspend fun type(text: String, ref: String?) = Unit
            override suspend fun swipe(fromX: Int, fromY: Int, toX: Int, toY: Int, velocity: Int) = Unit
            override suspend fun pressBack() = Unit
            override suspend fun pressHome() = Unit
            override suspend fun launch(packageName: String) = Unit
            override suspend fun stop(packageName: String) = Unit
            override suspend fun foreground(): String = ""
            override suspend fun screenshot(): ByteArray? = null
            override suspend fun apps(): List<InstalledApp> = emptyList()
        }
        val executor = ActionExecutor(
            device = minimalDevice,
            browser = null,
            system = null,
            sandbox = null,
            policy = { ApprovalPolicy(autonomous = true) },
            approval = FakeApproval(true),
            recorder = recorder,
            factory = RunRecordFactory(clock),
            clock = clock,
        )
        val result = executor.execute(
            runId = "run-key-unsupported",
            step = 0,
            traceId = "trace-key",
            action = Action(kind = "ui.key", text = "enter"),
            before = FakeDevice.sample(),
        )

        assertFalse(result.record.executed)
        assertEquals(ErrorCodes.UNSUPPORTED, result.record.error)
    }

    @Test
    fun a_link_is_recorded_as_opened_not_confirmed() = runBlocking {
        val harness = Harness(allow = false)
        val result = harness.execute(
            Action(kind = "system.openLink", url = "https://wa.me/972501234567"),
        )

        assertTrue(result.record.executed)
        assertEquals("opened, not confirmed", result.text)
        assertEquals("https://wa.me/972501234567", harness.system.opened)
    }

    @Test
    fun a_timer_is_parsed_and_set() = runBlocking {
        val harness = Harness(allow = true)
        val result = harness.execute(Action(kind = "system.setTimer", text = "20m Tea"))

        assertTrue(result.record.executed)
        assertEquals(1, harness.approval.asked)
        assertEquals("timer set: 1200s", result.text)
        assertEquals(1200, harness.system.timerSeconds)
        assertEquals("Tea", harness.system.timerLabel)
    }

    @Test
    fun a_named_share_goes_to_that_app_and_is_audited() = runBlocking {
        val harness = Harness(allow = true)
        val result = harness.execute(
            Action(kind = "system.share", app = "com.whatsapp", text = "the address"),
        )

        assertTrue(result.record.executed)
        assertEquals("com.whatsapp", harness.system.sharedToApp)
        assertEquals("the address", harness.system.sharedText)
        assertEquals("system.share", result.record.action.kind)
        assertEquals(1, harness.approval.asked)
    }

    @Test
    fun a_share_without_an_app_opens_the_chooser() = runBlocking {
        val harness = Harness(allow = true)
        val result = harness.execute(Action(kind = "system.share", text = "the address"))

        assertTrue(result.record.executed)
        assertEquals("the address", harness.system.sharedText)
        assertEquals(null, harness.system.sharedToApp)
    }

    @Test
    fun a_share_without_text_is_refused() = runBlocking {
        val harness = Harness(allow = true)
        val result = harness.execute(Action(kind = "system.share", app = "com.whatsapp"))

        assertFalse(result.record.executed)
        assertTrue(result.text.contains("needs text"))
    }

    private class FakeSystem : SystemPort {
        var opened: String? = null
        var timerSeconds: Int? = null
        var timerLabel: String? = null
        var sharedToApp: String? = null
        var sharedText: String? = null

        override suspend fun setAlarm(hour: Int, minute: Int, label: String) = Unit

        override suspend fun setTimer(seconds: Int, label: String) {
            timerSeconds = seconds
            timerLabel = label
        }

        override suspend fun addEvent(title: String, startMillis: Long, endMillis: Long) = Unit

        override suspend fun openLink(url: String) {
            opened = url
        }

        override suspend fun share(text: String) {
            sharedText = text
        }

        override suspend fun shareTo(app: String, text: String) {
            sharedToApp = app
            sharedText = text
        }

        override suspend fun sendMessage(target: String, text: String) = Unit

        override suspend fun call(number: String) = Unit

        override suspend fun delete(query: String) = Unit

        override suspend fun uninstall(packageName: String) = Unit
    }

    @Test
    fun `an app function rejects parameters that are not a json object`() {
        val harness = Harness(allow = true)
        val result = kotlinx.coroutines.runBlocking {
            harness.execute(
                Action(
                    kind = "app.function",
                    app = "com.example.app",
                    ref = "doIt",
                    text = "[1, 2]",
                ),
            )
        }
        assertFalse(result.record.executed)
        assertTrue(result.text.contains("JSON object"))
    }

    @Test
    fun a_read_api_call_does_not_ask_for_approval() = runBlocking {
        val providers = FakeProviders()
        val harness = Harness(allow = false, providers = providers)

        val result = harness.execute(
            Action(
                kind = "api.call",
                app = "acme",
                ref = "hotels.search",
                text = """{"city":"Tel Aviv"}""",
            ),
        )

        assertTrue(result.record.executed)
        assertEquals(0, harness.approval.asked)
        assertEquals(false, providers.approved)
        assertEquals("""{"ok":true}""", result.text)
    }

    @Test
    fun a_write_api_call_asks_and_a_no_is_recorded_as_refused() = runBlocking {
        val providers = FakeProviders()
        val harness = Harness(allow = false, providers = providers)

        val result = harness.execute(
            Action(kind = "api.call", app = "acme", ref = "orders.create", text = "{}"),
        )

        assertFalse(result.record.executed)
        assertEquals(ErrorCodes.REFUSED, result.record.error)
        assertEquals("sensitive", result.record.classification)
        assertEquals(1, harness.approval.asked)
        assertEquals(0, providers.calls)
    }

    @Test
    fun an_approved_write_runs_with_the_approval() = runBlocking {
        val providers = FakeProviders()
        val harness = Harness(allow = true, providers = providers)

        val result = harness.execute(
            Action(kind = "api.call", app = "acme", ref = "orders.create", text = "{}"),
        )

        assertTrue(result.record.executed)
        assertEquals(1, harness.approval.asked)
        assertEquals(true, providers.approved)
        assertEquals(1, providers.calls)
    }

    @Test
    fun api_parameters_must_be_a_json_object() = runBlocking {
        val providers = FakeProviders()
        val harness = Harness(allow = false, providers = providers)

        val result = harness.execute(
            Action(kind = "api.call", app = "acme", ref = "hotels.search", text = "not json"),
        )

        assertFalse(result.record.executed)
        assertTrue(result.text.contains("JSON object"))
        assertEquals(0, providers.calls)
    }

    private class FakeProviders : ProviderCallPort {
        var calls = 0
        var approved: Boolean? = null

        override suspend fun resolve(request: ProviderCallRequest): ProviderOperationInfo {
            val write = request.operation == "orders.create"
            return ProviderOperationInfo(
                provider = "acme",
                app = "com.acme",
                operation = request.operation,
                scope = if (write) "act" else "read",
                write = write,
                payment = false,
                description = "Place an order.",
            )
        }

        override suspend fun call(request: ProviderCallRequest, approved: Boolean): ProviderCallOutcome {
            calls++
            this.approved = approved
            return ProviderCallOutcome("""{"ok":true}""", "read", 200)
        }
    }

    private class Harness(
        allow: Boolean,
        changingTap: Boolean = false,
        providers: ProviderCallPort? = null,
    ) {
        val approval = FakeApproval(allow)
        private val clock = FakeClock()
        private val recorder = InMemoryRunRecorder()
        val device = FakeDevice(
            onTap = { tapped ->
                if (changingTap) {
                    tapped.observation = tapped.observation.copy(text = "changed")
                }
            },
        )
        val system = FakeSystem()
        private val executor = ActionExecutor(
            device = device,
            browser = null,
            system = system,
            sandbox = null,
            policy = { ApprovalPolicy() },
            approval = approval,
            recorder = recorder,
            factory = RunRecordFactory(clock),
            clock = clock,
            providerCalls = providers,
        )

        suspend fun execute(action: Action): ExecutionResult = executor.execute(
            runId = "run-test",
            step = 0,
            traceId = "trace-test",
            action = action,
            before = device.observation,
        )
    }
}
