package com.hopa.agent.action

import com.hopa.agent.classify.ActionClassifier
import com.hopa.contracts.approval.RiskLevel
import com.hopa.contracts.wire.Action
import com.hopa.contracts.wire.ActionKind
import com.hopa.contracts.wire.Observation
import com.hopa.contracts.wire.ObservationNode
import com.hopa.contracts.wire.ScreenSize
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ApprovalPolicyTest {
    private val policy = ApprovalPolicy()

    private fun screen(text: String): Observation = Observation(
        id = "obs-test",
        timestamp = 1,
        screenSize = ScreenSize(1080, 2400),
        text = text,
        tree = ObservationNode(type = "root"),
    )

    @Test
    fun payment_kind_always_asks() {
        val action = Action(kind = "payment.checkout")
        assertEquals(RiskLevel.PAYMENT, policy.classify(action))
        assertTrue(policy.requiresApproval(action))
    }

    @Test
    fun a_tap_on_a_payment_screen_asks() {
        val action = Action(kind = "ui.tap", ref = "e2")
        val observation = screen("Checkout\nTotal Â¥19.99\nPay now")
        assertEquals(RiskLevel.PAYMENT, policy.classify(action, observation))
        assertTrue(policy.requiresApproval(action, observation))
    }

    @Test
    fun a_read_action_on_a_payment_screen_does_not_ask() {
        val action = Action(kind = "web.navigate", url = "https://example.com")
        val observation = screen("Checkout\nTotal Â¥19.99\nPay now")
        assertEquals(RiskLevel.READ, policy.classify(action, observation))
        assertFalse(policy.requiresApproval(action, observation))
    }

    @Test
    fun sensitive_and_unknown_actions_ask() {
        assertTrue(policy.requiresApproval(Action(kind = "system.delete")))
        assertTrue(policy.requiresApproval(Action(kind = "custom.unknown")))
    }

    @Test
    fun a_trusted_app_skips_the_message_prompt() {
        val policy = ApprovalPolicy().withTrustedApps(listOf("com.example.chat"))
        val action = Action(kind = "system.sendMessage", app = "com.example.chat")
        assertEquals(RiskLevel.READ, policy.classify(action))
        assertFalse(policy.requiresApproval(action))
    }

    @Test
    fun trust_covers_typed_calls_but_payments_still_ask() {
        val policy = ApprovalPolicy().withTrustedApps(listOf("com.example.maps"))
        // The app card says "typed calls" are covered by this switch.
        assertFalse(
            policy.requiresApproval(
                Action(kind = "app.function", app = "com.example.maps"),
            ),
        )
        assertFalse(
            policy.requiresApproval(Action(kind = "ui.stop", app = "com.example.maps")),
        )
        // A payment in a trusted app still asks.
        assertTrue(
            policy.requiresApproval(
                Action(kind = "payment.pay", app = "com.example.maps"),
            ),
        )
        // Uncatalogued sensitive device actions are not app-scoped.
        assertTrue(
            policy.requiresApproval(
                Action(kind = "system.uninstall", app = "com.example.maps"),
            ),
        )
    }

    @Test
    fun payment_like_links_ask_but_chat_links_do_not() {
        assertTrue(
            policy.requiresApproval(
                Action(kind = "system.openLink", url = "bit://pay?amount=50"),
            ),
        )
        assertTrue(
            policy.requiresApproval(
                Action(kind = "system.openLink", url = "sms:+972501234567"),
            ),
        )
        assertTrue(
            policy.requiresApproval(
                Action(kind = "system.openLink", url = "market://details?id=com.example"),
            ),
        )
        assertFalse(
            policy.requiresApproval(
                Action(kind = "system.openLink", url = "https://wa.me/972501234567"),
            ),
        )
        assertFalse(
            policy.requiresApproval(
                Action(kind = "system.openLink", url = "https://www.google.com/maps/dir/?api=1"),
            ),
        )
    }

    @Test
    fun extracts_amount_and_merchant() {
        val context = policy.extractPaymentContext(
            screen("Merchant: Blue Cafe\nAmount \$4.50"),
        )
        assertEquals("\$4.50", context.amount)
        assertEquals("Blue Cafe", context.merchant)
    }

    @Test
    fun ui_key_is_payment_on_payment_screen_and_sensitive_otherwise() {
        val action = Action(kind = ActionKind.UI_KEY.wire, text = "enter")
        val paymentScreen = screen("Checkout\nTotal ¥19.99\nPay now")
        val normalScreen = screen("Settings\nWi-Fi")

        val classifier = ActionClassifier()
        assertEquals(RiskLevel.PAYMENT, classifier.classify(action, paymentScreen))
        assertEquals(RiskLevel.SENSITIVE, classifier.classify(action, normalScreen))

        val autonomous = ApprovalPolicy(autonomous = true)
        assertEquals(RiskLevel.PAYMENT, autonomous.classify(action, paymentScreen))
        assertTrue(autonomous.requiresApproval(action, paymentScreen))
        assertFalse(autonomous.requiresApproval(action, normalScreen))
        assertTrue(policy.requiresApproval(action, normalScreen))
    }
}
