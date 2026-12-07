package com.hopa.runlog.telemetry

/**
 * Redacts sensitive user data (payment cards, OTPs, bearer tokens/passwords,
 * typed text values) before model responses are persisted to telemetry logs.
 */
object TelemetryTextRedactor {
    private val CARD = Regex("""\b(?:\d[ -]?){13,19}\b""")
    private val OTP = Regex("""(?i)\b(?:code|otp|verification|pin)\D{0,10}(\d{4,8})\b""")
    private val TOKEN = Regex(
        """(?i)\b(?:bearer|token|password|passcode)(?:\s+(?:bearer|token|password|passcode))*\s*[:=]?\s*\S{6,}""",
    )
    private val HEX = Regex("""\b[A-Fa-f0-9]{32,}\b""")
    private val TYPED_JSON = Regex("""("text"\s*:\s*")((?:\\.|[^"\\])*)(")""")
    private const val MASK = "[redacted]"

    fun redact(text: String, redactTypedPayloads: Boolean = true): String {
        var value = CARD.replace(text, MASK)
        value = OTP.replace(value) { match ->
            match.value.replace(match.groupValues[1], MASK)
        }
        value = TOKEN.replace(value, MASK)
        value = HEX.replace(value, MASK)
        if (redactTypedPayloads) {
            value = TYPED_JSON.replace(value) { match ->
                "${match.groupValues[1]}$MASK${match.groupValues[3]}"
            }
        }
        return value
    }
}
