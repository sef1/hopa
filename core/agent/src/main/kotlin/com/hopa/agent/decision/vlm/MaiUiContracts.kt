package com.hopa.agent.decision.vlm

import kotlinx.serialization.Serializable

/**
 * Structured MAI-UI-2B action types and coordinate contracts.
 * Coordinates emitted by MAI-UI-2B live in normalized `[0, 999]` integer space.
 */
enum class MaiUiActionType(val wire: String) {
    CLICK("click"),
    LONG_PRESS("long_press"),
    TYPE("type"),
    SWIPE("swipe"),
    DRAG("drag"),
    OPEN("open"),
    SYSTEM_BUTTON("system_button"),
    WAIT("wait"),
    ASK_USER("ask_user"),
    ANSWER("answer"),
    TERMINATE("terminate"),
    ;

    companion object {
        fun fromWire(value: String): MaiUiActionType? = entries.firstOrNull {
            it.wire.equals(value.trim(), ignoreCase = true)
        }
    }
}

@Serializable
data class NormalizedPoint(
    val x: Int,
    val y: Int,
)

@Serializable
data class PixelPoint(
    val x: Int,
    val y: Int,
)

@Serializable
data class SystemBarInsets(
    val left: Int = 0,
    val top: Int = 0,
    val right: Int = 0,
    val bottom: Int = 0,
)

@Serializable
data class DisplayGeometry(
    val width: Int,
    val height: Int,
    val rotationDegrees: Int = 0,
    val insets: SystemBarInsets = SystemBarInsets(),
    val mapWithinInsets: Boolean = false,
)

@Serializable
data class MaiUiAction(
    val action: MaiUiActionType,
    val coordinate: NormalizedPoint? = null,
    val startCoordinate: NormalizedPoint? = null,
    val endCoordinate: NormalizedPoint? = null,
    val text: String? = null,
    val direction: String? = null,
    val button: String? = null,
    val status: String? = null,
)

data class MaiUiParsedResponse(
    val thinking: String,
    val action: MaiUiAction,
    val repaired: Boolean = false,
    val warnings: List<String> = emptyList(),
)

data class MaiUiTrajectoryStep(
    val stepIndex: Int,
    val thinking: String,
    val rawToolCallJson: String,
    val screenshotBase64: String? = null,
    val userFollowUp: String? = null,
)

enum class FallbackReason(val wire: String) {
    LOW_CONFIDENCE("low_confidence"),
    LOW_MARGIN("low_margin"),
    UNRESOLVED_ACTION("unresolved_action"),
    NO_MATCHING_APP("no_matching_app"),
    PRIMARY_EXECUTION_FAILED("primary_execution_failed"),
    MULTI_STEP_NAVIGATION("multi_step_navigation"),
    SCORER_UNAVAILABLE("scorer_unavailable"),
    FORM_UNFILLED("form_unfilled"),
}

data class PreprocessedImage(
    val base64: String,
    val mimeType: String,
    val originalWidth: Int,
    val originalHeight: Int,
    val scaledWidth: Int,
    val scaledHeight: Int,
    val preprocessMs: Double,
)
