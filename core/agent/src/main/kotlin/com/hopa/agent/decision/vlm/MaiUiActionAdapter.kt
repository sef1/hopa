package com.hopa.agent.decision.vlm

import com.hopa.agent.decision.Decision
import com.hopa.contracts.ports.InstalledApp
import com.hopa.contracts.wire.Action
import com.hopa.contracts.wire.ActionKind
import java.util.Locale

/**
 * Translates parsed [MaiUiAction] payloads into HOPA [Decision] / [Action]
 * objects, mapping `[0, 999]` coordinates to real display pixels, resolving
 * app names to installed packages, and intercepting `ask_user` and
 * destructive/commit actions for explicit confirmation.
 */
object MaiUiActionAdapter {
    private val DESTRUCTIVE_OR_COMMIT_KEYWORDS = listOf(
        "pay", "payment", "checkout", "purchase", "buy", "order", "transfer",
        "send", "submit", "confirm", "delete", "remove", "erase", "uninstall",
        "reset", "publish", "post",
    )

    data class AdaptedDecision(
        val decision: Decision,
        val requiresConfirmation: Boolean = false,
        val confirmationReason: String? = null,
        val unsupportedReason: String? = null,
    )

    fun toDecision(
        parsed: MaiUiParsedResponse,
        geometry: DisplayGeometry,
        installedApps: List<InstalledApp> = emptyList(),
        screenText: String = "",
        confirmationHook: ((MaiUiAction, String) -> Boolean)? = null,
        deferConfirmationToExecutor: Boolean = false,
    ): AdaptedDecision {
        val action = parsed.action
        return when (action.action) {
            MaiUiActionType.ASK_USER -> {
                val question = action.text?.takeIf { it.isNotBlank() }
                    ?: "MAI-UI-2B needs your input to continue."
                AdaptedDecision(
                    decision = Decision.Ask(answer = question, options = listOf("Continue", "Cancel")),
                    requiresConfirmation = true,
                    confirmationReason = "ask_user",
                )
            }

            MaiUiActionType.ANSWER -> AdaptedDecision(
                decision = Decision.Say(action.text.orEmpty().ifBlank { "Done." }),
            )

            MaiUiActionType.TERMINATE -> {
                val ok = !action.status.equals("fail", ignoreCase = true)
                val msg = if (ok) {
                    parsed.thinking.ifBlank { "Task completed." }
                } else {
                    "Stopped: ${parsed.thinking.ifBlank { "could not complete the task" }}"
                }
                AdaptedDecision(decision = Decision.Say(msg))
            }

            MaiUiActionType.CLICK -> {
                val px = CoordinateMapper.toPixels(action.coordinate!!, geometry)
                val hopaAction = Action(kind = ActionKind.UI_TAP.wire, x = px.x, y = px.y)
                maybeGate(
                    hopaAction,
                    action,
                    parsed.thinking,
                    screenText,
                    confirmationHook,
                    deferConfirmationToExecutor,
                )
            }

            MaiUiActionType.LONG_PRESS -> {
                val px = CoordinateMapper.toPixels(action.coordinate!!, geometry)
                val hopaAction = Action(kind = ActionKind.UI_LONG_PRESS.wire, x = px.x, y = px.y)
                maybeGate(
                    hopaAction,
                    action,
                    parsed.thinking,
                    screenText,
                    confirmationHook,
                    deferConfirmationToExecutor,
                )
            }

            MaiUiActionType.TYPE -> {
                val px = action.coordinate?.let { CoordinateMapper.toPixels(it, geometry) }
                val hopaAction = Action(
                    kind = ActionKind.UI_TYPE.wire,
                    text = action.text.orEmpty(),
                    x = px?.x,
                    y = px?.y,
                )
                maybeGate(
                    hopaAction,
                    action,
                    parsed.thinking,
                    screenText,
                    confirmationHook,
                    deferConfirmationToExecutor,
                )
            }

            MaiUiActionType.SWIPE -> {
                val dir = action.direction!!.lowercase(Locale.US)
                val startPoint = action.coordinate ?: action.startCoordinate
                val hopaAction = if (startPoint != null) {
                    val start = CoordinateMapper.toPixels(startPoint, geometry)
                    // Prefer the model's explicit end point (from `end_coordinate`) over
                    // a hardcoded fraction-of-screen swipe.
                    val end = action.endCoordinate?.let { CoordinateMapper.toPixels(it, geometry) }
                        ?: swipeEnd(start, dir, geometry)
                    Action(
                        kind = ActionKind.UI_SWIPE.wire,
                        x = start.x,
                        y = start.y,
                        toX = end.x,
                        toY = end.y,
                        direction = dir,
                    )
                } else {
                    // MAI-UI `swipe.direction` is finger movement, whereas ScrollGeometry treats
                    // vertical `ui.scroll` directions ("up"/"down") as content scroll (opposite
                    // of finger movement) and horizontal ("left"/"right") as finger movement.
                    val scrollDir = when (dir) {
                        "up" -> "down"
                        "down" -> "up"
                        else -> dir
                    }
                    Action(kind = ActionKind.UI_SCROLL.wire, direction = scrollDir)
                }
                AdaptedDecision(decision = Decision.Act(hopaAction))
            }

            MaiUiActionType.DRAG -> {
                val start = CoordinateMapper.toPixels(action.startCoordinate!!, geometry)
                val end = CoordinateMapper.toPixels(action.endCoordinate!!, geometry)
                val hopaAction = Action(
                    kind = ActionKind.UI_SWIPE.wire,
                    x = start.x,
                    y = start.y,
                    toX = end.x,
                    toY = end.y,
                )
                maybeGate(
                    hopaAction,
                    action,
                    parsed.thinking,
                    screenText,
                    confirmationHook,
                    deferConfirmationToExecutor,
                )
            }

            MaiUiActionType.OPEN -> {
                val pkg = resolvePackageName(action.text.orEmpty(), installedApps)
                val hopaAction = Action(kind = ActionKind.UI_LAUNCH.wire, app = pkg)
                AdaptedDecision(decision = Decision.Act(hopaAction))
            }

            MaiUiActionType.WAIT -> AdaptedDecision(
                decision = Decision.Act(Action(kind = ActionKind.UI_WAIT.wire, timeoutMs = 2_000)),
            )

            MaiUiActionType.SYSTEM_BUTTON -> when (val button = action.button?.lowercase(Locale.US)) {
                "back" -> AdaptedDecision(decision = Decision.Act(Action(kind = ActionKind.UI_BACK.wire)))
                "home" -> AdaptedDecision(decision = Decision.Act(Action(kind = ActionKind.UI_HOME.wire)))
                "enter", "menu" -> AdaptedDecision(
                    decision = Decision.Act(Action(kind = ActionKind.UI_KEY.wire, text = button)),
                )
                else -> AdaptedDecision(
                    decision = Decision.Ask(
                        answer = "System button '${action.button}' is not exposed via standard " +
                            "AccessibilityDevice; please press it manually.",
                        options = listOf("Done", "Cancel"),
                    ),
                    requiresConfirmation = true,
                    unsupportedReason = "unsupported system_button: ${action.button}",
                )
            }
        }
    }

    fun resolvePackageName(appName: String, installedApps: List<InstalledApp>): String {
        val query = appName.trim()
        if (query.isEmpty()) return query
        installedApps.firstOrNull { it.packageName.equals(query, ignoreCase = true) }
            ?.let { return it.packageName }
        installedApps.firstOrNull { it.label.equals(query, ignoreCase = true) }
            ?.let { return it.packageName }
        installedApps.firstOrNull {
            it.label.isNotBlank() &&
                (it.label.contains(query, ignoreCase = true) || query.contains(it.label, ignoreCase = true))
        }?.let { return it.packageName }
        return query
    }

    fun isDestructiveOrCommit(action: MaiUiAction, thinking: String, screenText: String): String? {
        val haystack = listOf(thinking, action.text.orEmpty(), screenText)
            .joinToString(" ")
            .lowercase(Locale.US)
        return DESTRUCTIVE_OR_COMMIT_KEYWORDS.firstOrNull { kw ->
            Regex("""\b${Regex.escape(kw)}\b""").containsMatchIn(haystack)
        }
    }

    private fun maybeGate(
        hopaAction: Action,
        maiAction: MaiUiAction,
        thinking: String,
        screenText: String,
        confirmationHook: ((MaiUiAction, String) -> Boolean)?,
        deferConfirmationToExecutor: Boolean,
    ): AdaptedDecision {
        val matched = isDestructiveOrCommit(maiAction, thinking, screenText)
        if (matched != null) {
            val allowed = confirmationHook?.invoke(maiAction, matched)
            if (allowed == false || (allowed == null && !deferConfirmationToExecutor)) {
                return AdaptedDecision(
                    decision = Decision.Ask(
                        answer = "Confirm action ($matched): ${thinking.ifBlank { maiAction.action.wire }}",
                        options = listOf("Allow", "Deny"),
                    ),
                    requiresConfirmation = true,
                    confirmationReason = "destructive_or_commit:$matched",
                )
            }
        }
        return AdaptedDecision(decision = Decision.Act(hopaAction))
    }

    private fun swipeEnd(start: PixelPoint, direction: String, geometry: DisplayGeometry): PixelPoint {
        val dx = (geometry.width * 0.35).toInt().coerceAtLeast(80)
        val dy = (geometry.height * 0.35).toInt().coerceAtLeast(120)
        val (tx, ty) = when (direction) {
            "up" -> start.x to (start.y - dy)
            "down" -> start.x to (start.y + dy)
            "left" -> (start.x - dx) to start.y
            "right" -> (start.x + dx) to start.y
            else -> start.x to start.y
        }
        return PixelPoint(
            x = tx.coerceIn(0, (geometry.width - 1).coerceAtLeast(0)),
            y = ty.coerceIn(0, (geometry.height - 1).coerceAtLeast(0)),
        )
    }
}
