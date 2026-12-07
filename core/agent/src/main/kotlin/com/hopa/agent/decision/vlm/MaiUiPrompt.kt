package com.hopa.agent.decision.vlm

import com.hopa.contracts.model.ModelMessage

/**
 * Official MAI-UI-2B mobile system prompt & sliding multimodal trajectory window.
 *
 * Keeps only the most recent `1..3` screenshots in context and compacts earlier
 * steps to `<thinking>` + `<tool_call>` text to bound KV-cache memory and
 * vision prefill latency on 8 GB mobile devices.
 *
 * Prompt format credited to Tongyi-MAI/MAI-UI (Apache-2.0); see NOTICE.
 */
object MaiUiPrompt {
    /** Canonical emulator app list for AndroidWorld benchmark runs when callers pass it explicitly. */
    val ANDROIDWORLD_DEFAULT_APPS = listOf(
        "Camera", "Chrome", "Clock", "Contacts", "Dialer", "Files", "Settings",
        "Markor", "Tasks", "Simple Draw Pro", "Simple Gallery Pro",
        "Simple SMS Messenger", "Audio Recorder", "Pro Expense",
        "Broccoli APP", "OSMand", "VLC", "Joplin", "Retro Music",
        "OpenTracks", "Simple Calendar Pro",
    )

    fun systemPrompt(availableApps: List<String> = emptyList()): String {
        val appsJson = availableApps
            .filter { it.isNotBlank() }
            .distinct()
            .joinToString(",") { "\"${it.replace("\"", "\\\"")}\"" }
        return """
You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task.

## Output Format
For each function call, return the thinking process in <thinking> </thinking> tags, and a json object with function name and arguments within <tool_call></tool_call> XML tags:
```
<thinking>
...
</thinking>
<tool_call>
{"name": "mobile_use", "arguments": <args-json-object>}
</tool_call>
```

## Action Space

{"action": "click", "coordinate": [x, y]}
{"action": "long_press", "coordinate": [x, y]}
{"action": "type", "text": ""}
{"action": "swipe", "direction": "up or down or left or right", "coordinate": [x, y]} # "coordinate" is optional. Use the "coordinate" if you want to swipe a specific UI element.
{"action": "open", "text": "app_name"}
{"action": "drag", "start_coordinate": [x1, y1], "end_coordinate": [x2, y2]}
{"action": "system_button", "button": "button_name"} # Options: back, home, menu, enter
{"action": "wait"}
{"action": "ask_user", "text": "xxx"} # Ask the user for missing information or confirmation before continuing.
{"action": "terminate", "status": "success or fail"}
{"action": "answer", "text": "xxx"} # Use escape characters \', \", and \n in text part to ensure we can parse the text in normal python string format.

Coordinates use normalized integers in the 0-999 range ([0, 0] top-left to [999, 999] bottom-right).

## Note
- Write a small plan and finally summarize your next action (with its target element) in one sentence in <thinking></thinking> part.
- Available Apps: `[$appsJson]`.
You should use the `open` action to open the app as possible as you can, because it is the fast way to open the app.
- You must follow the Action Space strictly, and return the correct json object within <thinking> </thinking> and <tool_call></tool_call> XML tags.
        """.trimIndent()
    }

    /**
     * Build messages and the bounded list of recent images (`1..3`) matching the
     * sliding multimodal context window.
     */
    fun buildWindow(
        goal: String,
        history: List<MaiUiTrajectoryStep>,
        currentScreenshotBase64: String,
        availableApps: List<String> = emptyList(),
        maxImagesInContext: Int = 2,
        mediaMarker: String = "<__media__>",
    ): Pair<List<ModelMessage>, List<String>> {
        val windowSize = maxImagesInContext.coerceIn(1, 3)
        val priorImagesAllowed = (windowSize - 1).coerceAtLeast(0)
        val firstHistoryImageIndex = (history.size - priorImagesAllowed).coerceAtLeast(0)

        val messages = mutableListOf<ModelMessage>()
        val selectedImages = mutableListOf<String>()

        messages += ModelMessage("system", systemPrompt(availableApps))
        messages += ModelMessage("user", goal)

        for ((idx, step) in history.withIndex()) {
            val shot = step.screenshotBase64
            if (idx >= firstHistoryImageIndex && !shot.isNullOrBlank()) {
                selectedImages += shot
                messages += ModelMessage("user", mediaMarker)
            }
            val compactAssistant = buildString {
                if (step.thinking.isNotBlank()) {
                    append("<thinking>\n")
                    append(step.thinking.trim())
                    append("\n</thinking>\n")
                }
                append("<tool_call>\n")
                append(step.rawToolCallJson.trim())
                append("\n</tool_call>")
            }
            messages += ModelMessage("assistant", compactAssistant)
            if (!step.userFollowUp.isNullOrBlank()) {
                messages += ModelMessage("user", step.userFollowUp.trim())
            }
        }

        if (currentScreenshotBase64.isNotBlank()) {
            selectedImages += currentScreenshotBase64
            messages += ModelMessage("user", mediaMarker)
        }
        return messages to selectedImages
    }
}
