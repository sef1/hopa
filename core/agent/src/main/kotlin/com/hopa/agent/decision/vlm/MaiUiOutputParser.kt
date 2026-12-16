package com.hopa.agent.decision.vlm

import com.hopa.agent.decision.model.BalancedObjectScanner
import com.hopa.contracts.json.HopaJson
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonPrimitive
import kotlin.math.roundToInt

/**
 * Parses MAI-UI-2B `<thinking>...</thinking>` + `<tool_call>...</tool_call>`
 * responses with resilient repair for 4-bit quantization formatting drift
 * (single quotes, trailing commas, unquoted keys, truncated tags, flat JSON,
 * and regex field extraction fallback).
 */
object MaiUiOutputParser {
    private val THINKING_BLOCK = Regex("""<think(?:ing)?>([\s\S]*?)</think(?:ing)?>""", RegexOption.IGNORE_CASE)
    private val UNCLOSED_THINK_BEFORE_CALL =
        Regex("""<think(?:ing)?>([\s\S]*?)(?=<tool_call>)""", RegexOption.IGNORE_CASE)
    private val TOOL_CALL_BLOCK = Regex("""<tool_call>([\s\S]*?)(?:</tool_call>|$)""", RegexOption.IGNORE_CASE)
    private val FENCE_STRIP = Regex("""^```(?:json)?\s*|\s*```$""", RegexOption.IGNORE_CASE)
    private val TRAILING_COMMA = Regex(""",\s*([}\]])""")
    private val UNQUOTED_KEY = Regex("""([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:""")
    private val SINGLE_QUOTED_KEY = Regex("""([{,]\s*)'([^'\\]+)'\s*:""")
    private val SINGLE_QUOTED_VAL = Regex(""":\s*'([^'\\]*)'""")
    private val SINGLE_QUOTED_LIST_ITEM = Regex("""([\[,]\s*)'([^'\\]*)'(?=\s*[,\]])""")

    // The model sometimes writes a swipe as `"coordinate":[A], "coordinate":[B]`
    // (duplicate key). Rename the second to end_coordinate so the pair survives
    // JSON parsing and the direction can be inferred.
    private val DUP_COORD = Regex(
        """(["']coordinate["']\s*:\s*\[[^\]]*\])\s*,\s*""" +
            """["']coordinate["']\s*:\s*(\[[^\]]*\])""",
    )

    // DeepSeek-style DSML tool calls when the model is the VLM backend.
    private val DSML_INVOKE_BLOCK = Regex(
        """<｜｜DSML｜｜\s*invoke\b([^>]*)>([\s\S]*?)</｜｜DSML｜｜\s*invoke>""",
    )
    private val DSML_PARAM_BLOCK = Regex(
        """<｜｜DSML｜｜\s*parameter\s+name="([^"]+)"[^>]*>([\s\S]*?)</｜｜DSML｜｜\s*parameter>""",
    )
    private val NAME_ATTR = Regex("""name="([^"]+)"""")

    private val ACTION_REGEX = Regex("""["']?action["']?\s*[:=]\s*["']([a-zA-Z_]+)["']""")
    private val COORD_REGEX = Regex("""["']?coordinate["']?\s*[:=]\s*\[([^\]]+)\]""")
    private val START_COORD_REGEX = Regex("""["']?start_coordinate["']?\s*[:=]\s*\[([^\]]+)\]""")
    private val END_COORD_REGEX = Regex("""["']?end_coordinate["']?\s*[:=]\s*\[([^\]]+)\]""")
    private val TEXT_REGEX = Regex("""["']?text["']?\s*[:=]\s*["']((?:\\.|[^"'\\])*)["']""")
    private val DIR_REGEX = Regex("""["']?direction["']?\s*[:=]\s*["']([a-zA-Z]+)["']""")
    private val BUTTON_REGEX = Regex("""["']?button["']?\s*[:=]\s*["']([a-zA-Z_]+)["']""")
    private val STATUS_REGEX = Regex("""["']?status["']?\s*[:=]\s*["']([a-zA-Z_]+)["']""")

    fun parse(raw: String): MaiUiParsedResponse {
        val text = raw.trim()
            .replace('\u201c', '"') // "
            .replace('\u201d', '"') // "
            .replace('\u201e', '"') // "
            .replace('\u2018', '\'') // '
            .replace('\u2019', '\'') // '
            .replace('\u201a', '\'') // '
            .let { DUP_COORD.replace(it, """$1, "end_coordinate": $2""") }
        require(text.isNotEmpty()) { "MAI-UI-2B returned an empty response" }

        val warnings = mutableListOf<String>()
        var repaired = false

        val thinking = extractThinking(text)
        val rawToolPayload = dsmlPayload(text, warnings) { repaired = true } ?: extractToolPayload(text)
        if (!text.contains("</tool_call>") && text.contains("<tool_call>")) {
            repaired = true
            warnings += "missing </tool_call> closing tag"
        }

        val parsedObj = parseJsonObjectWithRepair(rawToolPayload, warnings) { repaired = true }
        if (parsedObj != null) {
            val args = extractArgumentsObject(parsedObj, warnings) { repaired = true }
            if (args != null) {
                val action = decodeActionObject(args, warnings) { repaired = true }
                return MaiUiParsedResponse(
                    thinking = thinking,
                    action = action,
                    repaired = repaired,
                    warnings = warnings,
                )
            }
        }

        // Last-resort regex extraction when 4-bit drift broke braces/quotes badly.
        val regexAction = regexFallback(rawToolPayload.ifBlank { text }, warnings)
        repaired = true
        return MaiUiParsedResponse(
            thinking = thinking,
            action = regexAction,
            repaired = repaired,
            warnings = warnings,
        )
    }

    private fun extractThinking(text: String): String {
        THINKING_BLOCK.find(text)?.let { return it.groupValues[1].trim() }
        if (text.contains("</think>") && !text.contains("<think")) {
            return text.substringBefore("</think>").trim()
        }
        if (text.contains("</thinking>") && !text.contains("<thinking>")) {
            return text.substringBefore("</thinking>").trim()
        }
        UNCLOSED_THINK_BEFORE_CALL.find(text)?.let { return it.groupValues[1].trim() }
        return ""
    }

    private fun dsmlPayload(
        text: String,
        warnings: MutableList<String>,
        markRepaired: () -> Unit,
    ): String? {
        val invoke = DSML_INVOKE_BLOCK.find(text) ?: return null
        val invokeName = NAME_ATTR.find(invoke.groupValues[1])?.groupValues?.get(1)
            ?.trim()?.lowercase().orEmpty()
        val params = linkedMapOf<String, String>()
        for (m in DSML_PARAM_BLOCK.findAll(invoke.groupValues[2])) {
            params[m.groupValues[1]] = m.groupValues[2].trim()
        }
        // `input` / `arguments` often carry the JSON action payload as a string.
        val nested = listOf("input", "arguments")
            .mapNotNull { params[it] }
            .mapNotNull { runCatching { HopaJson.element.parseToJsonElement(it) as? JsonObject }.getOrNull() }
            .firstOrNull { it.containsKey("action") }
        if (nested != null) {
            warnings += "converted DeepSeek DSML tool call"
            markRepaired()
            return nested.toString()
        }
        val args = linkedMapOf<String, JsonElement>()
        val rawArguments = params["arguments"]?.let {
            runCatching { HopaJson.element.parseToJsonElement(it) as? JsonObject }.getOrNull()
        }
        if (rawArguments != null) {
            for ((k, v) in rawArguments) args[k] = v
        }
        val actionParam = params["action"]?.lowercase()
        if (actionParam != null) {
            args["action"] = JsonPrimitive(actionParam)
        }
        for ((k, v) in params) {
            if (k !in setOf("action", "arguments", "input")) args[k] = JsonPrimitive(v)
        }
        if ("action" !in args) {
            val genericNames = setOf("", "mobile_use", "tool_call", "thinking")
            if (invokeName !in genericNames && MaiUiActionType.fromWire(invokeName) != null) {
                args["action"] = JsonPrimitive(invokeName)
            } else if (args.keys == setOf("text")) {
                // Model omitted the action; treat a bare app-name text as `open`.
                args["action"] = JsonPrimitive("open")
            } else {
                return null
            }
        }
        if (!args.containsKey("action")) return null
        warnings += "converted DeepSeek DSML tool call"
        markRepaired()
        return JsonObject(args).toString()
    }

    private fun extractToolPayload(text: String): String {
        TOOL_CALL_BLOCK.find(text)?.let { match ->
            return FENCE_STRIP.replace(match.groupValues[1].trim(), "").trim()
        }
        val candidates = BalancedObjectScanner.scan(text)
        if (candidates.isNotEmpty()) {
            return candidates.last()
        }
        return FENCE_STRIP.replace(text, "").trim()
    }

    private fun parseJsonObjectWithRepair(
        payload: String,
        warnings: MutableList<String>,
        markRepaired: () -> Unit,
    ): JsonObject? {
        if (payload.isBlank()) return null
        val direct = runCatching { HopaJson.element.parseToJsonElement(payload) as? JsonObject }.getOrNull()
        if (direct != null) return direct

        var candidate = payload.trim()
        // If truncated inside an open object, try closing missing braces.
        val openBraces = candidate.count { it == '{' }
        val closeBraces = candidate.count { it == '}' }
        if (openBraces > closeBraces) {
            candidate += "}".repeat(openBraces - closeBraces)
            warnings += "appended missing closing brace"
            markRepaired()
        }
        // Repair Python literals, single quotes, unquoted keys, trailing commas.
        val repairedText = candidate
            .replace(": True", ": true")
            .replace(": False", ": false")
            .replace(": None", ": null")
            .let { SINGLE_QUOTED_KEY.replace(it, """$1"$2":""") }
            .let { SINGLE_QUOTED_VAL.replace(it, """: "$1"""") }
            .let { SINGLE_QUOTED_LIST_ITEM.replace(it, """$1"$2"""") }
            .let { UNQUOTED_KEY.replace(it, """$1"$2":""") }
            .let { TRAILING_COMMA.replace(it, "$1") }

        if (repairedText != payload) {
            warnings += "repaired malformed JSON syntax"
            markRepaired()
        }

        runCatching { HopaJson.element.parseToJsonElement(repairedText) as? JsonObject }
            .getOrNull()
            ?.let { return it }

        // Try scanning balanced objects inside the repaired text.
        for (objStr in BalancedObjectScanner.scan(repairedText).asReversed()) {
            val obj = runCatching { HopaJson.element.parseToJsonElement(objStr) as? JsonObject }.getOrNull()
            if (obj != null) return obj
        }
        return null
    }

    private fun extractArgumentsObject(
        obj: JsonObject,
        warnings: MutableList<String>,
        markRepaired: () -> Unit,
    ): JsonObject? {
        val callName = obj["name"]?.jsonPrimitive?.contentOrNull?.trim()?.lowercase()
        fun withToolName(args: JsonObject): JsonObject {
            if (args.containsKey("action")) return args
            if (
                callName != null &&
                callName != "mobile_use" &&
                callName != "tool_call" &&
                MaiUiActionType.fromWire(callName) != null
            ) {
                warnings += "used tool name '$callName' as action"
                markRepaired()
                return JsonObject(args + ("action" to JsonPrimitive(callName)))
            }
            if (args.keys == setOf("text")) {
                warnings += "inferred open action from text-only arguments"
                markRepaired()
                return JsonObject(args + ("action" to JsonPrimitive("open")))
            }
            return args
        }

        val argsEl = obj["arguments"]
        if (argsEl is JsonObject) return withToolName(argsEl)
        if (argsEl is JsonPrimitive && argsEl.isString) {
            val inner = parseJsonObjectWithRepair(argsEl.content, warnings, markRepaired)
            if (inner != null) {
                warnings += "unwrapped stringified arguments JSON"
                markRepaired()
                return withToolName(inner)
            }
        }
        if (obj.containsKey("action")) {
            warnings += "parsed flat action object without mobile_use envelope"
            markRepaired()
            return obj
        }
        return null
    }

    private fun decodeActionObject(
        obj: JsonObject,
        warnings: MutableList<String>,
        markRepaired: () -> Unit,
    ): MaiUiAction {
        val actionRaw = obj["action"]?.jsonPrimitive?.contentOrNull
            ?: throw IllegalArgumentException("tool_call arguments missing 'action'")
        val kind = MaiUiActionType.fromWire(actionRaw)
            ?: throw IllegalArgumentException("unsupported MAI-UI action: $actionRaw")

        val coord = parsePoint(obj["coordinate"], warnings, markRepaired)
        val startCoord = parsePoint(obj["start_coordinate"], warnings, markRepaired)
        val endCoord = parsePoint(obj["end_coordinate"], warnings, markRepaired)
        val textVal = obj["text"]?.jsonPrimitive?.contentOrNull
        var directionVal = obj["direction"]?.jsonPrimitive?.contentOrNull?.lowercase()
        val buttonVal = obj["button"]?.jsonPrimitive?.contentOrNull?.lowercase()
        val statusVal = obj["status"]?.jsonPrimitive?.contentOrNull?.lowercase()

        if (kind == MaiUiActionType.SWIPE && directionVal !in setOf("up", "down", "left", "right")) {
            directionVal = inferSwipeDirection(coord ?: startCoord, endCoord)
            if (directionVal != null) {
                warnings += "inferred swipe direction from coordinate pair"
                markRepaired()
            }
        }

        validateFields(kind, coord, startCoord, endCoord, textVal, directionVal, buttonVal)

        return MaiUiAction(
            action = kind,
            coordinate = coord,
            startCoordinate = startCoord,
            endCoordinate = endCoord,
            text = textVal,
            direction = directionVal,
            button = buttonVal,
            status = statusVal,
        )
    }

    private fun parsePoint(
        element: JsonElement?,
        warnings: MutableList<String>,
        markRepaired: () -> Unit,
    ): NormalizedPoint? {
        if (element == null) return null
        val nums = when (element) {
            is JsonArray -> element.mapNotNull { item ->
                item.jsonPrimitive.doubleOrNull ?: item.jsonPrimitive.intOrNull?.toDouble()
            }
            is JsonPrimitive ->
                element.contentOrNull
                    ?.trim('[', ']', ' ')
                    ?.split(',')
                    ?.mapNotNull { it.trim().toDoubleOrNull() }
                    .orEmpty()
            else -> emptyList()
        }
        if (nums.isEmpty()) return null
        val (rawX, rawY) = when (nums.size) {
            2 -> nums[0] to nums[1]
            4 -> {
                warnings += "collapsed 4-element bbox to center"
                markRepaired()
                ((nums[0] + nums[2]) / 2.0) to ((nums[1] + nums[3]) / 2.0)
            }
            else -> throw IllegalArgumentException("expected 2 or 4 coordinate values, got ${nums.size}")
        }
        val ix = rawX.roundToInt()
        val iy = rawY.roundToInt()
        val cx = ix.coerceIn(0, CoordinateMapper.SCALE_MAX)
        val cy = iy.coerceIn(0, CoordinateMapper.SCALE_MAX)
        if (cx != ix || cy != iy) {
            warnings += "clamped out-of-range coordinate [$ix, $iy] -> [$cx, $cy]"
            markRepaired()
        }
        return NormalizedPoint(cx, cy)
    }

    private fun regexFallback(text: String, warnings: MutableList<String>): MaiUiAction {
        val actionStr = ACTION_REGEX.find(text)?.groupValues?.get(1)
            ?: throw IllegalArgumentException("could not extract MAI-UI action from response")
        val kind = MaiUiActionType.fromWire(actionStr)
            ?: throw IllegalArgumentException("unsupported MAI-UI action: $actionStr")
        warnings += "extracted action via regex fallback"

        fun parseNums(regex: Regex): NormalizedPoint? {
            val raw = regex.find(text)?.groupValues?.get(1) ?: return null
            val nums = raw.split(',').mapNotNull { it.trim().toDoubleOrNull() }
            return when (nums.size) {
                2 -> NormalizedPoint(
                    nums[0].roundToInt().coerceIn(0, CoordinateMapper.SCALE_MAX),
                    nums[1].roundToInt().coerceIn(0, CoordinateMapper.SCALE_MAX),
                )
                4 -> NormalizedPoint(
                    ((nums[0] + nums[2]) / 2.0).roundToInt().coerceIn(0, CoordinateMapper.SCALE_MAX),
                    ((nums[1] + nums[3]) / 2.0).roundToInt().coerceIn(0, CoordinateMapper.SCALE_MAX),
                )
                else -> null
            }
        }

        val coord = parseNums(COORD_REGEX)
        val startCoord = parseNums(START_COORD_REGEX)
        val endCoord = parseNums(END_COORD_REGEX)
        val textVal = TEXT_REGEX.find(text)?.groupValues?.get(1)
            ?.replace("\\n", "\n")
            ?.replace("\\\"", "\"")
            ?.replace("\\'", "'")
        var directionVal = DIR_REGEX.find(text)?.groupValues?.get(1)?.lowercase()
        val buttonVal = BUTTON_REGEX.find(text)?.groupValues?.get(1)?.lowercase()
        val statusVal = STATUS_REGEX.find(text)?.groupValues?.get(1)?.lowercase()

        if (kind == MaiUiActionType.SWIPE && directionVal !in setOf("up", "down", "left", "right")) {
            directionVal = inferSwipeDirection(coord ?: startCoord, endCoord)
        }

        validateFields(kind, coord, startCoord, endCoord, textVal, directionVal, buttonVal)

        return MaiUiAction(
            action = kind,
            coordinate = coord,
            startCoordinate = startCoord,
            endCoordinate = endCoord,
            text = textVal,
            direction = directionVal,
            button = buttonVal,
            status = statusVal,
        )
    }

    private fun inferSwipeDirection(from: NormalizedPoint?, to: NormalizedPoint?): String? {
        if (from == null || to == null) return null
        val dx = to.x - from.x
        val dy = to.y - from.y
        return if (kotlin.math.abs(dy) >= kotlin.math.abs(dx)) {
            if (dy >= 0) "down" else "up"
        } else {
            if (dx >= 0) "right" else "left"
        }
    }

    private fun validateFields(
        kind: MaiUiActionType,
        coord: NormalizedPoint?,
        startCoord: NormalizedPoint?,
        endCoord: NormalizedPoint?,
        textVal: String?,
        directionVal: String?,
        buttonVal: String?,
    ) {
        when (kind) {
            MaiUiActionType.CLICK,
            MaiUiActionType.LONG_PRESS,
            -> require(coord != null) { "${kind.wire} requires coordinate [x, y]" }

            MaiUiActionType.DRAG -> require(startCoord != null && endCoord != null) {
                "drag requires start_coordinate and end_coordinate"
            }

            MaiUiActionType.SWIPE -> require(directionVal in setOf("up", "down", "left", "right")) {
                "swipe requires direction in {up, down, left, right}"
            }

            MaiUiActionType.TYPE,
            MaiUiActionType.OPEN,
            -> require(!textVal.isNullOrEmpty()) { "${kind.wire} requires non-empty text" }

            MaiUiActionType.SYSTEM_BUTTON -> require(buttonVal in setOf("back", "home", "menu", "enter")) {
                "system_button requires button in {back, home, menu, enter}"
            }

            MaiUiActionType.ASK_USER,
            MaiUiActionType.ANSWER,
            MaiUiActionType.WAIT,
            MaiUiActionType.TERMINATE,
            -> Unit
        }
    }
}
