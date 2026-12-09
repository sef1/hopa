package com.hopa.agent.decision.vlm

import com.hopa.agent.decision.Decision
import com.hopa.contracts.wire.ActionKind
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class MaiUiParserAndMapperTest {

    @Test
    fun parses_all_11_canonical_tool_calls() {
        fun wrap(args: String): String =
            """<thinking>step</thinking><tool_call>{"name":"mobile_use","arguments":$args}</tool_call>"""
        val cases = listOf(
            wrap("""{"action":"click","coordinate":[250,500]}""") to MaiUiActionType.CLICK,
            wrap("""{"action":"long_press","coordinate":[100,200]}""") to MaiUiActionType.LONG_PRESS,
            wrap("""{"action":"type","text":"pixel 9"}""") to MaiUiActionType.TYPE,
            wrap("""{"action":"swipe","direction":"up","coordinate":[500,700]}""") to MaiUiActionType.SWIPE,
            wrap(
                """{"action":"drag","start_coordinate":[100,500],"end_coordinate":[800,500]}""",
            ) to MaiUiActionType.DRAG,
            wrap("""{"action":"open","text":"Settings"}""") to MaiUiActionType.OPEN,
            wrap("""{"action":"system_button","button":"back"}""") to MaiUiActionType.SYSTEM_BUTTON,
            wrap("""{"action":"wait"}""") to MaiUiActionType.WAIT,
            wrap("""{"action":"ask_user","text":"Which date?"}""") to MaiUiActionType.ASK_USER,
            wrap("""{"action":"answer","text":"Wi-Fi is off."}""") to MaiUiActionType.ANSWER,
            wrap("""{"action":"terminate","status":"success"}""") to MaiUiActionType.TERMINATE,
        )
        for ((raw, expectedKind) in cases) {
            val parsed = MaiUiOutputParser.parse(raw)
            assertEquals(expectedKind, parsed.action.action)
            assertFalse(parsed.repaired, "unexpected repair for $raw")
        }
    }

    @Test
    fun repairs_4bit_quantization_malformed_json_and_tags() {
        // Case 1: single quotes, trailing comma, missing closing </tool_call> and missing }
        val drift1 = """
            Tap the search bar next.</think>
            <tool_call>
            {'name': 'mobile_use', 'arguments': {'action': 'click', 'coordinate': [100, 200, 300, 400],}
        """.trimIndent()
        val parsed1 = MaiUiOutputParser.parse(drift1)
        assertTrue(parsed1.repaired)
        assertEquals("Tap the search bar next.", parsed1.thinking)
        assertEquals(MaiUiActionType.CLICK, parsed1.action.action)
        assertEquals(NormalizedPoint(200, 300), parsed1.action.coordinate)

        // Case 2: unquoted keys + out-of-range coordinates clamped to 0..999
        val drift2 = """
            <thinking>Tap bottom right</thinking>
            <tool_call>{action: "click", coordinate: [1050, -10]}</tool_call>
        """.trimIndent()
        val parsed2 = MaiUiOutputParser.parse(drift2)
        assertTrue(parsed2.repaired)
        assertEquals(NormalizedPoint(999, 0), parsed2.action.coordinate)

        // Case 3: badly broken JSON recovered via regex fallback
        val drift3 = "<thinking>Enter query</thinking>" +
            """<tool_call>{"name":"mobile_use","arguments":{action="type", "text":"hello world"</tool_call>"""
        val parsed3 = MaiUiOutputParser.parse(drift3)
        assertTrue(parsed3.repaired)
        assertEquals(MaiUiActionType.TYPE, parsed3.action.action)
        assertEquals("hello world", parsed3.action.text)
    }

    @Test
    fun repairs_smart_quotes_and_infers_swipe_direction() {
        // Curly/smart quotes + direction-less swipe with a coordinate pair.
        val curly = "<thinking>open quick settings</thinking>" +
            "<tool_call>{\"name\":\"mobile_use\",\"arguments\":{\"action\":\"swipe\"," +
            "\"coordinate\":[706,28],\u201cend_coordinate\":[721,328]}}</tool_call>"
        val parsed = MaiUiOutputParser.parse(curly)
        assertTrue(parsed.repaired)
        assertEquals(MaiUiActionType.SWIPE, parsed.action.action)
        assertEquals(NormalizedPoint(706, 28), parsed.action.coordinate)
        assertEquals(NormalizedPoint(721, 328), parsed.action.endCoordinate)
        assertEquals("down", parsed.action.direction) // dy=300 dominates dx=15

        // A valid direction is left untouched.
        val valid = "<tool_call>{\"action\":\"swipe\",\"direction\":\"down\",\"coordinate\":[500,10]}</tool_call>"
        assertEquals("down", MaiUiOutputParser.parse(valid).action.direction)

        // Horizontal swipe is inferred from the coordinate pair.
        val horiz = "<tool_call>{\"action\":\"swipe\",\"coordinate\":[100,100]," +
            "\"end_coordinate\":[500,110]}</tool_call>"
        assertEquals("right", MaiUiOutputParser.parse(horiz).action.direction)

        // Duplicate `coordinate` key (swipe expressed as two coordinate keys),
        // with a missing closing brace.
        val dup = "<tool_call>{\"name\":\"mobile_use\",\"arguments\":{\"action\":\"swipe\"," +
            "\"coordinate\":[508,70],\"coordinate\":[86,899]}</tool_call>"
        val parsedDup = MaiUiOutputParser.parse(dup)
        assertTrue(parsedDup.repaired)
        assertEquals(MaiUiActionType.SWIPE, parsedDup.action.action)
        assertEquals(NormalizedPoint(508, 70), parsedDup.action.coordinate)
        assertEquals(NormalizedPoint(86, 899), parsedDup.action.endCoordinate)
        assertEquals("down", parsedDup.action.direction) // dy=829 dominates dx=-422

        // Single-quoted duplicate coordinate key (4-bit drift) is also renamed.
        val dupSingle = "<tool_call>{'action':'swipe','coordinate':[508,70]," +
            "'coordinate':[86,899]}</tool_call>"
        val parsedSingle = MaiUiOutputParser.parse(dupSingle)
        assertEquals(NormalizedPoint(508, 70), parsedSingle.action.coordinate)
        assertEquals(NormalizedPoint(86, 899), parsedSingle.action.endCoordinate)
        assertEquals("down", parsedSingle.action.direction)
    }

    @Test
    fun swipe_uses_explicit_end_coordinate() {
        val parsed = MaiUiParsedResponse(
            thinking = "swipe down",
            action = MaiUiAction(
                action = MaiUiActionType.SWIPE,
                coordinate = NormalizedPoint(500, 100),
                endCoordinate = NormalizedPoint(500, 400),
                direction = "down",
            ),
        )
        val geometry = DisplayGeometry(width = 1000, height = 2000)
        val adapted = MaiUiActionAdapter.toDecision(parsed, geometry)
        val act = (adapted.decision as Decision.Act).action
        assertEquals(ActionKind.UI_SWIPE.wire, act.kind)
        // start (500,100) -> (500,200); explicit end (500,400) -> (500,800),
        // not swipeEnd's 0.35*2000=700 offset
        assertEquals(500, act.x)
        assertEquals(200, act.y)
        assertEquals(500, act.toX)
        assertEquals(800, act.toY)
    }

    @Test
    fun maps_0_999_coordinates_with_resolution_orientation_and_insets() {
        // Portrait 1080x2400 full screen
        val portrait = DisplayGeometry(width = 1080, height = 2400, rotationDegrees = 0)
        assertEquals(PixelPoint(0, 0), CoordinateMapper.toPixels(NormalizedPoint(0, 0), portrait))
        assertEquals(PixelPoint(1079, 2399), CoordinateMapper.toPixels(NormalizedPoint(999, 999), portrait))
        assertEquals(PixelPoint(540, 1200), CoordinateMapper.toPixels(NormalizedPoint(500, 500), portrait))

        // Landscape rotation (90 deg with unrotated width/height supplied)
        val landscape = DisplayGeometry(width = 1080, height = 2400, rotationDegrees = 90)
        assertEquals(PixelPoint(2399, 1079), CoordinateMapper.toPixels(NormalizedPoint(999, 999), landscape))

        // System bar insets (100px status bar top, 120px nav bar bottom)
        val insetGeo = DisplayGeometry(
            width = 1080,
            height = 2400,
            insets = SystemBarInsets(left = 0, top = 100, right = 0, bottom = 120),
            mapWithinInsets = true,
        )
        assertEquals(PixelPoint(0, 100), CoordinateMapper.toPixels(NormalizedPoint(0, 0), insetGeo))
        assertEquals(PixelPoint(1079, 2279), CoordinateMapper.toPixels(NormalizedPoint(999, 999), insetGeo))
    }

    @Test
    fun validates_mmproj_rejects_4bit_quantization() {
        val bad = MaiUiConfig(
            llmGgufPath = "/models/MAI-UI-2B.Q4_K_M.gguf",
            mmprojGgufPath = "/models/MAI-UI-2B.mmproj-Q4_K_M.gguf",
        )
        assertTrue(bad.validateMmprojPrecision() != null)

        val goodQ8 = MaiUiConfig(
            llmGgufPath = "/models/MAI-UI-2B.Q4_K_M.gguf",
            mmprojGgufPath = "/models/MAI-UI-2B.mmproj-Q8_0.gguf",
        )
        assertEquals(null, goodQ8.validateMmprojPrecision())

        val goodF16 = MaiUiConfig(
            llmGgufPath = "/models/MAI-UI-2B.Q4_K_M.gguf",
            mmprojGgufPath = "/models/MAI-UI-2B.mmproj-f16.gguf",
        )
        assertEquals(null, goodF16.validateMmprojPrecision())
    }
}
