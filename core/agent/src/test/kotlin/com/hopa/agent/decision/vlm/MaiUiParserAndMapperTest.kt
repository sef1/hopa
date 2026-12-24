package com.hopa.agent.decision.vlm

import com.hopa.agent.action.ScrollGeometry
import com.hopa.agent.decision.Decision
import com.hopa.contracts.ports.InstalledApp
import com.hopa.contracts.wire.ActionKind
import com.hopa.contracts.wire.ScreenSize
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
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
            wrap("""{"action":"system_button","button":"home"}""") to MaiUiActionType.SYSTEM_BUTTON,
            wrap("""{"action":"system_button","button":"menu"}""") to MaiUiActionType.SYSTEM_BUTTON,
            wrap("""{"action":"system_button","button":"enter"}""") to MaiUiActionType.SYSTEM_BUTTON,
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

    @Test
    fun maps_system_button_enter_menu_back_home_to_actions_and_gates_unknown() {
        val geometry = DisplayGeometry(width = 1080, height = 2400)

        for (btn in listOf("enter", "menu")) {
            val raw = """<thinking>press $btn</thinking>""" +
                """<tool_call>{"name":"mobile_use","arguments":""" +
                """{"action":"system_button","button":"$btn"}}</tool_call>"""
            val parsed = MaiUiOutputParser.parse(raw)
            val adapted = MaiUiActionAdapter.toDecision(parsed, geometry)
            assertFalse(adapted.requiresConfirmation)
            assertEquals(null, adapted.unsupportedReason)
            assertTrue(adapted.decision is Decision.Act)
            val act = (adapted.decision as Decision.Act).action
            assertEquals(ActionKind.UI_KEY.wire, act.kind)
            assertEquals(btn, act.text)
        }

        val back = MaiUiActionAdapter.toDecision(
            MaiUiParsedResponse("back", MaiUiAction(MaiUiActionType.SYSTEM_BUTTON, button = "back")),
            geometry,
        )
        assertEquals(ActionKind.UI_BACK.wire, (back.decision as Decision.Act).action.kind)

        val home = MaiUiActionAdapter.toDecision(
            MaiUiParsedResponse("home", MaiUiAction(MaiUiActionType.SYSTEM_BUTTON, button = "home")),
            geometry,
        )
        assertEquals(ActionKind.UI_HOME.wire, (home.decision as Decision.Act).action.kind)

        val unknown = MaiUiActionAdapter.toDecision(
            MaiUiParsedResponse("power", MaiUiAction(MaiUiActionType.SYSTEM_BUTTON, button = "power")),
            geometry,
        )
        assertTrue(unknown.decision is Decision.Ask)
        assertTrue(unknown.requiresConfirmation)
        assertEquals("unsupported system_button: power", unknown.unsupportedReason)
    }

    @Test
    fun resolve_package_name_matches_package_and_non_blank_labels() {
        val apps = listOf(
            InstalledApp("com.android.empty", ""),
            InstalledApp("com.android.settings", "Settings"),
            InstalledApp("net.gsantner.markor", "Markor"),
        )
        assertEquals("com.android.settings", MaiUiActionAdapter.resolvePackageName("Settings", apps))
        assertEquals("com.android.settings", MaiUiActionAdapter.resolvePackageName("com.android.settings", apps))
        assertEquals("net.gsantner.markor", MaiUiActionAdapter.resolvePackageName("markor notes", apps))
        assertEquals("UnknownApp", MaiUiActionAdapter.resolvePackageName("UnknownApp", apps))
    }

    @Test
    fun coordinateless_swipe_aligns_scroll_geometry_finger_direction_with_coordinate_swipe() {
        val geometry = DisplayGeometry(width = 1080, height = 2400)
        val screen = ScreenSize(width = 1080, height = 2400)
        val scroll = ScrollGeometry()

        val cases = listOf(
            "up" to "down",
            "down" to "up",
            "left" to "left",
            "right" to "right",
        )
        for ((fingerDir, expectedScrollDir) in cases) {
            val noCoord = MaiUiActionAdapter.toDecision(
                MaiUiParsedResponse(
                    "swipe $fingerDir",
                    MaiUiAction(MaiUiActionType.SWIPE, direction = fingerDir),
                ),
                geometry,
            )
            val scrollAct = (noCoord.decision as Decision.Act).action
            assertEquals(ActionKind.UI_SCROLL.wire, scrollAct.kind)
            assertEquals(expectedScrollDir, scrollAct.direction, "dir=$fingerDir")

            val scrollPts = scroll.swipe(screen, scrollAct.direction!!)
            val withCoord = MaiUiActionAdapter.toDecision(
                MaiUiParsedResponse(
                    "swipe $fingerDir",
                    MaiUiAction(
                        MaiUiActionType.SWIPE,
                        coordinate = NormalizedPoint(500, 500),
                        direction = fingerDir,
                    ),
                ),
                geometry,
            )
            val swipeAct = (withCoord.decision as Decision.Act).action
            assertEquals(ActionKind.UI_SWIPE.wire, swipeAct.kind)

            // Both branches must move the finger in the exact same direction.
            val scrollDx = scrollPts[2] - scrollPts[0]
            val scrollDy = scrollPts[3] - scrollPts[1]
            val swipeDx = swipeAct.toX!! - swipeAct.x!!
            val swipeDy = swipeAct.toY!! - swipeAct.y!!
            assertEquals(swipeDx.compareTo(0), scrollDx.compareTo(0), "dx sign for $fingerDir")
            assertEquals(swipeDy.compareTo(0), scrollDy.compareTo(0), "dy sign for $fingerDir")
        }
    }

    @Test
    fun swipe_with_start_coordinate_maps_to_ui_swipe_preserving_endpoints() {
        val geometry = DisplayGeometry(width = 1080, height = 2400)
        val parsed = MaiUiOutputParser.parse(
            """<tool_call>{"name":"mobile_use","arguments":{"action":"swipe","start_coordinate":[836,342],"end_coordinate":[163,342],"direction":"left"}}</tool_call>""",
        )
        assertEquals(null, parsed.action.coordinate)
        assertEquals(NormalizedPoint(836, 342), parsed.action.startCoordinate)
        assertEquals(NormalizedPoint(163, 342), parsed.action.endCoordinate)

        val adapted = MaiUiActionAdapter.toDecision(parsed, geometry)
        val act = (adapted.decision as Decision.Act).action
        assertEquals(ActionKind.UI_SWIPE.wire, act.kind)
        assertEquals("left", act.direction)
        val expectedStart = CoordinateMapper.toPixels(NormalizedPoint(836, 342), geometry)
        val expectedEnd = CoordinateMapper.toPixels(NormalizedPoint(163, 342), geometry)
        assertEquals(expectedStart.x, act.x)
        assertEquals(expectedStart.y, act.y)
        assertEquals(expectedEnd.x, act.toX)
        assertEquals(expectedEnd.y, act.toY)
    }

    @Test
    fun repairs_q8_stray_arguments_quote_and_trailing_slash_comments() {
        // STRAY_ARGS_QUOTE: `" "arguments"` before the arguments object.
        val strayArgs = "<tool_call>{\"name\":\"mobile_use\", \" \"arguments\":" +
            "{\"action\":\"click\",\"coordinate\":[250,500]}}</tool_call>"
        val parsedStray = MaiUiOutputParser.parse(strayArgs)
        assertEquals(MaiUiActionType.CLICK, parsedStray.action.action)
        assertEquals(NormalizedPoint(250, 500), parsedStray.action.coordinate)

        // TRAILING_SLASH_COMMENT: trailing `}}//}` stripped cleanly.
        val trailingSlash = "<tool_call>{\"name\":\"mobile_use\",\"arguments\":" +
            "{\"action\":\"type\",\"text\":\"hello\"}}//}</tool_call>"
        val parsedSlash = MaiUiOutputParser.parse(trailingSlash)
        assertEquals(MaiUiActionType.TYPE, parsedSlash.action.action)
        assertEquals("hello", parsedSlash.action.text)

        // A legitimate `//` URL inside `text` is preserved.
        val urlInsideText = "<tool_call>{\"name\":\"mobile_use\",\"arguments\":" +
            "{\"action\":\"type\",\"text\":\"https://example.com/a\"}}</tool_call>"
        val parsedUrl = MaiUiOutputParser.parse(urlInsideText)
        assertEquals(MaiUiActionType.TYPE, parsedUrl.action.action)
        assertEquals("https://example.com/a", parsedUrl.action.text)

        // `} // bar` inside `text` is preserved, even when a real trailing `//}` follows outside.
        val braceSlashInsideText = "<tool_call>{\"name\":\"mobile_use\",\"arguments\":" +
            "{\"action\":\"type\",\"text\":\"foo} // bar\"}}</tool_call>"
        val parsedBraceSlash = MaiUiOutputParser.parse(braceSlashInsideText)
        assertEquals(MaiUiActionType.TYPE, parsedBraceSlash.action.action)
        assertEquals("foo} // bar", parsedBraceSlash.action.text)

        val braceSlashAndTrailing = "<tool_call>{\"name\":\"mobile_use\",\"arguments\":" +
            "{\"action\":\"type\",\"text\":\"foo} // bar\"}} //}</tool_call>"
        val parsedBraceAndTrailing = MaiUiOutputParser.parse(braceSlashAndTrailing)
        assertEquals(MaiUiActionType.TYPE, parsedBraceAndTrailing.action.action)
        assertEquals("foo} // bar", parsedBraceAndTrailing.action.text)

        // Single-quoted malformed JSON + trailing `//}` is repaired and sets repaired == true.
        val singleQuoteWithTrailingSlash = "<tool_call>{'name':'mobile_use','arguments':" +
            "{'action':'type','text':'hello'}}//}</tool_call>"
        val parsedSingleSlash = MaiUiOutputParser.parse(singleQuoteWithTrailingSlash)
        assertTrue(parsedSingleSlash.repaired)
        assertEquals(MaiUiActionType.TYPE, parsedSingleSlash.action.action)
        assertEquals("hello", parsedSingleSlash.action.text)
    }

    @Test
    fun type_preserves_optional_coordinate_and_maps_pixels() {
        val geometry = DisplayGeometry(width = 1000, height = 2000)

        val withoutCoord = MaiUiActionAdapter.toDecision(
            MaiUiParsedResponse(
                thinking = "type query",
                action = MaiUiAction(action = MaiUiActionType.TYPE, text = "pixel 9"),
            ),
            geometry,
        )
        val actNoCoord = (withoutCoord.decision as Decision.Act).action
        assertEquals(ActionKind.UI_TYPE.wire, actNoCoord.kind)
        assertEquals("pixel 9", actNoCoord.text)
        assertNull(actNoCoord.x)
        assertNull(actNoCoord.y)

        val withCoord = MaiUiActionAdapter.toDecision(
            MaiUiParsedResponse(
                thinking = "type into search box",
                action = MaiUiAction(
                    action = MaiUiActionType.TYPE,
                    coordinate = NormalizedPoint(500, 250),
                    text = "pixel 9",
                ),
            ),
            geometry,
        )
        val actWithCoord = (withCoord.decision as Decision.Act).action
        assertEquals(ActionKind.UI_TYPE.wire, actWithCoord.kind)
        assertEquals("pixel 9", actWithCoord.text)
        // NormalizedPoint(500, 250) on 1000x2000 -> (500 / 999 * 999 = 500, 250 / 999 * 1999 = 500)
        assertEquals(500, actWithCoord.x)
        assertEquals(500, actWithCoord.y)
    }

    @Test
    fun infers_terminate_action_when_status_omits_action() {
        val toolWrapped = """<tool_call>{"name":"mobile_use","arguments":{"status":"success"}}</tool_call>"""
        val parsedWrapped = MaiUiOutputParser.parse(toolWrapped)
        assertTrue(parsedWrapped.repaired)
        assertEquals(MaiUiActionType.TERMINATE, parsedWrapped.action.action)
        assertEquals("success", parsedWrapped.action.status)

        val rawStatusFail = """{"status":"fail"}"""
        val parsedRawFail = MaiUiOutputParser.parse(rawStatusFail)
        assertTrue(parsedRawFail.repaired)
        assertEquals(MaiUiActionType.TERMINATE, parsedRawFail.action.action)
        assertEquals("fail", parsedRawFail.action.status)

        // Malformed status-only payload also recovers via regex fallback.
        val regexStatus = """<tool_call>{status="success"</tool_call>"""
        val parsedRegex = MaiUiOutputParser.parse(regexStatus)
        assertTrue(parsedRegex.repaired)
        assertEquals(MaiUiActionType.TERMINATE, parsedRegex.action.action)
        assertEquals("success", parsedRegex.action.status)
    }
}
