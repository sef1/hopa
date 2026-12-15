package com.hopa.awbridge

import com.hopa.contracts.ports.DevicePort
import com.hopa.contracts.ports.InstalledApp
import com.hopa.contracts.wire.Observation
import com.hopa.contracts.wire.ObservationNode
import com.hopa.contracts.wire.ScreenSize
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put

/**
 * DevicePort whose every call goes to the AndroidWorld harness. observe()
 * returns whatever the emulator shows now; nothing is cached across actions
 * except the last tree, which only resolves a ref to a point.
 */
class RpcDevice(private val rpc: RpcChannel) : DevicePort {
    private var last: Observation? = null
    var observeCount = 0
        private set

    override suspend fun observe(): Observation {
        val r = rpc.call("device.observe")
        observeCount++
        val tree = rpc.json.decodeFromJsonElement(ObservationNode.serializer(), r["tree"] as JsonObject)
        val obs = Observation(
            id = "aw-obs-$observeCount",
            timestamp = System.currentTimeMillis(),
            screenSize = ScreenSize(r["width"]!!.jsonPrimitive.int, r["height"]!!.jsonPrimitive.int),
            focus = r["focus"]?.jsonPrimitive?.contentOrNull.orEmpty(),
            text = r["text"]?.jsonPrimitive?.contentOrNull.orEmpty(),
            tree = tree,
            app = r["app"]?.jsonPrimitive?.contentOrNull.orEmpty(),
        )
        last = obs
        return obs
    }

    private fun find(node: ObservationNode, ref: String): ObservationNode? {
        if (node.ref == ref) return node
        for (c in node.children) find(c, ref)?.let { return it }
        return null
    }

    private fun point(ref: String?, x: Int?, y: Int?): Pair<Int?, Int?> {
        if (x != null && y != null) return x to y
        val b = ref?.let { r -> last?.tree?.let { find(it, r) } }?.bounds
        if (b != null && b.size == 4) return (b[0] + b[2]) / 2 to (b[1] + b[3]) / 2
        return null to null
    }

    private fun xy(ref: String?, x: Int?, y: Int?) = buildJsonObject {
        put("ref", ref?.let { JsonPrimitive(it) } ?: kotlinx.serialization.json.JsonNull)
        val p = point(ref, x, y)
        put("x", p.first?.let { JsonPrimitive(it) } ?: kotlinx.serialization.json.JsonNull)
        put("y", p.second?.let { JsonPrimitive(it) } ?: kotlinx.serialization.json.JsonNull)
    }

    override suspend fun tap(ref: String?, x: Int?, y: Int?) { rpc.call("device.tap", xy(ref, x, y)) }
    override suspend fun doubleTap(ref: String?, x: Int?, y: Int?) { rpc.call("device.double_tap", xy(ref, x, y)) }
    override suspend fun longPress(ref: String?, x: Int?, y: Int?) { rpc.call("device.long_press", xy(ref, x, y)) }
    override suspend fun type(text: String, ref: String?) {
        rpc.call("device.type", buildJsonObject {
            put("text", text)
            put("ref", ref?.let { JsonPrimitive(it) } ?: kotlinx.serialization.json.JsonNull)
        })
    }
    override suspend fun swipe(fromX: Int, fromY: Int, toX: Int, toY: Int, velocity: Int) {
        rpc.call("device.swipe", buildJsonObject {
            put("x1", fromX); put("y1", fromY); put("x2", toX); put("y2", toY)
        })
    }
    override suspend fun pressBack() { rpc.call("device.back") }
    override suspend fun pressHome() { rpc.call("device.home") }
    override suspend fun pressKey(key: String) {
        rpc.call("device.key", buildJsonObject { put("key", key) })
    }
    override suspend fun launch(packageName: String) {
        rpc.call("device.launch", buildJsonObject { put("app", packageName) })
    }
    override suspend fun stop(packageName: String) {
        rpc.call("device.stop", buildJsonObject { put("app", packageName) })
    }
    override suspend fun foreground(): String =
        rpc.call("device.foreground")["app"]?.jsonPrimitive?.contentOrNull.orEmpty()
    override suspend fun screenshot(): ByteArray? {
        val r = runCatching { rpc.call("device.screenshot") }.getOrNull() ?: return null
        val b64 = r["b64"]?.jsonPrimitive?.contentOrNull
            ?: r["png_b64"]?.jsonPrimitive?.contentOrNull
            ?: r["jpeg_b64"]?.jsonPrimitive?.contentOrNull
            ?: return null
        if (b64.isBlank()) return null
        return runCatching { java.util.Base64.getDecoder().decode(b64) }.getOrNull()
    }
    override suspend fun screenshotForVision(): ByteArray? = screenshot()
    override suspend fun apps(): List<InstalledApp> =
        (rpc.call("device.apps")["apps"] as? JsonArray ?: JsonArray(emptyList())).map {
            val o = it.jsonObject
            InstalledApp(o["package"]!!.jsonPrimitive.content, o["label"]!!.jsonPrimitive.content)
        }
}
