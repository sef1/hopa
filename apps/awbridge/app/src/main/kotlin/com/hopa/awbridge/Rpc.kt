package com.hopa.awbridge

import java.io.BufferedReader
import java.io.PrintStream
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put

/**
 * Bidirectional JSON-lines channel. This process owns the AgentLoop; the
 * peer (the AndroidWorld Python harness) serves device and scorer calls.
 * Every call blocks the loop until the peer answers, so the loop sees the real
 * post-action screen, never a stub.
 */
class RpcChannel(private val input: BufferedReader, private val output: PrintStream) {
    private val mutex = Mutex()
    private var nextId = 1L
    val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }

    suspend fun call(method: String, params: JsonObject = JsonObject(emptyMap())): JsonObject =
        mutex.withLock {
            val id = nextId++
            val req = buildJsonObject {
                put("id", id)
                put("method", method)
                put("params", params)
            }
            output.println(json.encodeToString(JsonElement.serializer(), req))
            output.flush()
            val line = input.readLine() ?: throw RpcException("peer closed while waiting for $method")
            val msg = json.parseToJsonElement(line).jsonObject
            val got = msg["id"]?.jsonPrimitive?.contentOrNull?.toLongOrNull()
            if (got != id) throw RpcException("out of order reply for $method: wanted $id got $got")
            val err = msg["error"]?.jsonPrimitive?.contentOrNull
            if (err != null) throw RpcException("$method failed: $err")
            msg["result"]?.jsonObject ?: JsonObject(emptyMap())
        }

    /** One-way event; the peer does not answer. */
    fun notify(event: String, body: JsonObject) {
        val msg = buildJsonObject {
            put("event", event)
            put("body", body)
        }
        output.println(json.encodeToString(JsonElement.serializer(), msg))
        output.flush()
    }

    fun readLineOrNull(): String? = input.readLine()
}

class RpcException(message: String) : RuntimeException(message)

fun str(v: String?): JsonElement = if (v == null) kotlinx.serialization.json.JsonNull else JsonPrimitive(v)
