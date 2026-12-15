package com.hopa.awbridge

import com.hopa.agent.action.ActionExecutor
import com.hopa.agent.action.ApprovalPolicy
import com.hopa.agent.decision.vlm.MaiUiConfig
import com.hopa.agent.loop.AgentLoop
import com.hopa.agent.loop.LoopConfig
import com.hopa.catalog.data.ApprovalPolicyData
import com.hopa.catalog.store.CatalogSnapshot
import com.hopa.contracts.approval.ApprovalGateway
import com.hopa.contracts.approval.ApprovalRequest
import com.hopa.contracts.ports.Clock
import com.hopa.contracts.turn.TurnContext
import com.hopa.runlog.record.RunRecordFactory
import com.hopa.runlog.store.InMemoryRunRecorder
import com.hopa.runlog.telemetry.JsonlModelTelemetryLogger
import com.hopa.runlog.telemetry.ModelCallTimer
import java.io.File
import java.io.PrintStream
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import kotlinx.serialization.json.put

/** Approval is denied and reported: payment screens/actions never run in a benchmark. */
class DenyGateway(private val rpc: RpcChannel) : ApprovalGateway {
    override suspend fun approve(request: ApprovalRequest): Boolean {
        rpc.notify("approval_denied", buildJsonObject { put("title", request.title) })
        return false
    }
}

/** Benchmark-only auto-approval gateway enabled explicitly via `"auto_approve": true` in the RPC `"run"` command. */
class AutoApproveGateway(private val rpc: RpcChannel) : ApprovalGateway {
    override suspend fun approve(request: ApprovalRequest): Boolean {
        rpc.notify("approval_approved", buildJsonObject { put("title", request.title) })
        return true
    }
}

internal fun parseAutoApprove(cmd: JsonObject): Boolean =
    cmd["auto_approve"]?.jsonPrimitive?.booleanOrNull == true

internal fun approvalGatewayFor(autoApprove: Boolean, rpc: RpcChannel): ApprovalGateway =
    if (autoApprove) AutoApproveGateway(rpc) else DenyGateway(rpc)

class SystemClock : Clock {
    override fun nowMillis(): Long = System.currentTimeMillis()
    override suspend fun sleep(millis: Long) { if (millis > 0) delay(millis) }
}

fun main() {
    // Protocol owns stdout; anything else goes to stderr.
    val realOut = PrintStream(System.out, true, "UTF-8")
    System.setOut(System.err)
    val rpc = RpcChannel(System.`in`.bufferedReader(Charsets.UTF_8), realOut)
    val first = rpc.readLineOrNull() ?: return
    val cmd = rpc.json.parseToJsonElement(first).jsonObject
    val goal = cmd["goal"]!!.jsonPrimitive.content
    val maxSteps = cmd["max_steps"]?.jsonPrimitive?.int ?: 14
    val settle = cmd["settle_ms"]?.jsonPrimitive?.long ?: 0L
    val runId = cmd["run_id"]?.jsonPrimitive?.content ?: "aw-run"
    val fallbackEnabled = cmd["vlm_fallback"]?.jsonPrimitive?.booleanOrNull
        ?: (System.getenv("HOPA_MAI_UI_FALLBACK") == "1")
    val autoApprove = parseAutoApprove(cmd)
    val baseConfig = MaiUiConfig.fromEnvAndProperties()
    val config = baseConfig.copy(
        primaryConfidenceThreshold = cmd["confidence_threshold"]?.jsonPrimitive?.doubleOrNull
            ?: baseConfig.primaryConfidenceThreshold,
        primaryMinMargin = cmd["min_margin"]?.jsonPrimitive?.doubleOrNull
            ?: baseConfig.primaryMinMargin,
        maxSteps = maxSteps,
    )
    val telemetryPath = cmd["telemetry_log"]?.jsonPrimitive?.contentOrNull
        ?: System.getenv("HOPA_TELEMETRY_LOG")
    val telemetryLogger = telemetryPath?.takeIf { it.isNotBlank() }?.let { path ->
        JsonlModelTelemetryLogger(
            file = File(path),
            redactSensitiveText = config.redactTelemetryText,
            redactTypedPayloads = config.redactTypedPayloads,
        )
    }
    val telemetryTimer = telemetryLogger?.let { ModelCallTimer(it) }
    runBlocking {
        val clock = SystemClock()
        val device = RpcDevice(rpc)
        val recorder = InMemoryRunRecorder()
        val executor = ActionExecutor(
            device = device, browser = null, system = null, sandbox = null,
            policy = { ApprovalPolicy(autonomous = true) },
            approval = approvalGatewayFor(autoApprove, rpc),
            recorder = recorder, factory = RunRecordFactory(clock), clock = clock,
        )
        val knowledge = CatalogSnapshot("aw", emptyList(), emptyList(), ApprovalPolicyData, emptyList())
        val loop = AgentLoop(
            policy = ScorerPolicy(
                rpc = rpc,
                fallbackEnabled = fallbackEnabled,
                config = config,
                timer = telemetryTimer,
                runId = runId,
            ),
            device = device, executor = executor,
            recorder = recorder, clock = clock,
            config = LoopConfig(maxSteps = maxSteps, settleMillis = settle),
            knowledge = knowledge,
            captureScreenshotForFallback = fallbackEnabled,
        )
        val installedApps = if (fallbackEnabled) {
            runCatching { device.apps() }.getOrDefault(emptyList())
        } else {
            emptyList()
        }
        val result = loop.run(runId, "trace-$runId", TurnContext(goal = goal, installedApps = installedApps))
        rpc.notify("done", buildJsonObject {
            put("answer", result.answer)
            put("error", result.error?.message)
            put("steps", JsonArray(result.records.map { r ->
                buildJsonObject {
                    put("step", r.step); put("kind", r.action.kind); put("ref", r.action.ref)
                    put("executed", r.executed); put("verified", r.verified); put("error", r.error)
                    put("approved", r.approved)
                    put("changed", r.beforeHash != r.afterHash)
                }
            }))
            put("chain_ok", recorder.verify(runId))
        })
    }
}
