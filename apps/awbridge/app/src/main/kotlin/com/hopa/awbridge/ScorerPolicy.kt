package com.hopa.awbridge

import com.hopa.agent.decision.Decision
import com.hopa.agent.decision.DecisionInput
import com.hopa.agent.decision.DecisionOutcome
import com.hopa.agent.decision.DecisionPolicy
import com.hopa.contracts.wire.Action
import com.hopa.contracts.wire.Observation
import com.hopa.contracts.wire.ObservationNode
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put

/** One way forward on the current screen, before scoring. */
data class Cand(val id: String, val action: Action?, val kind: String, val node: ObservationNode?, val text: String?)

/** Why a node could not become a candidate; counted so unsupported cases are explicit. */
data class Unsupported(val ref: String, val reason: String)

class CandidateBuilder {
    private fun walk(n: ObservationNode, out: MutableList<ObservationNode>) {
        out += n
        n.children.forEach { walk(it, out) }
    }

    fun isEditable(n: ObservationNode) = n.type.contains("EditText", true) || n.type.equals("edit", true)

    /**
     * The candidate set the checkpoint was trained on: visible interactable nodes
     * (the harness drops nodes with no text/description/hint/resource id), plus the
     * fixed actions. How a chosen candidate becomes an Action is resolved later.
     */
    fun build(obs: Observation): List<Cand> {
        val nodes = mutableListOf<ObservationNode>()
        walk(obs.tree, nodes)
        val out = mutableListOf<Cand>()
        for (n in nodes) {
            if (!n.visible || !n.enabled || n.ref.isBlank() || n.ref == "root") continue
            if (!(n.clickable || n.scrollable || isEditable(n))) continue
            out += Cand("node:${n.ref}", null, "node", n, null)
        }
        for (d in listOf("up", "down", "left", "right")) {
            out += Cand("scroll:$d", Action(kind = "ui.scroll", direction = d), "scroll", null, null)
        }
        out += Cand("back", Action(kind = "ui.back"), "back", null, null)
        out += Cand("home", Action(kind = "ui.home"), "home", null, null)
        out += Cand("open_app", null, "open_app", null, null)
        out += Cand("finish", null, "finish", null, null)
        return out
    }
}

/**
 * The checkpoint ranks; HOPA's loop executes. Scores come from the peer so the
 * GGUF scorer stays outside this process.
 */
class ScorerPolicy(private val rpc: RpcChannel) : DecisionPolicy {
    override val name: String = "external-ranker"
    private val builder = CandidateBuilder()
    private var unresolvedTotal = 0

    private fun describe(c: Cand): JsonObject = buildJsonObject {
        put("id", c.id)
        put("kind", c.kind)
        put("ref", c.node?.ref)
        put("editable", c.node?.let { builder.isEditable(it) } ?: false)
        put("direction", c.action?.direction)
    }

    /** Turn the ranked pick into an Action, or null with the reason when no source exists. */
    private suspend fun resolve(goal: String, c: Cand): Pair<Decision?, String?> {
        when (c.kind) {
            "node" -> {
                val n = c.node!!
                if (builder.isEditable(n)) {
                    val r = rpc.call("text.propose", buildJsonObject {
                        put("goal", goal); put("ref", n.ref)
                    })
                    val t = r["text"]?.jsonPrimitive?.contentOrNull
                        ?: return null to "no text for editable ${n.ref}"
                    return Decision.Act(Action(kind = "ui.type", ref = n.ref, text = t)) to null
                }
                return Decision.Act(Action(kind = "ui.tap", ref = n.ref)) to null
            }
            "open_app" -> {
                val r = rpc.call("app.propose", buildJsonObject { put("goal", goal) })
                val a = r["app"]?.jsonPrimitive?.contentOrNull ?: return null to "no app for goal"
                return Decision.Act(Action(kind = "ui.launch", app = a)) to null
            }
            "finish" -> {
                val a = rpc.call("answer.propose", buildJsonObject { put("goal", goal) })
                return Decision.Say(a["answer"]?.jsonPrimitive?.contentOrNull.orEmpty()) to null
            }
            else -> return Decision.Act(c.action!!) to null
        }
    }

    override suspend fun decide(input: DecisionInput): DecisionOutcome {
        val obs = input.observation ?: return DecisionOutcome(Decision.NoPath, policy = name)
        if (input.atStepLimit) return DecisionOutcome(Decision.Say("step limit"), policy = name)
        val goal = input.context.goal
        val cands = builder.build(obs)
        val reply = rpc.call("scorer.rank", buildJsonObject {
            put("goal", goal)
            put("step", input.step)
            put("app", obs.app)
            put("candidates", JsonArray(cands.map { describe(it) }))
        })
        val scores = reply["scores"]?.jsonArray?.map { it.jsonPrimitive.content.toDouble() }
            ?: return DecisionOutcome(Decision.NoPath, policy = name)
        require(scores.size == cands.size) { "scorer returned ${scores.size} scores for ${cands.size} candidates" }
        val order = cands.indices.sortedWith(compareByDescending<Int> { scores[it] }.thenBy { it })
        val skipped = mutableListOf<String>()
        for (i in order) {
            if (scores[i] <= -1e29 || scores[i].isNaN()) continue
            val (decision, why) = resolve(goal, cands[i])
            if (decision == null) {
                skipped += "${cands[i].id}: $why"
                unresolvedTotal++
                continue
            }
            rpc.notify("policy", buildJsonObject {
                put("step", input.step)
                put("candidates", cands.size)
                put("picked", cands[i].id)
                put("score", scores[i])
                put("rank", skipped.size)
                put("skipped_unresolved", JsonArray(skipped.map { JsonPrimitive(it) }))
                put("unresolved_total", unresolvedTotal)
            })
            return DecisionOutcome(decision, policy = name)
        }
        return DecisionOutcome(Decision.NoPath, policy = name)
    }
}
