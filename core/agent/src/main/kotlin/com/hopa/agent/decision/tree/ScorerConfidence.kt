package com.hopa.agent.decision.tree

import kotlin.math.exp

/**
 * Shared softmax, confidence, and margin gate for the `mmbert` / `sef1`
 * primary scorer. Used by both [TreeRankerDecisionPolicy] and `awbridge`
 * [ScorerPolicy] so primary-vs-fallback routing thresholds never drift.
 */
object ScorerConfidence {
    const val VETO_FLOOR = -1e29

    data class Assessment(
        val topIndex: Int,
        val topProbability: Double,
        val runnerUpProbability: Double,
        val margin: Double,
        val missReason: String? = null,
    )

    fun assess(scores: FloatArray, minConfidence: Double, minMargin: Double): Assessment = assess(
        scores = scores.map { it.toDouble() },
        minConfidence = minConfidence,
        minMargin = minMargin,
    )

    fun assess(scores: List<Double>, minConfidence: Double, minMargin: Double): Assessment {
        val finiteIndices = scores.indices.filter { index ->
            val v = scores[index]
            v.isFinite() && v > VETO_FLOOR
        }
        if (finiteIndices.isEmpty()) {
            return Assessment(
                topIndex = -1,
                topProbability = 0.0,
                runnerUpProbability = 0.0,
                margin = 0.0,
                missReason = "no_finite_scores",
            )
        }
        val maxLogit = finiteIndices.maxOf { scores[it] }
        val exps = DoubleArray(finiteIndices.size)
        var sum = 0.0
        for (k in finiteIndices.indices) {
            val e = exp(scores[finiteIndices[k]] - maxLogit)
            exps[k] = e
            sum += e
        }
        val probs = if (sum > 0.0) {
            DoubleArray(exps.size) { exps[it] / sum }
        } else {
            DoubleArray(exps.size) { 1.0 / exps.size }
        }

        var bestLocal = 0
        for (k in probs.indices) {
            if (probs[k] > probs[bestLocal]) bestLocal = k
        }
        var runnerUp = 0.0
        for (k in probs.indices) {
            if (k != bestLocal) runnerUp = maxOf(runnerUp, probs[k])
        }
        val topProb = probs[bestLocal]
        val margin = topProb - runnerUp.coerceAtLeast(0.0)
        val missReason = when {
            topProb < minConfidence -> "low_confidence"
            finiteIndices.size >= 2 && margin < minMargin -> "low_margin"
            else -> null
        }
        return Assessment(
            topIndex = finiteIndices[bestLocal],
            topProbability = topProb,
            runnerUpProbability = runnerUp,
            margin = margin,
            missReason = missReason,
        )
    }
}
