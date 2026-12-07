package com.hopa.agent.decision.tree

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ScorerConfidenceTest {

    @Test
    fun confidence_and_margin_thresholds_match_python_parity_vectors() {
        val confident = ScorerConfidence.assess(
            scores = listOf(5.0, 0.0, 0.0),
            minConfidence = 0.30,
            minMargin = 0.10,
        )
        assertNull(confident.missReason)
        assertEquals(0, confident.topIndex)
        assertTrue(confident.topProbability > 0.9)

        val lowConfidence = ScorerConfidence.assess(
            scores = listOf(0.1, 0.05, 0.0, 0.0),
            minConfidence = 0.35,
            minMargin = 0.10,
        )
        assertEquals("low_confidence", lowConfidence.missReason)

        val lowMargin = ScorerConfidence.assess(
            scores = listOf(1.0, 0.99, -5.0),
            minConfidence = 0.30,
            minMargin = 0.10,
        )
        assertEquals("low_margin", lowMargin.missReason)

        val noFinite = ScorerConfidence.assess(
            scores = listOf(-1e30, Double.NaN, Double.POSITIVE_INFINITY),
            minConfidence = 0.30,
            minMargin = 0.10,
        )
        assertEquals("no_finite_scores", noFinite.missReason)
        assertEquals(-1, noFinite.topIndex)

        val vetoedRunnerUpStillConfident = ScorerConfidence.assess(
            scores = floatArrayOf(2.0f, -1e30f),
            minConfidence = 0.30,
            minMargin = 0.10,
        )
        assertNull(vetoedRunnerUpStillConfident.missReason)
        assertEquals(0, vetoedRunnerUpStillConfident.topIndex)
        assertEquals(1.0, vetoedRunnerUpStillConfident.topProbability, 1e-9)
    }
}
