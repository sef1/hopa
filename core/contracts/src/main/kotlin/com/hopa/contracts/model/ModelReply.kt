package com.hopa.contracts.model

import com.hopa.contracts.telemetry.ModelRuntimeMetrics

data class ModelReply(
    val text: String,
    val usage: ModelUsage = ModelUsage(),
    val telemetry: ModelRuntimeMetrics? = null,
)
