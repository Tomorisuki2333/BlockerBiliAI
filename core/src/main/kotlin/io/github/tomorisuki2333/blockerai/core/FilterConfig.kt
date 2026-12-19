package io.github.tomorisuki2333.blockerai.core

enum class DetectionMode(
    val prefValue: String,
    val title: String,
    val description: String
) {
    HYBRID(
        prefValue = "hybrid",
        title = "双引擎协同（推荐）",
        description = "多维加权打分先秒判高置信度鱼八股与明显真人，再把灰区评论批量交给内置本地 ONNX AI 精判，兼顾速度、省电与最高精准度"
    ),
    HEURISTIC_ONLY(
        prefValue = "heuristic",
        title = "仅多维加权打分引擎",
        description = "纯本地多维特征共现打分（已基于 2,578 条真实 B 站评论校准，无单字/关键词暴力一刀切），零 AI 内存占用、极速无延迟"
    ),
    AI_ONLY(
        prefValue = "ai",
        title = "仅本地 ONNX AI 模型",
        description = "跳过规则打分门槛，直接由内置蒸馏版 minirbt-h256 INT8 语义模型逐批评估（字数 ≥ 4 即判）"
    );

    companion object {
        fun fromPrefValue(raw: String?): DetectionMode {
            return entries.firstOrNull { it.prefValue == raw } ?: HYBRID
        }
    }
}

enum class SubReplyMode(
    val prefValue: String,
    val title: String,
    val description: String
) {
    ONLY(
        prefValue = "only",
        title = "只删楼中楼（推荐）",
        description = "主楼命中整楼隐藏；仅楼中楼命中时只隐藏该条楼中楼并同步扣减回复数"
    ),
    WHOLE(
        prefValue = "whole",
        title = "整楼删除",
        description = "主楼或任意预览楼中楼命中时，整楼一起隐藏"
    ),
    NONE(
        prefValue = "none",
        title = "不管楼中楼",
        description = "只过滤一级主评论，楼中楼原样保留"
    );

    companion object {
        fun fromPrefValue(raw: String?): SubReplyMode {
            return entries.firstOrNull { it.prefValue == raw } ?: ONLY
        }
    }
}

enum class HeuristicPreset(
    val threshold: Float,
    val title: String,
    val description: String
) {
    CONSERVATIVE(4.5f, "保守（4.5分）", "极低误杀（实测误杀率 <0.7%，精确率 97.7%），专拦多维特征高度集中的鱼八股"),
    BALANCED(3.0f, "均衡（3.0分，推荐）", "实测精确率 96.4%、误杀率 1.5%，需多维特征共现才拦截，不靠单个词暴力误杀"),
    STRICT(2.0f, "严格（2.0分）", "强力清扫隐蔽鱼八股（实测召回率 59%+），偶有误伤工整书面风评论")
}

data class FilterConfig(
    val enabled: Boolean = true,
    val detectionMode: DetectionMode = DetectionMode.HYBRID,
    val subReplyMode: SubReplyMode = SubReplyMode.ONLY,
    val protectPinned: Boolean = true,
    val customWords: List<String> = emptyList(),
    val customUsernames: List<String> = emptyList(),
    val debugLog: Boolean = false,
    // Multi-dimensional weighted heuristic engine (calibrated on 2,578 real Bilibili samples)
    val heuristicThreshold: Float = 3.0f,
    val highLikeProtect: Int = 200,
    // Local ONNX AI encoder engine (built-in distilled minirbt-h256 QUInt8)
    val aiThreshold: Float = 0.75f,
    val aiGrayMinScore: Float = -1.8f,
    val aiMinLength: Int = 6,
    val accountRiskEnabled: Boolean = true,
    // Locally marked AI user UIDs (from comment three-dot menu or manual block)
    val blockedUserIds: Set<Long> = emptySet(),
    // @mention filtering rules
    val blockMentionSmart: Boolean = false,
    val mentionKeywords: List<String> = emptyList(),
    val blockAllMentions: Boolean = false
) {
    val heuristicEnabled: Boolean
        get() = detectionMode == DetectionMode.HEURISTIC_ONLY || detectionMode == DetectionMode.HYBRID

    val aiEnabled: Boolean
        get() = detectionMode == DetectionMode.AI_ONLY || detectionMode == DetectionMode.HYBRID

    fun normalized(): FilterConfig = copy(
        customWords = cleanEntries(customWords),
        customUsernames = cleanEntries(customUsernames),
        mentionKeywords = cleanEntries(mentionKeywords),
        heuristicThreshold = heuristicThreshold.coerceIn(1.5f, 8.0f),
        highLikeProtect = highLikeProtect.coerceIn(0, 100_000),
        aiThreshold = aiThreshold.coerceIn(0.45f, 0.98f),
        aiGrayMinScore = aiGrayMinScore.coerceIn(-4.0f, 6.0f),
        aiMinLength = aiMinLength.coerceIn(4, 120)
    )

    companion object {
        const val MAX_ENTRIES = 1000
        const val MAX_ENTRY_LEN = 24

        fun cleanEntries(raw: Iterable<String>): List<String> {
            val seen = HashSet<String>()
            val out = ArrayList<String>()
            for (item in raw) {
                val trimmed = item.trim().take(MAX_ENTRY_LEN)
                if (trimmed.isEmpty()) continue
                val key = trimmed.lowercase()
                if (seen.add(key)) {
                    out.add(trimmed)
                    if (out.size >= MAX_ENTRIES) break
                }
            }
            return out
        }
    }
}
