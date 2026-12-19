package io.github.tomorisuki2333.blockerai.core

enum class MatchReason(val label: String) {
    NONE("放行"),
    MARKED_AI_USER("命中已标记AI用户黑名单"),
    CUSTOM_USERNAME("命中自定义屏蔽用户名"),
    CUSTOM_WORD("命中自定义屏蔽词"),
    MENTION_KEYWORD("命中 @ 特定用户关键词"),
    MENTION_ONLY("纯 @ 人无正文评论"),
    MENTION_ANY("激进模式：含 @ 评论"),
    HEURISTIC_SCORE("命中多维加权打分引擎"),
    LOCAL_AI_MODEL("命中本地 ONNX AI 模型")
}

data class EvaluationResult(
    val blocked: Boolean,
    val reason: MatchReason,
    val heuristicScore: Float = 0f,
    val scoreHits: List<ScoreHit> = emptyList(),
    val inAiGrayZone: Boolean = false,
    val aiProbability: Float? = null
)

object CommentFilterEngine {

    private val S2T_CHAR_CLASS: Map<Char, String> = mapOf(
        '鱼' to "[鱼魚]",
        '魚' to "[鱼魚]",
        '鲸' to "[鲸鯨]",
        '鯨' to "[鲸鯨]"
    )

    private val REGEX_META_CHARS = Regex("""[.*+?^${'$'}()|\[\]\\]""")

    /**
     * Bilibili prepends "回复 @xxx :" to nested replies; strip it before scoring or AI inference.
     */
    private val RE_QUOTE = Regex("""^回复\s*@[\s\S]{0,40}?\s*[:：]\s*""")

    /**
     * Extracts @username mentions from comment body (excluding email addresses).
     */
    private val RE_MENTION = Regex("""(?<![A-Za-z0-9._%+-])@([^\s@:：,，。!！?？;；()（）\[\]【】<>《》"'“”‘’/\\]+)""")

    private val RE_PUNCT_OR_SPACE = Regex("""[\s\p{P}\p{S}\u200B-\u200D\uFEFF]+""")

    /**
     * Extracts @mentioned usernames after stripping Bilibili's auto-generated reply quote prefix.
     */
    fun extractMentions(message: String): List<String> {
        val body = stripQuotePrefix(message)
        if (!body.contains('@')) return emptyList()
        return RE_MENTION.findAll(body).map { it.groupValues[1] }.toList()
    }

    /**
     * Returns true if the comment contains at least one @mention and no substantive text besides
     * @mentions, whitespace, punctuation, and the auto-generated reply quote prefix.
     */
    fun isMentionOnly(message: String): Boolean {
        val body = stripQuotePrefix(message)
        if (!body.contains('@')) return false
        val matches = RE_MENTION.findAll(body).toList()
        if (matches.isEmpty()) return false
        val withoutMentions = RE_MENTION.replace(body, "")
        val remaining = RE_PUNCT_OR_SPACE.replace(withoutMentions, "")
        return remaining.isEmpty()
    }

    /**
     * Escape regex metacharacters FIRST, then expand S2T character classes so `[` `]` are preserved.
     */
    fun expandWordToPattern(word: String): String {
        val escaped = REGEX_META_CHARS.replace(word) { "\\${it.value}" }
        val sb = StringBuilder(escaped.length + 8)
        for (ch in escaped) {
            val replacement = S2T_CHAR_CLASS[ch]
            if (replacement != null) {
                sb.append(replacement)
            } else {
                sb.append(ch)
            }
        }
        return sb.toString()
    }

    fun buildWordsRegex(words: List<String>): Regex? {
        if (words.isEmpty()) return null
        val parts = words.mapNotNull { w ->
            val trimmed = w.trim()
            if (trimmed.isEmpty()) null else expandWordToPattern(trimmed)
        }
        if (parts.isEmpty()) return null
        return runCatching {
            Regex(parts.joinToString("|"), RegexOption.IGNORE_CASE)
        }.getOrNull()
    }

    fun stripQuotePrefix(full: String): String {
        if (full.length >= 2 && full[0] == '回' && full[1] == '复') {
            val match = RE_QUOTE.find(full)
            if (match != null && match.range.first == 0) {
                return full.substring(match.range.last + 1)
            }
        }
        return full
    }

    /**
     * Formats comment body into the canonical pure-text input matching the trained `yubagu_onnx_v1`
     * distribution (where all real samples were trained without author-name shortcutting, giving
     * highest accuracy & recall even against disguised AI accounts with ordinary nicknames).
     */
    fun formatAiInput(meta: CommentMeta): String {
        return stripQuotePrefix(meta.message).trim()
    }

    fun compile(config: FilterConfig): CompiledFilter {
        val normalized = config.normalized()
        return CompiledFilter(
            config = normalized,
            customWordsRegex = buildWordsRegex(normalized.customWords),
            customUsernamesRegex = buildWordsRegex(normalized.customUsernames),
            mentionKeywordsRegex = buildWordsRegex(normalized.mentionKeywords)
        )
    }

    class CompiledFilter internal constructor(
        val config: FilterConfig,
        private val customWordsRegex: Regex?,
        private val customUsernamesRegex: Regex?,
        private val mentionKeywordsRegex: Regex?
    ) {
        /**
         * Only evaluates explicit user-configured custom blacklists (empty by default).
         * Built-in brute-force keyword/username blocking has been intentionally removed so
         * comments are judged strictly by the multi-dimensional heuristic scorer and/or local ONNX AI.
         */
        fun evaluateCustomRule(authorName: String, message: String): MatchReason {
            if (!config.enabled) return MatchReason.NONE

            if (authorName.isNotEmpty() && customUsernamesRegex != null && customUsernamesRegex.containsMatchIn(authorName)) {
                return MatchReason.CUSTOM_USERNAME
            }
            if (message.isNotEmpty() && customWordsRegex != null && customWordsRegex.containsMatchIn(message)) {
                return MatchReason.CUSTOM_WORD
            }
            return MatchReason.NONE
        }

        fun evaluateMentionRule(message: String): MatchReason {
            if (!config.enabled) return MatchReason.NONE
            if (!config.blockAllMentions && !config.blockMentionSmart) return MatchReason.NONE

            val mentions = extractMentions(message)
            if (mentions.isEmpty()) return MatchReason.NONE

            if (config.blockAllMentions) {
                return MatchReason.MENTION_ANY
            }

            if (config.blockMentionSmart) {
                if (isMentionOnly(message)) {
                    return MatchReason.MENTION_ONLY
                }
                for (target in mentions) {
                    if (mentionKeywordsRegex != null && mentionKeywordsRegex.containsMatchIn(target)) {
                        return MatchReason.MENTION_KEYWORD
                    }
                    if (customUsernamesRegex != null && customUsernamesRegex.containsMatchIn(target)) {
                        return MatchReason.MENTION_KEYWORD
                    }
                }
            }
            return MatchReason.NONE
        }

        fun evaluateDetailed(meta: CommentMeta): EvaluationResult {
            if (!config.enabled) {
                return EvaluationResult(blocked = false, reason = MatchReason.NONE)
            }

            if (meta.authorMid > 0L && meta.authorMid in config.blockedUserIds) {
                return EvaluationResult(blocked = true, reason = MatchReason.MARKED_AI_USER)
            }

            val customReason = evaluateCustomRule(meta.authorName, meta.message)
            if (customReason != MatchReason.NONE) {
                return EvaluationResult(blocked = true, reason = customReason)
            }

            val mentionReason = evaluateMentionRule(meta.message)
            if (mentionReason != MatchReason.NONE) {
                return EvaluationResult(blocked = true, reason = mentionReason)
            }

            val cleanBodyLen = stripQuotePrefix(meta.message).trim().length
            val scoreRes = HeuristicScorer.score(meta, config)
            val accountRisk = if (config.accountRiskEnabled) AccountRiskScorer.evaluate(meta) else null
            val priorityReview = accountRisk?.isPriorityReview == true

            return when (config.detectionMode) {
                DetectionMode.HEURISTIC_ONLY -> {
                    val effectiveScore = scoreRes.totalScore +
                        if (config.accountRiskEnabled && accountRisk != null && accountRisk.isPriorityReview) 1.5f else 0f
                    if (effectiveScore >= config.heuristicThreshold) {
                        EvaluationResult(
                            blocked = true,
                            reason = MatchReason.HEURISTIC_SCORE,
                            heuristicScore = effectiveScore,
                            scoreHits = scoreRes.hits + (accountRisk?.hits ?: emptyList()),
                            inAiGrayZone = false
                        )
                    } else {
                        EvaluationResult(
                            blocked = false,
                            reason = MatchReason.NONE,
                            heuristicScore = effectiveScore,
                            scoreHits = scoreRes.hits + (accountRisk?.hits ?: emptyList()),
                            inAiGrayZone = false
                        )
                    }
                }

                DetectionMode.AI_ONLY -> {
                    val sendToAi = cleanBodyLen >= 4
                    EvaluationResult(
                        blocked = false,
                        reason = MatchReason.NONE,
                        heuristicScore = scoreRes.totalScore,
                        scoreHits = scoreRes.hits,
                        inAiGrayZone = sendToAi
                    )
                }

                DetectionMode.HYBRID -> {
                    if (scoreRes.totalScore >= config.heuristicThreshold) {
                        EvaluationResult(
                            blocked = true,
                            reason = MatchReason.HEURISTIC_SCORE,
                            heuristicScore = scoreRes.totalScore,
                            scoreHits = scoreRes.hits,
                            inAiGrayZone = false
                        )
                    } else {
                        // Fish-like nicknames / suspicious Lv0-3 accounts bypass gray-zone floor for priority AI review
                        val inGrayZone = (priorityReview && cleanBodyLen >= 4) ||
                            (cleanBodyLen >= config.aiMinLength && scoreRes.totalScore >= config.aiGrayMinScore)
                        EvaluationResult(
                            blocked = false,
                            reason = MatchReason.NONE,
                            heuristicScore = scoreRes.totalScore,
                            scoreHits = scoreRes.hits,
                            inAiGrayZone = inGrayZone
                        )
                    }
                }
            }
        }

        fun evaluate(authorName: String, message: String): MatchReason {
            return evaluateDetailed(CommentMeta(authorName, message)).reason
        }

        fun isBlocked(authorName: String, message: String): Boolean {
            return evaluateDetailed(CommentMeta(authorName, message)).blocked
        }
    }
}
