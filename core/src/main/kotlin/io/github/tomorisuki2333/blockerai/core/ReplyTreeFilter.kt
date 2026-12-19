package io.github.tomorisuki2333.blockerai.core

interface ReplyNodeAdapter<T> {
    fun idOf(node: T): Long
    fun oidOf(node: T): Long
    fun authorNameOf(node: T): String
    fun messageOf(node: T): String
    fun subRepliesOf(node: T): List<T>
    fun countOf(node: T): Long
    fun updateSubReplies(node: T, kept: List<T>, newCount: Long)

    // Optional rich metadata for weighted heuristic scoring, UID blocking & high-like protection
    fun authorMidOf(node: T): Long = 0L
    fun authorLevelOf(node: T): Int = -1
    fun likeCountOf(node: T): Long = 0L
    fun isSeniorOf(node: T): Boolean = false

    fun metaOf(node: T): CommentMeta = CommentMeta(
        authorName = authorNameOf(node),
        message = messageOf(node),
        authorLevel = authorLevelOf(node),
        likeCount = likeCountOf(node),
        isSenior = isSeniorOf(node),
        authorMid = authorMidOf(node)
    )
}

/**
 * Optional batch AI classifier invoked ONLY for comments landing in the Stage-2 gray zone.
 * Returns one probability P(yubagu) in [0f, 1f] per input item, or null on timeout/unavailability.
 */
fun interface AiBatchScorer {
    fun scoreBatch(inputs: List<String>): FloatArray?
}

data class FilterStats(
    val removedRoots: Int,
    val removedSubs: Int,
    val aiEvaluated: Int = 0,
    val aiBlocked: Int = 0
) {
    val totalRemoved: Int get() = removedRoots + removedSubs
}

data class FilterResult<T>(
    val kept: List<T>,
    val changed: Boolean,
    val stats: FilterStats
)

object ReplyTreeFilter {

    fun <T> filterMainReplies(
        roots: List<T>,
        pinnedRpidsInBatch: Collection<Long>,
        oidHint: Long,
        compiled: CommentFilterEngine.CompiledFilter,
        pinnedRegistry: PinnedCommentRegistry,
        adapter: ReplyNodeAdapter<T>,
        aiScorer: AiBatchScorer? = null,
        blockedUids: Set<Long> = emptySet()
    ): FilterResult<T> {
        val effectiveOid = if (oidHint > 0L) {
            oidHint
        } else {
            roots.firstOrNull()?.let { adapter.oidOf(it) } ?: 0L
        }

        if (pinnedRpidsInBatch.isNotEmpty() && effectiveOid > 0L) {
            pinnedRegistry.recordPinned(effectiveOid, pinnedRpidsInBatch)
        }

        if (!compiled.config.enabled || roots.isEmpty()) {
            return FilterResult(roots, changed = false, stats = FilterStats(0, 0))
        }

        val subMode = compiled.config.subReplyMode
        val protectPinned = compiled.config.protectPinned
        val hasUidBlocklist = blockedUids.isNotEmpty() || compiled.config.blockedUserIds.isNotEmpty()

        fun isUidBlocked(node: T): Boolean {
            if (!hasUidBlocklist) return false
            val mid = adapter.authorMidOf(node)
            return mid > 0L && (mid in blockedUids || mid in compiled.config.blockedUserIds)
        }

        // Stage 1: Evaluate all non-pinned roots & relevant subs via fast rules + heuristic scorer.
        // Manually marked AI users (blockedUids) ALWAYS take effect across all videos (even pinned/subs).
        val evalMap = java.util.IdentityHashMap<Any, EvaluationResult>()
        val grayNodes = ArrayList<T>()
        val grayInputs = ArrayList<String>()

        fun stage1(node: T) {
            if (isUidBlocked(node)) {
                evalMap[node as Any] = EvaluationResult(blocked = true, reason = MatchReason.MARKED_AI_USER)
                return
            }
            val meta = adapter.metaOf(node)
            val res = compiled.evaluateDetailed(meta)
            evalMap[node as Any] = res
            if (!res.blocked && res.inAiGrayZone && aiScorer != null) {
                grayNodes.add(node)
                grayInputs.add(CommentFilterEngine.formatAiInput(meta))
            }
        }

        for (root in roots) {
            if (isUidBlocked(root)) {
                evalMap[root as Any] = EvaluationResult(blocked = true, reason = MatchReason.MARKED_AI_USER)
                continue
            }
            val rpid = adapter.idOf(root)
            val nodeOid = adapter.oidOf(root).takeIf { it > 0L } ?: effectiveOid
            if (protectPinned && pinnedRegistry.isPinned(nodeOid, rpid)) {
                if (hasUidBlocklist) {
                    for (sub in adapter.subRepliesOf(root)) {
                        if (isUidBlocked(sub)) {
                            evalMap[sub as Any] = EvaluationResult(blocked = true, reason = MatchReason.MARKED_AI_USER)
                        }
                    }
                }
                continue
            }
            stage1(root)
            if (evalMap[root as Any]?.blocked == true) continue
            if (subMode != SubReplyMode.NONE) {
                for (sub in adapter.subRepliesOf(root)) {
                    stage1(sub)
                }
            } else if (hasUidBlocklist) {
                for (sub in adapter.subRepliesOf(root)) {
                    if (isUidBlocked(sub)) {
                        evalMap[sub as Any] = EvaluationResult(blocked = true, reason = MatchReason.MARKED_AI_USER)
                    }
                }
            }
        }

        // Stage 2: Single batch AI inference for gray-zone comments
        var aiEvaluated = 0
        var aiBlocked = 0
        if (grayInputs.isNotEmpty() && aiScorer != null) {
            val probs = runCatching { aiScorer.scoreBatch(grayInputs) }.getOrNull()
            if (probs != null && probs.size == grayNodes.size) {
                aiEvaluated = probs.size
                val threshold = compiled.config.aiThreshold
                val useAccountRisk = compiled.config.accountRiskEnabled
                for (i in grayNodes.indices) {
                    val textProb = probs[i]
                    val finalProb = if (useAccountRisk) {
                        val risk = AccountRiskScorer.evaluate(adapter.metaOf(grayNodes[i]))
                        AccountRiskScorer.fuseWithAiProbability(textProb, risk)
                    } else {
                        textProb
                    }
                    if (finalProb >= threshold) {
                        val prev = evalMap[grayNodes[i] as Any]
                        evalMap[grayNodes[i] as Any] = (prev ?: EvaluationResult(false, MatchReason.NONE)).copy(
                            blocked = true,
                            reason = MatchReason.LOCAL_AI_MODEL,
                            aiProbability = finalProb
                        )
                        aiBlocked++
                    }
                }
            }
        }

        // Apply final decisions
        val kept = ArrayList<T>(roots.size)
        var removedRoots = 0
        var removedSubs = 0
        var changed = false

        for (root in roots) {
            val rootUidBlocked = isUidBlocked(root)
            val rpid = adapter.idOf(root)
            val nodeOid = adapter.oidOf(root).takeIf { it > 0L } ?: effectiveOid
            val isPinnedProtected = !rootUidBlocked && protectPinned && pinnedRegistry.isPinned(nodeOid, rpid)

            val rootHit = rootUidBlocked || (!isPinnedProtected && evalMap[root as Any]?.blocked == true)
            val subs = adapter.subRepliesOf(root)
            if (rootHit) {
                removedRoots++
                removedSubs += maxOf(adapter.countOf(root).toInt(), subs.size)
                changed = true
                continue
            }

            if (subs.isEmpty() || (subMode == SubReplyMode.NONE && !hasUidBlocklist)) {
                kept.add(root)
                continue
            }

            val keptSubs = ArrayList<T>(subs.size)
            var hitSubCount = 0
            for (sub in subs) {
                if (evalMap[sub as Any]?.blocked == true) {
                    hitSubCount++
                } else {
                    keptSubs.add(sub)
                }
            }

            if (hitSubCount == 0) {
                kept.add(root)
                continue
            }

            if (!isPinnedProtected && subMode == SubReplyMode.WHOLE) {
                removedRoots++
                removedSubs += maxOf(adapter.countOf(root).toInt(), subs.size)
                changed = true
                continue
            }

            val oldCount = adapter.countOf(root)
            val newCount = maxOf(0L, oldCount - hitSubCount.toLong())
            adapter.updateSubReplies(root, keptSubs, newCount)
            removedSubs += hitSubCount
            changed = true
            kept.add(root)
        }

        return FilterResult(
            kept = if (changed) kept else roots,
            changed = changed,
            stats = FilterStats(removedRoots, removedSubs, aiEvaluated, aiBlocked)
        )
    }

    fun <T> filterSubReplies(
        replies: List<T>,
        compiled: CommentFilterEngine.CompiledFilter,
        adapter: ReplyNodeAdapter<T>,
        aiScorer: AiBatchScorer? = null,
        blockedUids: Set<Long> = emptySet()
    ): FilterResult<T> {
        val hasUidBlocklist = blockedUids.isNotEmpty() || compiled.config.blockedUserIds.isNotEmpty()
        if (!compiled.config.enabled || replies.isEmpty()) {
            return FilterResult(replies, changed = false, stats = FilterStats(0, 0))
        }
        val subNone = compiled.config.subReplyMode == SubReplyMode.NONE
        if (subNone && !hasUidBlocklist) {
            return FilterResult(replies, changed = false, stats = FilterStats(0, 0))
        }

        val blockedFlags = BooleanArray(replies.size)
        val grayIndices = ArrayList<Int>()
        val grayInputs = ArrayList<String>()

        for (i in replies.indices) {
            val mid = adapter.authorMidOf(replies[i])
            if (hasUidBlocklist && mid > 0L && (mid in blockedUids || mid in compiled.config.blockedUserIds)) {
                blockedFlags[i] = true
                continue
            }
            if (subNone) continue
            val meta = adapter.metaOf(replies[i])
            val res = compiled.evaluateDetailed(meta)
            if (res.blocked) {
                blockedFlags[i] = true
            } else if (res.inAiGrayZone && aiScorer != null) {
                grayIndices.add(i)
                grayInputs.add(CommentFilterEngine.formatAiInput(meta))
            }
        }

        var aiEvaluated = 0
        var aiBlocked = 0
        if (grayInputs.isNotEmpty() && aiScorer != null) {
            val probs = runCatching { aiScorer.scoreBatch(grayInputs) }.getOrNull()
            if (probs != null && probs.size == grayIndices.size) {
                aiEvaluated = probs.size
                val threshold = compiled.config.aiThreshold
                val useAccountRisk = compiled.config.accountRiskEnabled
                for (j in grayIndices.indices) {
                    val idx = grayIndices[j]
                    val textProb = probs[j]
                    val finalProb = if (useAccountRisk) {
                        val risk = AccountRiskScorer.evaluate(adapter.metaOf(replies[idx]))
                        AccountRiskScorer.fuseWithAiProbability(textProb, risk)
                    } else {
                        textProb
                    }
                    if (finalProb >= threshold) {
                        blockedFlags[idx] = true
                        aiBlocked++
                    }
                }
            }
        }

        val kept = ArrayList<T>(replies.size)
        var removed = 0
        for (i in replies.indices) {
            if (blockedFlags[i]) {
                removed++
            } else {
                kept.add(replies[i])
            }
        }

        val changed = removed > 0
        return FilterResult(
            kept = if (changed) kept else replies,
            changed = changed,
            stats = FilterStats(
                removedRoots = 0,
                removedSubs = removed,
                aiEvaluated = aiEvaluated,
                aiBlocked = aiBlocked
            )
        )
    }
}
