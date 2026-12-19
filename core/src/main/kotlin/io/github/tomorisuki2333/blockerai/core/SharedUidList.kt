package io.github.tomorisuki2333.blockerai.core

/**
 * Parses the public shared blocklist: one UID per line, UID only.
 * Empty content is a valid empty list. Any non-blank invalid line makes the whole file invalid.
 */
object SharedUidList {
    fun parse(raw: String?): Set<Long>? {
        if (raw == null) return null
        val out = LinkedHashSet<Long>()
        for (line in raw.lineSequence()) {
            val trimmed = line.trim()
            if (trimmed.isEmpty()) continue
            val mid = trimmed.toLongOrNull() ?: return null
            if (mid <= 0L) return null
            out.add(mid)
        }
        return out
    }

    fun encode(uids: Collection<Long>): String {
        return uids.filter { it > 0L }.distinct().joinToString("\n")
    }
}

object EffectiveBlocklist {
    fun compute(
        localMarks: Collection<Long>,
        sharedMarks: Collection<Long>,
        localOptOut: Collection<Long>,
        syncEnabled: Boolean
    ): Set<Long> {
        val effective = LinkedHashSet<Long>()
        for (mid in localMarks) {
            if (mid > 0L) effective.add(mid)
        }
        if (syncEnabled) {
            val optOut = localOptOut.toHashSet()
            for (mid in sharedMarks) {
                if (mid > 0L && mid !in optOut) effective.add(mid)
            }
        }
        return effective
    }
}

object CloudUploadPolicy {
    fun canUpload(uploadEnabled: Boolean, mid: Long, sampleMessage: String): Boolean {
        return uploadEnabled && mid > 0L && sampleMessage.trim().isNotEmpty()
    }
}
