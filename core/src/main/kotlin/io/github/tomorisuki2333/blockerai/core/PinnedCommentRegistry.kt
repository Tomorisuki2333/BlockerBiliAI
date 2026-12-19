package io.github.tomorisuki2333.blockerai.core

/**
 * Thread-safe bounded LRU registry keeping pinned comment IDs per subject oid across pages.
 * Necessary because Bilibili returns topReplies/upTop only on the first page while pinned replies
 * can also reappear inside `replies` on subsequent pages.
 */
class PinnedCommentRegistry(
    private val maxSubjects: Int = 256,
    private val maxPinnedPerSubject: Int = 64
) {
    private val lock = Any()
    private val map = object : LinkedHashMap<Long, MutableSet<Long>>(32, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Long, MutableSet<Long>>?): Boolean {
            return size > maxSubjects
        }
    }

    fun recordPinned(oid: Long, rpids: Iterable<Long>) {
        if (oid <= 0L) return
        synchronized(lock) {
            var set = map[oid]
            for (rpid in rpids) {
                if (rpid <= 0L) continue
                if (set == null) {
                    set = LinkedHashSet()
                    map[oid] = set
                }
                if (set.size < maxPinnedPerSubject) {
                    set.add(rpid)
                }
            }
        }
    }

    fun isPinned(oid: Long, rpid: Long): Boolean {
        if (oid <= 0L || rpid <= 0L) return false
        synchronized(lock) {
            return map[oid]?.contains(rpid) == true
        }
    }

    fun clear() {
        synchronized(lock) {
            map.clear()
        }
    }
}
