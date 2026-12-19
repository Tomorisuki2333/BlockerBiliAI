package io.github.tomorisuki2333.blockerai.hook

import android.content.Context
import android.os.SystemClock
import io.github.tomorisuki2333.blockerai.ai.RemoteAiClient
import java.util.Collections
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Host-process (Bilibili) cache of locally marked AI user UIDs.
 *
 * - Primary source of truth: module's `AiInferenceProvider` (`MarkedAiUserStore`), so changes made
 *   in Bilibili appear immediately in 「屏蔽鱼八股」 and unblocks made in 「屏蔽鱼八股」 sync back
 *   to Bilibili automatically without restarting Bilibili.
 * - Cold-boot resilience: mirrors UIDs to a small local SharedPreferences inside the host process
 *   so the very first comment load after process start already knows all blocked UIDs even before
 *   the first IPC completes.
 */
internal class BlockedUserCache(
    private val hostContext: Context,
    private val remoteClient: RemoteAiClient
) {
    private val uids: MutableSet<Long> = ConcurrentHashMap.newKeySet()
    private val syncedOnce = AtomicBoolean(false)
    private val syncInFlight = AtomicBoolean(false)
    private val lastSyncMs = AtomicLong(0L)

    init {
        loadMirrorFromHostPrefs()
        syncAsync()
    }

    fun snapshot(): Set<Long> {
        refreshIfStaleAsync()
        return if (uids.isEmpty()) emptySet() else Collections.unmodifiableSet(HashSet(uids))
    }

    fun isBlocked(mid: Long): Boolean {
        if (mid <= 0L) return false
        refreshIfStaleAsync()
        return uids.contains(mid)
    }

    /**
     * Marks a user as AI and blocks them immediately in-memory (0 ms latency), then persists to
     * `:ai_engine` asynchronously.
     */
    fun markAndBlock(mid: Long, authorName: String, sampleMessage: String) {
        if (mid <= 0L) return
        uids.add(mid)
        saveMirrorToHostPrefs()
        syncExecutor.execute {
            val remote = remoteClient.markAiUser(mid, authorName, sampleMessage)
            if (remote != null) {
                replaceAll(remote, keepMid = mid)
            }
        }
    }

    fun unmark(mid: Long) {
        if (mid <= 0L) return
        uids.remove(mid)
        saveMirrorToHostPrefs()
        syncExecutor.execute {
            val remote = remoteClient.unmarkAiUser(mid)
            if (remote != null) {
                replaceAll(remote, dropMid = mid)
            }
        }
    }

    fun syncAsync() {
        if (!syncInFlight.compareAndSet(false, true)) return
        syncExecutor.execute {
            try {
                val remote = remoteClient.fetchBlockedUids(timeoutMs = 1500L)
                if (remote != null) {
                    replaceAll(remote)
                    syncedOnce.set(true)
                }
                lastSyncMs.set(SystemClock.elapsedRealtime())
            } finally {
                syncInFlight.set(false)
            }
        }
    }

    private fun refreshIfStaleAsync() {
        val now = SystemClock.elapsedRealtime()
        val interval = if (syncedOnce.get()) SYNC_INTERVAL_MS else RETRY_INTERVAL_MS
        if (now - lastSyncMs.get() >= interval) {
            syncAsync()
        }
    }

    private fun replaceAll(remote: LongArray, keepMid: Long = 0L, dropMid: Long = 0L) {
        val next = HashSet<Long>(remote.size + 1)
        for (id in remote) {
            if (id > 0L) next.add(id)
        }
        if (keepMid > 0L) next.add(keepMid)
        if (dropMid > 0L) next.remove(dropMid)
        uids.retainAll(next)
        uids.addAll(next)
        saveMirrorToHostPrefs()
    }

    private fun loadMirrorFromHostPrefs() {
        runCatching {
            val sp = hostContext.getSharedPreferences(MIRROR_PREF_NAME, Context.MODE_PRIVATE)
            val raw = sp.getString(KEY_MIRROR_UIDS, null) ?: return
            for (part in raw.split(',')) {
                val id = part.trim().toLongOrNull()
                if (id != null && id > 0L) {
                    uids.add(id)
                }
            }
        }
    }

    private fun saveMirrorToHostPrefs() {
        runCatching {
            val sp = hostContext.getSharedPreferences(MIRROR_PREF_NAME, Context.MODE_PRIVATE)
            val encoded = uids.joinToString(",")
            sp.edit().putString(KEY_MIRROR_UIDS, encoded).apply()
        }
    }

    companion object {
        private const val MIRROR_PREF_NAME = "yubagu_marked_ai_cache"
        private const val KEY_MIRROR_UIDS = "uids_csv"
        private const val SYNC_INTERVAL_MS = 6_000L
        private const val RETRY_INTERVAL_MS = 3_000L

        private val syncExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "YubaguBlockSync").apply { isDaemon = true }
        }
    }
}
