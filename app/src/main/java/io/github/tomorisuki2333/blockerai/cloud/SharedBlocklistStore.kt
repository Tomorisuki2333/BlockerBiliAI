package io.github.tomorisuki2333.blockerai.cloud

import android.content.Context
import io.github.tomorisuki2333.blockerai.core.SharedUidList
import java.io.File

/**
 * Persists the last successfully synced public UID list and per-UID local opt-out.
 * Never writes marked_ai_users.json.
 */
object SharedBlocklistStore {
    private const val SHARED_FILE = "shared_uids.txt"
    private const val OPT_OUT_FILE = "shared_opt_out.txt"
    private const val META_PREFS = "cloud_shared_meta"
    private const val KEY_ETAG = "etag"

    private val lock = Any()

    @Volatile
    private var sharedCache: Set<Long>? = null

    @Volatile
    private var optOutCache: Set<Long>? = null

    fun sharedUids(context: Context): Set<Long> = synchronized(lock) {
        sharedCache ?: loadUidFile(context, SHARED_FILE).also { sharedCache = it }
    }

    fun optOutUids(context: Context): Set<Long> = synchronized(lock) {
        optOutCache ?: loadUidFile(context, OPT_OUT_FILE).also { optOutCache = it }
    }

    fun replaceShared(context: Context, uids: Set<Long>, etag: String?) = synchronized(lock) {
        writeUidFile(context, SHARED_FILE, uids)
        sharedCache = uids.toSet()
        context.getSharedPreferences(META_PREFS, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_ETAG, etag.orEmpty())
            .apply()
    }

    fun etag(context: Context): String {
        return context.getSharedPreferences(META_PREFS, Context.MODE_PRIVATE)
            .getString(KEY_ETAG, "")
            .orEmpty()
    }

    fun addOptOut(context: Context, mid: Long) {
        synchronized(lock) {
            if (mid <= 0L) return
            val next = optOutUids(context).toMutableSet()
            if (next.add(mid)) {
                writeUidFile(context, OPT_OUT_FILE, next)
                optOutCache = next
            }
        }
    }

    fun removeOptOut(context: Context, mid: Long) {
        synchronized(lock) {
            val next = optOutUids(context).toMutableSet()
            if (next.remove(mid)) {
                writeUidFile(context, OPT_OUT_FILE, next)
                optOutCache = next
            }
        }
    }

    private fun loadUidFile(context: Context, name: String): Set<Long> {
        val file = File(context.filesDir, name)
        if (!file.isFile) return emptySet()
        val raw = runCatching { file.readText(Charsets.UTF_8) }.getOrNull() ?: return emptySet()
        return SharedUidList.parse(raw) ?: emptySet()
    }

    private fun writeUidFile(context: Context, name: String, uids: Set<Long>) {
        runCatching {
            val file = File(context.filesDir, name)
            val tmp = File(file.parentFile, "$name.tmp")
            tmp.writeText(SharedUidList.encode(uids), Charsets.UTF_8)
            if (!tmp.renameTo(file)) {
                file.writeText(SharedUidList.encode(uids), Charsets.UTF_8)
                tmp.delete()
            }
        }
    }
}
