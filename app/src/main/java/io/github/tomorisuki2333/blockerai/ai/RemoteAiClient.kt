package io.github.tomorisuki2333.blockerai.ai

import android.content.Context
import android.os.Bundle
import android.os.DeadObjectException
import android.os.RemoteException
import android.os.SystemClock
import io.github.tomorisuki2333.blockerai.cloud.CloudSyncStatus
import io.github.tomorisuki2333.blockerai.core.AiBatchScorer
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

data class CloudBlockSnapshot(
    val localUsers: List<MarkedAiUser>,
    val sharedUids: List<Long>,
    val optOutUids: List<Long>,
    val uploadStatusJson: String,
    val syncEnabled: Boolean,
    val uploadEnabled: Boolean,
    val isSyncing: Boolean = false
)

data class CloudSyncCallResult(
    val status: CloudSyncStatus,
    val sharedCount: Int,
    val snapshot: CloudBlockSnapshot
)

data class AiBatchCallResult(
    val ready: Boolean,
    val probs: FloatArray?,
    val elapsedMs: Long
)

/**
 * Timeout-guarded IPC client that forwards gray-zone comments from Bilibili's process (or MainActivity)
 * to `:ai_engine`. Never blocks Bilibili longer than the configured budget and backs off gracefully
 * if the model is not installed or the provider is unreachable.
 */
class RemoteAiClient(
    private val context: Context,
    private val isHostProcess: Boolean = true
) : AiBatchScorer {

    private val warmedUp = AtomicBoolean(false)
    private val backoffUntilMs = AtomicLong(0L)
    private val warmupStarted = AtomicBoolean(false)

    override fun scoreBatch(inputs: List<String>): FloatArray? {
        if (inputs.isEmpty()) return FloatArray(0)
        val now = SystemClock.elapsedRealtime()
        if (isHostProcess && now < backoffUntilMs.get()) {
            return null
        }
        val timeoutMs = if (warmedUp.get()) STEADY_TIMEOUT_MS else COLD_START_TIMEOUT_MS
        val outcome = executeScoreBatch(inputs, timeoutMs)
        val res = outcome.result
        if (res != null && res.ready && res.probs != null) {
            warmedUp.set(true)
            backoffUntilMs.set(0L)
            return res.probs
        }
        if (outcome.providerUnreachable) {
            // :ai_engine was killed, restarted or unreachable: the next attempt after backoff gets the
            // full cold-start budget again instead of the 1s steady-state timeout.
            warmedUp.set(false)
        }
        if (isHostProcess) {
            // Back off 15s when model isn't imported or IPC timed out so we don't add overhead on every scroll
            backoffUntilMs.set(SystemClock.elapsedRealtime() + BACKOFF_MS)
        }
        return null
    }

    fun callScoreBatch(inputs: List<String>, timeoutMs: Long = 2000L): AiBatchCallResult? =
        executeScoreBatch(inputs, timeoutMs).result

    private class ScoreCallOutcome(
        val result: AiBatchCallResult?,
        val providerUnreachable: Boolean
    )

    private fun executeScoreBatch(inputs: List<String>, timeoutMs: Long): ScoreCallOutcome {
        val extras = Bundle().apply {
            putStringArrayList(AiInferenceProvider.KEY_INPUTS, ArrayList(inputs))
        }
        val future = executor.submit(Callable {
            context.contentResolver.call(
                AiInferenceProvider.CONTENT_URI,
                AiInferenceProvider.METHOD_SCORE_BATCH,
                null,
                extras
            )
        })
        return try {
            val bundle = future.get(timeoutMs, TimeUnit.MILLISECONDS)
                ?: return ScoreCallOutcome(null, providerUnreachable = true)
            ScoreCallOutcome(
                result = AiBatchCallResult(
                    ready = bundle.getBoolean(AiInferenceProvider.KEY_READY, false),
                    probs = bundle.getFloatArray(AiInferenceProvider.KEY_PROBS),
                    elapsedMs = bundle.getLong(AiInferenceProvider.KEY_ELAPSED_MS, 0L)
                ),
                providerUnreachable = false
            )
        } catch (t: Throwable) {
            future.cancel(true)
            ScoreCallOutcome(null, providerUnreachable = isProviderUnreachable(t))
        }
    }

    /**
     * True when the failure means the :ai_engine process timed out, died, or could not be reached
     * (e.g. the provider is unknown or blocked by the system), rather than the model simply not
     * being ready.
     */
    private fun isProviderUnreachable(t: Throwable): Boolean {
        var cur: Throwable? = t
        var depth = 0
        while (cur != null && depth < 8) {
            if (cur is TimeoutException ||
                cur is DeadObjectException ||
                cur is RemoteException ||
                cur is SecurityException ||
                cur is IllegalArgumentException
            ) {
                return true
            }
            cur = cur.cause
            depth++
        }
        // ExecutionException wrapping any other IPC failure is also treated as unreachable.
        return t is ExecutionException
    }

    /**
     * Non-blocking background warmup: starts the :ai_engine process and loads the ONNX session
     * before the user opens a comment section. Runs at most once per client on a daemon thread,
     * never blocks the caller, and never starts the scoring backoff on failure. Sets warmedUp on
     * success.
     */
    fun warmupAsync() {
        if (warmedUp.get()) return
        if (!warmupStarted.compareAndSet(false, true)) return
        Thread({
            try {
                val bundle = context.contentResolver.call(
                    AiInferenceProvider.CONTENT_URI,
                    AiInferenceProvider.METHOD_WARMUP,
                    null,
                    null
                )
                if (bundle?.getBoolean(AiInferenceProvider.KEY_READY, false) == true) {
                    warmedUp.set(true)
                }
            } catch (_: Throwable) {
                // Silent: warmup failures must not affect scoring or trigger backoff.
            }
        }, "YubaguAiWarmup").apply { isDaemon = true }.start()
    }

    fun markAiUser(
        mid: Long,
        authorName: String,
        sampleMessage: String = "",
        timeoutMs: Long = 2000L
    ): LongArray? {
        if (mid <= 0L) return null
        val extras = Bundle().apply {
            putLong(AiInferenceProvider.KEY_MID, mid)
            putString(AiInferenceProvider.KEY_AUTHOR_NAME, authorName)
            putString(AiInferenceProvider.KEY_SAMPLE_MESSAGE, sampleMessage)
        }
        val future = blocklistExecutor.submit(Callable {
            context.contentResolver.call(
                AiInferenceProvider.CONTENT_URI,
                AiInferenceProvider.METHOD_MARK_AI_USER,
                null,
                extras
            )
        })
        return try {
            val bundle = future.get(timeoutMs, TimeUnit.MILLISECONDS) ?: return null
            if (bundle.getBoolean(AiInferenceProvider.KEY_READY, false)) {
                bundle.getLongArray(AiInferenceProvider.KEY_BLOCKED_UIDS) ?: LongArray(0)
            } else {
                null
            }
        } catch (_: Throwable) {
            future.cancel(true)
            null
        }
    }

    fun unmarkAiUser(mid: Long, timeoutMs: Long = 2000L): LongArray? {
        if (mid <= 0L) return null
        val extras = Bundle().apply {
            putLong(AiInferenceProvider.KEY_MID, mid)
        }
        val future = blocklistExecutor.submit(Callable {
            context.contentResolver.call(
                AiInferenceProvider.CONTENT_URI,
                AiInferenceProvider.METHOD_UNMARK_AI_USER,
                null,
                extras
            )
        })
        return try {
            val bundle = future.get(timeoutMs, TimeUnit.MILLISECONDS) ?: return null
            bundle.getLongArray(AiInferenceProvider.KEY_BLOCKED_UIDS) ?: LongArray(0)
        } catch (_: Throwable) {
            future.cancel(true)
            null
        }
    }

    fun clearMarkedAiUsers(timeoutMs: Long = 2000L): Boolean {
        val future = blocklistExecutor.submit(Callable {
            context.contentResolver.call(
                AiInferenceProvider.CONTENT_URI,
                AiInferenceProvider.METHOD_CLEAR_BLOCKED_USERS,
                null,
                null
            )
        })
        return try {
            val bundle = future.get(timeoutMs, TimeUnit.MILLISECONDS)
            bundle?.getBoolean(AiInferenceProvider.KEY_READY, false) == true
        } catch (_: Throwable) {
            future.cancel(true)
            false
        }
    }

    fun fetchBlockedUids(timeoutMs: Long = 1000L): LongArray? {
        val future = blocklistExecutor.submit(Callable {
            context.contentResolver.call(
                AiInferenceProvider.CONTENT_URI,
                AiInferenceProvider.METHOD_GET_BLOCKED_USERS,
                null,
                null
            )
        })
        return try {
            val bundle = future.get(timeoutMs, TimeUnit.MILLISECONDS) ?: return null
            if (bundle.getBoolean(AiInferenceProvider.KEY_READY, false)) {
                bundle.getLongArray(AiInferenceProvider.KEY_BLOCKED_UIDS) ?: LongArray(0)
            } else {
                null
            }
        } catch (_: Throwable) {
            future.cancel(true)
            null
        }
    }

    fun optOutSharedUser(mid: Long, timeoutMs: Long = 2000L): LongArray? {
        if (mid <= 0L) return null
        val extras = Bundle().apply {
            putLong(AiInferenceProvider.KEY_MID, mid)
        }
        val future = blocklistExecutor.submit(Callable {
            context.contentResolver.call(
                AiInferenceProvider.CONTENT_URI,
                AiInferenceProvider.METHOD_OPT_OUT_SHARED_USER,
                null,
                extras
            )
        })
        return try {
            val bundle = future.get(timeoutMs, TimeUnit.MILLISECONDS) ?: return null
            bundle.getLongArray(AiInferenceProvider.KEY_BLOCKED_UIDS) ?: LongArray(0)
        } catch (_: Throwable) {
            future.cancel(true)
            null
        }
    }

    fun fetchBlockedUsers(timeoutMs: Long = 2000L): List<MarkedAiUser>? {
        val future = blocklistExecutor.submit(Callable {
            context.contentResolver.call(
                AiInferenceProvider.CONTENT_URI,
                AiInferenceProvider.METHOD_GET_BLOCKED_USERS,
                null,
                null
            )
        })
        return try {
            val bundle = future.get(timeoutMs, TimeUnit.MILLISECONDS) ?: return null
            if (!bundle.getBoolean(AiInferenceProvider.KEY_READY, false)) return null
            MarkedAiUserStore.decodeJson(bundle.getString(AiInferenceProvider.KEY_BLOCKED_USERS_JSON))
        } catch (_: Throwable) {
            future.cancel(true)
            null
        }
    }

    fun fetchCloudSnapshot(timeoutMs: Long = 2500L): CloudBlockSnapshot? {
        val future = blocklistExecutor.submit(Callable {
            context.contentResolver.call(
                AiInferenceProvider.CONTENT_URI,
                AiInferenceProvider.METHOD_GET_BLOCKED_USERS,
                null,
                null
            )
        })
        return try {
            val bundle = future.get(timeoutMs, TimeUnit.MILLISECONDS) ?: return null
            if (!bundle.getBoolean(AiInferenceProvider.KEY_READY, false)) return null
            parseCloudSnapshot(bundle)
        } catch (_: Throwable) {
            future.cancel(true)
            null
        }
    }

    fun syncCloudBlocklist(timeoutMs: Long = 15_000L): CloudSyncCallResult? {
        val future = blocklistExecutor.submit(Callable {
            context.contentResolver.call(
                AiInferenceProvider.CONTENT_URI,
                AiInferenceProvider.METHOD_SYNC_CLOUD,
                null,
                null
            )
        })
        return try {
            val bundle = future.get(timeoutMs, TimeUnit.MILLISECONDS) ?: return null
            if (!bundle.getBoolean(AiInferenceProvider.KEY_READY, false)) return null
            val statusName = bundle.getString(AiInferenceProvider.KEY_SYNC_STATUS).orEmpty()
            val status = runCatching { CloudSyncStatus.valueOf(statusName) }
                .getOrDefault(CloudSyncStatus.FAILED)
            val sharedCount = bundle.getInt(AiInferenceProvider.KEY_SYNC_SHARED_COUNT, 0)
            CloudSyncCallResult(
                status = status,
                sharedCount = sharedCount,
                snapshot = parseCloudSnapshot(bundle)
            )
        } catch (_: Throwable) {
            future.cancel(true)
            null
        }
    }

    private fun parseCloudSnapshot(bundle: Bundle): CloudBlockSnapshot = CloudBlockSnapshot(
        localUsers = MarkedAiUserStore.decodeJson(
            bundle.getString(AiInferenceProvider.KEY_BLOCKED_USERS_JSON)
        ),
        sharedUids = bundle.getLongArray(AiInferenceProvider.KEY_SHARED_UIDS)?.toList().orEmpty(),
        optOutUids = bundle.getLongArray(AiInferenceProvider.KEY_OPT_OUT_UIDS)?.toList().orEmpty(),
        uploadStatusJson = bundle.getString(AiInferenceProvider.KEY_UPLOAD_STATUS_JSON).orEmpty(),
        syncEnabled = bundle.getBoolean(AiInferenceProvider.KEY_CLOUD_SYNC_ENABLED, true),
        uploadEnabled = bundle.getBoolean(AiInferenceProvider.KEY_CLOUD_UPLOAD_ENABLED, false),
        isSyncing = bundle.getBoolean(AiInferenceProvider.KEY_CLOUD_SYNCING, false)
    )

    companion object {
        private const val COLD_START_TIMEOUT_MS = 5000L
        private const val STEADY_TIMEOUT_MS = 1000L
        private const val BACKOFF_MS = 12_000L

        private val executor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "YubaguAiIpc").apply { isDaemon = true }
        }

        private val blocklistExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "YubaguBlocklistIpc").apply { isDaemon = true }
        }
    }
}
