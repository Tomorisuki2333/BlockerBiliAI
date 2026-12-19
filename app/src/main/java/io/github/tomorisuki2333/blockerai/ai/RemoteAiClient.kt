package io.github.tomorisuki2333.blockerai.ai

import android.content.Context
import android.os.Bundle
import android.os.SystemClock
import io.github.tomorisuki2333.blockerai.core.AiBatchScorer
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

data class CloudBlockSnapshot(
    val localUsers: List<MarkedAiUser>,
    val sharedUids: List<Long>,
    val optOutUids: List<Long>,
    val uploadStatusJson: String,
    val syncEnabled: Boolean,
    val uploadEnabled: Boolean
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

    override fun scoreBatch(inputs: List<String>): FloatArray? {
        if (inputs.isEmpty()) return FloatArray(0)
        val now = SystemClock.elapsedRealtime()
        if (isHostProcess && now < backoffUntilMs.get()) {
            return null
        }
        val timeoutMs = if (warmedUp.get()) STEADY_TIMEOUT_MS else COLD_START_TIMEOUT_MS
        val res = callScoreBatch(inputs, timeoutMs)
        if (res != null && res.ready && res.probs != null) {
            warmedUp.set(true)
            backoffUntilMs.set(0L)
            return res.probs
        }
        if (isHostProcess) {
            // Back off 15s when model isn't imported or IPC timed out so we don't add overhead on every scroll
            backoffUntilMs.set(SystemClock.elapsedRealtime() + BACKOFF_MS)
        }
        return null
    }

    fun callScoreBatch(inputs: List<String>, timeoutMs: Long = 2000L): AiBatchCallResult? {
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
            val bundle = future.get(timeoutMs, TimeUnit.MILLISECONDS) ?: return null
            AiBatchCallResult(
                ready = bundle.getBoolean(AiInferenceProvider.KEY_READY, false),
                probs = bundle.getFloatArray(AiInferenceProvider.KEY_PROBS),
                elapsedMs = bundle.getLong(AiInferenceProvider.KEY_ELAPSED_MS, 0L)
            )
        } catch (_: Throwable) {
            future.cancel(true)
            null
        }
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
            CloudBlockSnapshot(
                localUsers = MarkedAiUserStore.decodeJson(
                    bundle.getString(AiInferenceProvider.KEY_BLOCKED_USERS_JSON)
                ),
                sharedUids = bundle.getLongArray(AiInferenceProvider.KEY_SHARED_UIDS)?.toList().orEmpty(),
                optOutUids = bundle.getLongArray(AiInferenceProvider.KEY_OPT_OUT_UIDS)?.toList().orEmpty(),
                uploadStatusJson = bundle.getString(AiInferenceProvider.KEY_UPLOAD_STATUS_JSON).orEmpty(),
                syncEnabled = bundle.getBoolean(AiInferenceProvider.KEY_CLOUD_SYNC_ENABLED, true),
                uploadEnabled = bundle.getBoolean(AiInferenceProvider.KEY_CLOUD_UPLOAD_ENABLED, false)
            )
        } catch (_: Throwable) {
            future.cancel(true)
            null
        }
    }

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
