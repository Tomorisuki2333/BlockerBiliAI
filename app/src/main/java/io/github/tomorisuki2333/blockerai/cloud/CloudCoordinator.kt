package io.github.tomorisuki2333.blockerai.cloud

import android.content.Context
import io.github.tomorisuki2333.blockerai.ai.MarkedAiUserStore
import io.github.tomorisuki2333.blockerai.config.PrefsStore
import io.github.tomorisuki2333.blockerai.core.CloudUploadPolicy
import io.github.tomorisuki2333.blockerai.core.EffectiveBlocklist
import io.github.tomorisuki2333.blockerai.core.SharedUidList
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

enum class CloudSyncStatus {
    UPDATED,
    NOT_MODIFIED,
    DISABLED,
    FAILED
}

data class CloudSyncOutcome(
    val status: CloudSyncStatus,
    val sharedCount: Int
)

/**
 * Runs only inside the module process, and network work stays on `:ai_engine`.
 * Local mark/unmark always happens before any upload or sync.
 */
object CloudCoordinator {
    private val executor = Executors.newSingleThreadScheduledExecutor { r ->
        Thread(r, "CloudBlocklist").apply { isDaemon = true }
    }
    private val started = AtomicBoolean(false)
    private val syncing = AtomicBoolean(false)

    fun isSyncing(): Boolean = syncing.get()

    fun start(context: Context) {
        val app = context.applicationContext ?: context
        if (!started.compareAndSet(false, true)) {
            executor.execute { runCatching { syncAndFlush(app) } }
            return
        }
        executor.scheduleWithFixedDelay(
            { runCatching { syncAndFlush(app) } },
            0L,
            60_000L,
            TimeUnit.MILLISECONDS
        )
    }

    fun settings(context: Context): CloudSettings {
        val prefs = context.getSharedPreferences(PrefsStore.PREF_GROUP, Context.MODE_PRIVATE)
        return PrefsStore.readCloud(prefs)
    }

    fun effectiveUids(context: Context): LongArray {
        val settings = settings(context)
        val local = MarkedAiUserStore.uids(context).toList()
        val shared = SharedBlocklistStore.sharedUids(context)
        val optOut = SharedBlocklistStore.optOutUids(context)
        val effective = EffectiveBlocklist.compute(local, shared, optOut, settings.syncEnabled)
        return effective.toLongArray()
    }

    fun onLocalMarked(context: Context, mid: Long, authorName: String, sampleMessage: String) {
        val app = context.applicationContext ?: context
        val settings = settings(app)
        if (!CloudUploadPolicy.canUpload(settings.uploadEnabled, mid, sampleMessage)) {
            return
        }
        CloudReportQueue.enqueueUpload(app, mid, authorName, sampleMessage)
        executor.execute { runCatching { flushUploads(app) } }
    }

    fun onLocalUnmarked(context: Context, mid: Long) {
        val app = context.applicationContext ?: context
        if (mid in SharedBlocklistStore.sharedUids(app)) {
            // Already public: one user's unmark does not remove the UID from uids.txt.
            return
        }
        CloudReportQueue.requestWithdraw(app, mid) ?: return
        executor.execute { runCatching { flushWithdrawals(app) } }
    }

    fun optOutShared(context: Context, mid: Long) {
        SharedBlocklistStore.addOptOut(context, mid)
    }

    fun clearLocalOptOutForRemark(context: Context, mid: Long) {
        SharedBlocklistStore.removeOptOut(context, mid)
    }

    fun syncNow(context: Context, timeoutMs: Long = 12_000L): CloudSyncOutcome {
        val app = context.applicationContext ?: context
        val future = executor.submit(Callable {
            val status = syncAndFlush(app)
            CloudSyncOutcome(
                status = status,
                sharedCount = SharedBlocklistStore.sharedUids(app).size
            )
        })
        return try {
            future.get(timeoutMs, TimeUnit.MILLISECONDS)
        } catch (_: Throwable) {
            future.cancel(false)
            CloudSyncOutcome(
                status = CloudSyncStatus.FAILED,
                sharedCount = SharedBlocklistStore.sharedUids(app).size
            )
        }
    }

    fun syncAndFlush(context: Context): CloudSyncStatus {
        val settings = settings(context)
        val status = if (settings.syncEnabled && settings.hasPublicListUrl()) {
            syncPublicList(context, settings.publicListUrl)
        } else {
            CloudSyncStatus.DISABLED
        }
        if (settings.uploadEnabled && settings.hasIntakeUrl()) {
            flushUploads(context)
            flushWithdrawals(context)
        } else {
            flushWithdrawals(context)
        }
        return status
    }

    private fun syncPublicList(context: Context, url: String): CloudSyncStatus {
        syncing.set(true)
        return try {
            val fetched = CloudHttpsClient.fetchPublicList(url, SharedBlocklistStore.etag(context))
                ?: return CloudSyncStatus.FAILED
            if (fetched.notModified) return CloudSyncStatus.NOT_MODIFIED
            val parsed = SharedUidList.parse(fetched.body) ?: return CloudSyncStatus.FAILED
            SharedBlocklistStore.replaceShared(context, parsed, fetched.etag)
            CloudSyncStatus.UPDATED
        } finally {
            syncing.set(false)
        }
    }

    private fun flushUploads(context: Context) {
        val settings = settings(context)
        if (!settings.uploadEnabled || !settings.hasIntakeUrl()) return
        val installId = CloudReportQueue.installId(context)
        for (report in CloudReportQueue.pendingUploads(context)) {
            if (report.sampleMessage.isBlank()) continue
            val json = buildString {
                append("{\"action\":\"report\"")
                append(",\"reportId\":").append(jsonQuote(report.reportId))
                append(",\"mid\":").append(report.mid)
                append(",\"authorName\":").append(jsonQuote(report.authorName))
                append(",\"sampleMessage\":").append(jsonQuote(report.sampleMessage))
                append(",\"installId\":").append(jsonQuote(installId))
                append(",\"createdAtMs\":").append(report.createdAtMs)
                append('}')
            }
            val ok = CloudHttpsClient.postJson(settings.intakeUrl, json)
            if (ok) {
                CloudReportQueue.markSubmitted(context, report.reportId)
            } else {
                CloudReportQueue.markUploadFailed(context, report.reportId)
            }
        }
    }

    private fun flushWithdrawals(context: Context) {
        val settings = settings(context)
        if (!settings.hasIntakeUrl()) return
        val installId = CloudReportQueue.installId(context)
        for (report in CloudReportQueue.pendingWithdrawals(context)) {
            val json = buildString {
                append("{\"action\":\"withdraw\"")
                append(",\"reportId\":").append(jsonQuote(report.reportId))
                append(",\"mid\":").append(report.mid)
                append(",\"installId\":").append(jsonQuote(installId))
                append('}')
            }
            if (CloudHttpsClient.postJson(settings.intakeUrl, json)) {
                CloudReportQueue.markWithdrawn(context, report.reportId)
            }
        }
    }

    fun uploadStatusLabel(
        context: Context,
        mid: Long,
        sampleMessage: String,
        uploadEnabled: Boolean
    ): String {
        val shared = SharedBlocklistStore.sharedUids(context)
        if (mid in shared) return "已出现在公开名单"
        if (sampleMessage.isBlank()) return "仅本地"
        if (!uploadEnabled) return "未开启上报"
        val report = CloudReportQueue.latestForMid(context, mid) ?: return "未开启上报"
        return when (report.state) {
            CloudReport.STATE_PENDING_UPLOAD -> "待上传"
            CloudReport.STATE_UPLOAD_FAILED -> "上传失败"
            CloudReport.STATE_SUBMITTED, CloudReport.STATE_PENDING_WITHDRAW -> "已提交审核"
            CloudReport.STATE_WITHDRAWN -> "未开启上报"
            else -> "已提交审核"
        }
    }

    private fun jsonQuote(s: String): String {
        val sb = StringBuilder(s.length + 2)
        sb.append('"')
        for (ch in s) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> sb.append(ch)
            }
        }
        sb.append('"')
        return sb.toString()
    }
}
