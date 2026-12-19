package io.github.tomorisuki2333.blockerai.cloud

import android.content.Context
import io.github.tomorisuki2333.blockerai.ai.MarkedAiUserStore
import io.github.tomorisuki2333.blockerai.config.PrefsStore
import io.github.tomorisuki2333.blockerai.core.CloudUploadPolicy
import io.github.tomorisuki2333.blockerai.core.EffectiveBlocklist
import io.github.tomorisuki2333.blockerai.core.SharedUidList
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Runs only inside the module process, and network work stays on `:ai_engine`.
 * Local mark/unmark always happens before any upload or sync.
 */
object CloudCoordinator {
    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "CloudBlocklist").apply { isDaemon = true }
    }
    private val started = AtomicBoolean(false)

    fun start(context: Context) {
        val app = context.applicationContext ?: context
        if (!started.compareAndSet(false, true)) {
            executor.execute { runCatching { syncAndFlush(app) } }
            return
        }
        executor.execute {
            while (true) {
                runCatching { syncAndFlush(app) }
                try {
                    Thread.sleep(60_000L)
                } catch (_: InterruptedException) {
                    return@execute
                }
            }
        }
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

    fun syncAndFlush(context: Context) {
        val settings = settings(context)
        if (settings.syncEnabled && settings.hasPublicListUrl()) {
            syncPublicList(context, settings.publicListUrl)
        }
        if (settings.uploadEnabled && settings.hasIntakeUrl()) {
            flushUploads(context)
            flushWithdrawals(context)
        } else {
            flushWithdrawals(context)
        }
    }

    private fun syncPublicList(context: Context, url: String) {
        val fetched = CloudHttpsClient.fetchPublicList(url, SharedBlocklistStore.etag(context)) ?: return
        if (fetched.notModified) return
        val parsed = SharedUidList.parse(fetched.body) ?: return
        SharedBlocklistStore.replaceShared(context, parsed, fetched.etag)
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
