package io.github.tomorisuki2333.blockerai.cloud

import android.content.Context
import java.io.File
import java.util.UUID

data class CloudReport(
    val reportId: String,
    val mid: Long,
    val authorName: String,
    val sampleMessage: String,
    val createdAtMs: Long,
    val state: String
) {
    companion object {
        const val STATE_PENDING_UPLOAD = "pending_upload"
        const val STATE_SUBMITTED = "submitted"
        const val STATE_UPLOAD_FAILED = "upload_failed"
        const val STATE_PENDING_WITHDRAW = "pending_withdraw"
        const val STATE_WITHDRAWN = "withdrawn"
    }
}

object CloudReportQueue {
    private const val FILE_NAME = "cloud_report_queue.json"
    private const val INSTALL_PREFS = "cloud_install"
    private const val KEY_INSTALL_ID = "install_id"

    private val lock = Any()

    @Volatile
    private var cached: MutableList<CloudReport>? = null

    fun installId(context: Context): String {
        val prefs = context.getSharedPreferences(INSTALL_PREFS, Context.MODE_PRIVATE)
        val existing = prefs.getString(KEY_INSTALL_ID, null)
        if (!existing.isNullOrBlank()) return existing
        val created = UUID.randomUUID().toString()
        prefs.edit().putString(KEY_INSTALL_ID, created).apply()
        return created
    }

    fun list(context: Context): List<CloudReport> = synchronized(lock) {
        ensureLoaded(context).toList()
    }

    fun latestForMid(context: Context, mid: Long): CloudReport? = synchronized(lock) {
        ensureLoaded(context).lastOrNull { it.mid == mid }
    }

    fun enqueueUpload(
        context: Context,
        mid: Long,
        authorName: String,
        sampleMessage: String
    ): CloudReport = synchronized(lock) {
        val list = ensureLoaded(context)
        val existing = list.lastOrNull {
            it.mid == mid && it.state != CloudReport.STATE_WITHDRAWN
        }
        if (existing != null && existing.state != CloudReport.STATE_UPLOAD_FAILED) {
            return existing
        }
        val report = CloudReport(
            reportId = UUID.randomUUID().toString(),
            mid = mid,
            authorName = authorName.take(64),
            sampleMessage = sampleMessage.take(300),
            createdAtMs = System.currentTimeMillis(),
            state = CloudReport.STATE_PENDING_UPLOAD
        )
        list.add(report)
        saveLocked(context, list)
        report
    }

    fun markSubmitted(context: Context, reportId: String) = updateState(
        context,
        reportId,
        CloudReport.STATE_SUBMITTED
    )

    fun markUploadFailed(context: Context, reportId: String) = updateState(
        context,
        reportId,
        CloudReport.STATE_UPLOAD_FAILED
    )

    fun requestWithdraw(context: Context, mid: Long): CloudReport? = synchronized(lock) {
        val list = ensureLoaded(context)
        val idx = list.indexOfLast {
            it.mid == mid && (
                it.state == CloudReport.STATE_PENDING_UPLOAD ||
                    it.state == CloudReport.STATE_UPLOAD_FAILED ||
                    it.state == CloudReport.STATE_SUBMITTED ||
                    it.state == CloudReport.STATE_PENDING_WITHDRAW
                )
        }
        if (idx < 0) return null
        val current = list[idx]
        val nextState = if (current.state == CloudReport.STATE_SUBMITTED ||
            current.state == CloudReport.STATE_PENDING_WITHDRAW
        ) {
            CloudReport.STATE_PENDING_WITHDRAW
        } else {
            CloudReport.STATE_WITHDRAWN
        }
        val updated = current.copy(state = nextState)
        list[idx] = updated
        saveLocked(context, list)
        updated
    }

    fun markWithdrawn(context: Context, reportId: String) = updateState(
        context,
        reportId,
        CloudReport.STATE_WITHDRAWN
    )

    fun pendingUploads(context: Context): List<CloudReport> = synchronized(lock) {
        ensureLoaded(context).filter {
            it.state == CloudReport.STATE_PENDING_UPLOAD || it.state == CloudReport.STATE_UPLOAD_FAILED
        }
    }

    fun pendingWithdrawals(context: Context): List<CloudReport> = synchronized(lock) {
        ensureLoaded(context).filter { it.state == CloudReport.STATE_PENDING_WITHDRAW }
    }

    private fun updateState(context: Context, reportId: String, state: String) = synchronized(lock) {
        val list = ensureLoaded(context)
        val idx = list.indexOfFirst { it.reportId == reportId }
        if (idx >= 0) {
            list[idx] = list[idx].copy(state = state)
            saveLocked(context, list)
        }
    }

    private fun ensureLoaded(context: Context): MutableList<CloudReport> {
        cached?.let { return it }
        val file = File(context.filesDir, FILE_NAME)
        val loaded = ArrayList<CloudReport>()
        if (file.isFile) {
            val raw = runCatching { file.readText(Charsets.UTF_8) }.getOrNull().orEmpty()
            loaded.addAll(decode(raw))
        }
        cached = loaded
        return loaded
    }

    private fun saveLocked(context: Context, list: List<CloudReport>) {
        runCatching {
            val file = File(context.filesDir, FILE_NAME)
            val tmp = File(file.parentFile, "$FILE_NAME.tmp")
            val encoded = encode(list)
            tmp.writeText(encoded, Charsets.UTF_8)
            if (!tmp.renameTo(file)) {
                file.writeText(encoded, Charsets.UTF_8)
                tmp.delete()
            }
        }
    }

    private fun encode(list: List<CloudReport>): String {
        val sb = StringBuilder()
        sb.append('[')
        list.forEachIndexed { index, item ->
            if (index > 0) sb.append(',')
            sb.append("{\"reportId\":").append(quote(item.reportId))
            sb.append(",\"mid\":").append(item.mid)
            sb.append(",\"authorName\":").append(quote(item.authorName))
            sb.append(",\"sampleMessage\":").append(quote(item.sampleMessage))
            sb.append(",\"createdAtMs\":").append(item.createdAtMs)
            sb.append(",\"state\":").append(quote(item.state))
            sb.append('}')
        }
        sb.append(']')
        return sb.toString()
    }

    private fun decode(raw: String): List<CloudReport> {
        if (raw.isBlank()) return emptyList()
        val out = ArrayList<CloudReport>()
        val objects = raw.split("},{")
        for (chunk in objects) {
            val mid = Regex("\"mid\":(\\d+)").find(chunk)?.groupValues?.get(1)?.toLongOrNull() ?: continue
            val reportId = Regex("\"reportId\":\"([^\"]+)\"").find(chunk)?.groupValues?.get(1) ?: continue
            val name = Regex("\"authorName\":\"(.*?)\"(?:,|$)").find(chunk)?.groupValues?.get(1).orEmpty()
            val sample = Regex("\"sampleMessage\":\"(.*?)\"(?:,|$)").find(chunk)?.groupValues?.get(1).orEmpty()
            val ts = Regex("\"createdAtMs\":(\\d+)").find(chunk)?.groupValues?.get(1)?.toLongOrNull() ?: 0L
            val state = Regex("\"state\":\"([^\"]+)\"").find(chunk)?.groupValues?.get(1)
                ?: CloudReport.STATE_PENDING_UPLOAD
            out.add(
                CloudReport(
                    reportId = reportId,
                    mid = mid,
                    authorName = unescape(name),
                    sampleMessage = unescape(sample),
                    createdAtMs = ts,
                    state = state
                )
            )
        }
        return out
    }

    private fun quote(s: String): String {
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

    private fun unescape(s: String): String {
        return s.replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t")
            .replace("\\\"", "\"").replace("\\\\", "\\")
    }
}
