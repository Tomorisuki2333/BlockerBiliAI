package io.github.tomorisuki2333.blockerai.ai

import android.content.ContentProvider
import android.content.ContentValues
import android.database.Cursor
import android.net.Uri
import android.os.Binder
import android.os.Bundle
import android.os.SystemClock
import io.github.tomorisuki2333.blockerai.cloud.CloudCoordinator
import io.github.tomorisuki2333.blockerai.cloud.SharedBlocklistStore
import io.github.tomorisuki2333.blockerai.core.TargetPackages

/**
 * Isolated `:ai_engine` process ContentProvider serving ONNX batch predictions to Bilibili's hooked
 * process and the companion settings sandbox.
 */
class AiInferenceProvider : ContentProvider() {

    override fun onCreate(): Boolean {
        val ctx = context?.applicationContext ?: context
        if (ctx != null) {
            Thread({
                runCatching { ModelStorage.ensureBuiltinInstalled(ctx) }
            }, "YubaguBuiltinUnpack").apply { isDaemon = true }.start()
            CloudCoordinator.start(ctx)
        }
        return true
    }

    override fun call(method: String, arg: String?, extras: Bundle?): Bundle {
        val ctx = context ?: return Bundle()
        if (!isCallerAllowed()) {
            return Bundle().apply { putBoolean(KEY_READY, false) }
        }

        return when (method) {
            METHOD_STATUS -> {
                ModelStorage.ensureBuiltinInstalled(ctx)
                val st = ModelStorage.status(ctx)
                Bundle().apply {
                    putBoolean(KEY_READY, st.installed)
                    putLong(KEY_MODEL_BYTES, st.modelSizeBytes)
                    putString(KEY_META, st.metaText)
                    putString(KEY_SOURCE, st.source.name)
                }
            }

            METHOD_SCORE_BATCH -> {
                val inputs = extras?.getStringArrayList(KEY_INPUTS).orEmpty()
                if (inputs.isEmpty()) {
                    return Bundle().apply {
                        putBoolean(KEY_READY, OnnxCommentClassifier.isReady(ctx))
                        putFloatArray(KEY_PROBS, FloatArray(0))
                        putLong(KEY_ELAPSED_MS, 0L)
                    }
                }
                val t0 = SystemClock.elapsedRealtime()
                val probs = OnnxCommentClassifier.predictBatch(ctx, inputs)
                val elapsed = SystemClock.elapsedRealtime() - t0
                Bundle().apply {
                    putBoolean(KEY_READY, probs != null)
                    if (probs != null) {
                        putFloatArray(KEY_PROBS, probs)
                    }
                    putLong(KEY_ELAPSED_MS, elapsed)
                }
            }

            METHOD_MARK_AI_USER -> {
                val mid = extras?.getLong(KEY_MID, 0L) ?: 0L
                val name = extras?.getString(KEY_AUTHOR_NAME).orEmpty()
                val sample = extras?.getString(KEY_SAMPLE_MESSAGE).orEmpty()
                MarkedAiUserStore.addOrUpdate(ctx, mid, name, sample)
                CloudCoordinator.clearLocalOptOutForRemark(ctx, mid)
                CloudCoordinator.onLocalMarked(ctx, mid, name, sample)
                val uids = CloudCoordinator.effectiveUids(ctx)
                Bundle().apply {
                    putBoolean(KEY_READY, mid > 0L)
                    putLongArray(KEY_BLOCKED_UIDS, uids)
                    putLong(KEY_BLOCKED_VERSION, MarkedAiUserStore.version())
                }
            }

            METHOD_UNMARK_AI_USER -> {
                val mid = extras?.getLong(KEY_MID, 0L) ?: 0L
                val localBefore = MarkedAiUserStore.uids(ctx).contains(mid)
                MarkedAiUserStore.remove(ctx, mid)
                CloudCoordinator.onLocalUnmarked(ctx, mid)
                if (!localBefore && mid in SharedBlocklistStore.sharedUids(ctx)) {
                    CloudCoordinator.optOutShared(ctx, mid)
                }
                val uids = CloudCoordinator.effectiveUids(ctx)
                Bundle().apply {
                    putBoolean(KEY_READY, true)
                    putLongArray(KEY_BLOCKED_UIDS, uids)
                    putLong(KEY_BLOCKED_VERSION, MarkedAiUserStore.version())
                }
            }

            METHOD_OPT_OUT_SHARED_USER -> {
                val mid = extras?.getLong(KEY_MID, 0L) ?: 0L
                CloudCoordinator.optOutShared(ctx, mid)
                val uids = CloudCoordinator.effectiveUids(ctx)
                Bundle().apply {
                    putBoolean(KEY_READY, mid > 0L)
                    putLongArray(KEY_BLOCKED_UIDS, uids)
                    putLong(KEY_BLOCKED_VERSION, MarkedAiUserStore.version())
                }
            }

            METHOD_GET_BLOCKED_USERS -> {
                CloudCoordinator.start(ctx)
                val users = MarkedAiUserStore.list(ctx)
                val uids = CloudCoordinator.effectiveUids(ctx)
                val settings = CloudCoordinator.settings(ctx)
                Bundle().apply {
                    putBoolean(KEY_READY, true)
                    putLongArray(KEY_BLOCKED_UIDS, uids)
                    putString(KEY_BLOCKED_USERS_JSON, MarkedAiUserStore.encodeJson(users))
                    putLongArray(KEY_SHARED_UIDS, SharedBlocklistStore.sharedUids(ctx).toLongArray())
                    putLongArray(KEY_OPT_OUT_UIDS, SharedBlocklistStore.optOutUids(ctx).toLongArray())
                    putString(KEY_UPLOAD_STATUS_JSON, encodeUploadStatus(ctx, users, settings.uploadEnabled))
                    putBoolean(KEY_CLOUD_SYNC_ENABLED, settings.syncEnabled)
                    putBoolean(KEY_CLOUD_UPLOAD_ENABLED, settings.uploadEnabled)
                    putLong(KEY_BLOCKED_VERSION, MarkedAiUserStore.version())
                }
            }

            METHOD_CLEAR_BLOCKED_USERS -> {
                MarkedAiUserStore.clear(ctx)
                val uids = CloudCoordinator.effectiveUids(ctx)
                Bundle().apply {
                    putBoolean(KEY_READY, true)
                    putLongArray(KEY_BLOCKED_UIDS, uids)
                    putLong(KEY_BLOCKED_VERSION, MarkedAiUserStore.version())
                }
            }

            else -> Bundle()
        }
    }

    private fun isCallerAllowed(): Boolean {
        val caller = callingPackage
        if (caller == null) {
            return Binder.getCallingUid() == android.os.Process.myUid()
        }
        return caller == context?.packageName ||
            caller in TargetPackages.ALL ||
            caller in PILI_PLUS_CALLERS
    }

    override fun query(
        uri: Uri,
        projection: Array<out String>?,
        selection: String?,
        selectionArgs: Array<out String>?,
        sortOrder: String?
    ): Cursor? = null

    override fun getType(uri: Uri): String? = null
    override fun insert(uri: Uri, values: ContentValues?): Uri? = null
    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?): Int = 0
    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?): Int = 0

    companion object {
        const val AUTHORITY = "io.github.tomorisuki2333.blockerai.ai"
        val CONTENT_URI: Uri = Uri.parse("content://$AUTHORITY")

        /**
         * Cross-app protocol used by hooked Bilibili processes and PiliPlus:
         * - `status`: no extras. Returns [KEY_READY] plus model metadata.
         * - `score_batch`: extras [KEY_INPUTS] is `ArrayList<String>`.
         *   Returns [KEY_READY], [KEY_PROBS] (`FloatArray` aligned with inputs),
         *   and [KEY_ELAPSED_MS]. Unauthorized callers receive `ready=false`.
         */
        const val METHOD_STATUS = "status"
        const val METHOD_SCORE_BATCH = "score_batch"
        const val METHOD_MARK_AI_USER = "mark_ai_user"
        const val METHOD_UNMARK_AI_USER = "unmark_ai_user"
        const val METHOD_GET_BLOCKED_USERS = "get_blocked_users"
        const val METHOD_CLEAR_BLOCKED_USERS = "clear_blocked_users"
        const val METHOD_OPT_OUT_SHARED_USER = "opt_out_shared_user"

        const val KEY_INPUTS = "inputs"
        const val KEY_PROBS = "probs"
        const val KEY_READY = "ready"
        const val KEY_ELAPSED_MS = "elapsed_ms"
        const val KEY_MODEL_BYTES = "model_bytes"
        const val KEY_META = "meta"
        const val KEY_SOURCE = "source"
        const val KEY_MID = "mid"
        const val KEY_AUTHOR_NAME = "author_name"
        const val KEY_SAMPLE_MESSAGE = "sample_message"
        const val KEY_BLOCKED_UIDS = "blocked_uids"
        const val KEY_BLOCKED_USERS_JSON = "blocked_users_json"
        const val KEY_BLOCKED_VERSION = "blocked_version"
        const val KEY_SHARED_UIDS = "shared_uids"
        const val KEY_OPT_OUT_UIDS = "opt_out_uids"
        const val KEY_UPLOAD_STATUS_JSON = "upload_status_json"
        const val KEY_CLOUD_SYNC_ENABLED = "cloud_sync_enabled"
        const val KEY_CLOUD_UPLOAD_ENABLED = "cloud_upload_enabled"

        private fun encodeUploadStatus(
            ctx: android.content.Context,
            users: List<MarkedAiUser>,
            uploadEnabled: Boolean
        ): String {
            val sb = StringBuilder()
            sb.append('{')
            users.forEachIndexed { index, user ->
                if (index > 0) sb.append(',')
                sb.append('"').append(user.mid).append("\":")
                val label = CloudCoordinator.uploadStatusLabel(
                    ctx,
                    user.mid,
                    user.sampleMessage,
                    uploadEnabled
                )
                sb.append('"').append(label).append('"')
            }
            sb.append('}')
            return sb.toString()
        }

        /** PiliPlus release / debug / dev applicationIds allowed to call this provider. */
        val PILI_PLUS_CALLERS: Set<String> = setOf(
            "com.example.piliplus",
            "com.example.piliplus.debug",
            "com.example.piliplus.dev",
        )
    }
}
