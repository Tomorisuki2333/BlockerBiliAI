package io.github.tomorisuki2333.blockerai.config

import android.content.Context
import android.content.SharedPreferences
import io.github.tomorisuki2333.blockerai.cloud.CloudSettings
import io.github.tomorisuki2333.blockerai.core.DetectionMode
import io.github.tomorisuki2333.blockerai.core.FilterConfig
import io.github.tomorisuki2333.blockerai.core.SubReplyMode
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

object PrefsStore {
    const val PREF_GROUP = "yubagu_blocker_prefs"

    private const val CURRENT_SCHEMA_VERSION = 6
    private const val KEY_SCHEMA_VERSION = "config_schema_version"

    private const val KEY_ENABLED = "enabled"
    private const val KEY_DETECTION_MODE = "detection_mode"
    private const val KEY_SUB_MODE = "sub_reply_mode"
    private const val KEY_PROTECT_PINNED = "protect_pinned"
    private const val KEY_CUSTOM_WORDS = "custom_words_lines"
    private const val KEY_CUSTOM_USERNAMES = "custom_usernames_lines"
    private const val KEY_DEBUG_LOG = "debug_log"

    private const val KEY_HEURISTIC_THRESHOLD = "heuristic_threshold"
    private const val KEY_HIGH_LIKE_PROTECT = "high_like_protect"

    private const val KEY_AI_THRESHOLD = "ai_threshold"
    private const val KEY_AI_GRAY_MIN_SCORE = "ai_gray_min_score"
    private const val KEY_AI_MIN_LENGTH = "ai_min_length"
    private const val KEY_ACCOUNT_RISK_ENABLED = "account_risk_enabled"

    private const val KEY_BLOCK_MENTION_SMART = "block_mention_smart"
    private const val KEY_MENTION_KEYWORDS = "mention_keywords_lines"
    private const val KEY_BLOCK_ALL_MENTIONS = "block_all_mentions"

    private const val KEY_CLOUD_SYNC = "cloud_sync_enabled"
    private const val KEY_CLOUD_UPLOAD = "cloud_upload_enabled"
    private const val KEY_CLOUD_LIST_URL = "cloud_public_list_url"
    private const val KEY_CLOUD_INTAKE_URL = "cloud_intake_url"

    fun read(prefs: SharedPreferences?): FilterConfig {
        if (prefs == null) return FilterConfig()
        return runCatching {
            val schemaVer = prefs.getInt(KEY_SCHEMA_VERSION, 1)

            // Upgrade from v1 prefs (schema 1): apply calibrated v2.2 defaults while keeping user's custom lists
            if (schemaVer < 2) {
                return@runCatching FilterConfig(
                    enabled = prefs.getBoolean(KEY_ENABLED, true),
                    detectionMode = DetectionMode.HYBRID,
                    subReplyMode = SubReplyMode.fromPrefValue(
                        prefs.getString(KEY_SUB_MODE, SubReplyMode.ONLY.prefValue)
                    ),
                    protectPinned = prefs.getBoolean(KEY_PROTECT_PINNED, true),
                    customWords = decodeLines(prefs.getString(KEY_CUSTOM_WORDS, null)),
                    customUsernames = decodeLines(prefs.getString(KEY_CUSTOM_USERNAMES, null)),
                    debugLog = prefs.getBoolean(KEY_DEBUG_LOG, false),
                    heuristicThreshold = 3.0f,
                    highLikeProtect = prefs.getInt(KEY_HIGH_LIKE_PROTECT, 200),
                    aiThreshold = 0.75f,
                    aiGrayMinScore = -1.8f,
                    aiMinLength = 6,
                    accountRiskEnabled = true
                ).normalized()
            }

            // Schema 2..4: keep user-selected engine & threshold choices (brute-force BlockTier removed)
            FilterConfig(
                enabled = prefs.getBoolean(KEY_ENABLED, true),
                detectionMode = DetectionMode.fromPrefValue(
                    prefs.getString(KEY_DETECTION_MODE, DetectionMode.HYBRID.prefValue)
                ),
                subReplyMode = SubReplyMode.fromPrefValue(
                    prefs.getString(KEY_SUB_MODE, SubReplyMode.ONLY.prefValue)
                ),
                protectPinned = prefs.getBoolean(KEY_PROTECT_PINNED, true),
                customWords = decodeLines(prefs.getString(KEY_CUSTOM_WORDS, null)),
                customUsernames = decodeLines(prefs.getString(KEY_CUSTOM_USERNAMES, null)),
                debugLog = prefs.getBoolean(KEY_DEBUG_LOG, false),
                heuristicThreshold = prefs.getFloat(KEY_HEURISTIC_THRESHOLD, 3.0f),
                highLikeProtect = prefs.getInt(KEY_HIGH_LIKE_PROTECT, 200),
                aiThreshold = prefs.getFloat(KEY_AI_THRESHOLD, 0.75f),
                aiGrayMinScore = if (schemaVer < 4) -1.8f else prefs.getFloat(KEY_AI_GRAY_MIN_SCORE, -1.8f),
                aiMinLength = if (schemaVer < 4) 6 else prefs.getInt(KEY_AI_MIN_LENGTH, 6),
                accountRiskEnabled = prefs.getBoolean(KEY_ACCOUNT_RISK_ENABLED, true),
                blockMentionSmart = prefs.getBoolean(KEY_BLOCK_MENTION_SMART, false),
                mentionKeywords = decodeLines(prefs.getString(KEY_MENTION_KEYWORDS, null)),
                blockAllMentions = prefs.getBoolean(KEY_BLOCK_ALL_MENTIONS, false)
            ).normalized()
        }.getOrElse { FilterConfig() }
    }

    fun write(prefs: SharedPreferences, config: FilterConfig) {
        val c = config.normalized()
        prefs.edit()
            .putInt(KEY_SCHEMA_VERSION, CURRENT_SCHEMA_VERSION)
            .putBoolean(KEY_ENABLED, c.enabled)
            .putString(KEY_DETECTION_MODE, c.detectionMode.prefValue)
            .putString(KEY_SUB_MODE, c.subReplyMode.prefValue)
            .putBoolean(KEY_PROTECT_PINNED, c.protectPinned)
            .putString(KEY_CUSTOM_WORDS, encodeLines(c.customWords))
            .putString(KEY_CUSTOM_USERNAMES, encodeLines(c.customUsernames))
            .putBoolean(KEY_DEBUG_LOG, c.debugLog)
            .putFloat(KEY_HEURISTIC_THRESHOLD, c.heuristicThreshold)
            .putInt(KEY_HIGH_LIKE_PROTECT, c.highLikeProtect)
            .putFloat(KEY_AI_THRESHOLD, c.aiThreshold)
            .putFloat(KEY_AI_GRAY_MIN_SCORE, c.aiGrayMinScore)
            .putInt(KEY_AI_MIN_LENGTH, c.aiMinLength)
            .putBoolean(KEY_ACCOUNT_RISK_ENABLED, c.accountRiskEnabled)
            .putBoolean(KEY_BLOCK_MENTION_SMART, c.blockMentionSmart)
            .putString(KEY_MENTION_KEYWORDS, encodeLines(c.mentionKeywords))
            .putBoolean(KEY_BLOCK_ALL_MENTIONS, c.blockAllMentions)
            .apply()
    }

    fun readCloud(prefs: SharedPreferences?): CloudSettings {
        if (prefs == null) return CloudSettings()
        return runCatching {
            CloudSettings(
                syncEnabled = prefs.getBoolean(KEY_CLOUD_SYNC, true),
                uploadEnabled = prefs.getBoolean(KEY_CLOUD_UPLOAD, false),
                publicListUrl = prefs.getString(KEY_CLOUD_LIST_URL, CloudSettings.DEFAULT_PUBLIC_LIST_URL)
                    .orEmpty()
                    .ifBlank { CloudSettings.DEFAULT_PUBLIC_LIST_URL },
                intakeUrl = prefs.getString(KEY_CLOUD_INTAKE_URL, CloudSettings.DEFAULT_INTAKE_URL)
                    .orEmpty()
                    .ifBlank { CloudSettings.DEFAULT_INTAKE_URL }
            ).normalized()
        }.getOrElse { CloudSettings() }
    }

    fun writeCloud(prefs: SharedPreferences, settings: CloudSettings) {
        val c = settings.normalized()
        prefs.edit()
            .putBoolean(KEY_CLOUD_SYNC, c.syncEnabled)
            .putBoolean(KEY_CLOUD_UPLOAD, c.uploadEnabled)
            .putString(KEY_CLOUD_LIST_URL, c.publicListUrl)
            .putString(KEY_CLOUD_INTAKE_URL, c.intakeUrl)
            .apply()
    }

    fun writeSnapshot(context: Context, config: FilterConfig) {
        val c = config.normalized()
        val json = JSONObject()
            .put("enabled", c.enabled)
            .put("detection_mode", c.detectionMode.prefValue)
            .put("sub_reply_mode", c.subReplyMode.prefValue)
            .put("protect_pinned", c.protectPinned)
            .put("heuristic_threshold", c.heuristicThreshold.toDouble())
            .put("high_like_protect", c.highLikeProtect)
            .put("ai_threshold", c.aiThreshold.toDouble())
            .put("ai_gray_min_score", c.aiGrayMinScore.toDouble())
            .put("ai_min_length", c.aiMinLength)
            .put("account_risk_enabled", c.accountRiskEnabled)
            .put("blocked_user_ids", JSONArray(c.blockedUserIds.toList()))
        snapshotFile(context).writeText(json.toString())
    }

    fun readSnapshot(context: Context): FilterConfig? {
        val file = snapshotFile(context)
        if (!file.isFile) return null
        return runCatching {
            val json = JSONObject(file.readText())
            val blocked = linkedSetOf<Long>()
            val arr = json.optJSONArray("blocked_user_ids")
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    val mid = arr.optLong(i, 0L)
                    if (mid > 0L) blocked.add(mid)
                }
            }
            FilterConfig(
                enabled = json.optBoolean("enabled", true),
                detectionMode = DetectionMode.fromPrefValue(json.optString("detection_mode")),
                subReplyMode = SubReplyMode.fromPrefValue(json.optString("sub_reply_mode")),
                protectPinned = json.optBoolean("protect_pinned", true),
                heuristicThreshold = json.optDouble("heuristic_threshold", 3.0).toFloat(),
                highLikeProtect = json.optInt("high_like_protect", 200),
                aiThreshold = json.optDouble("ai_threshold", 0.75).toFloat(),
                aiGrayMinScore = json.optDouble("ai_gray_min_score", -1.8).toFloat(),
                aiMinLength = json.optInt("ai_min_length", 6),
                accountRiskEnabled = json.optBoolean("account_risk_enabled", true),
                blockedUserIds = blocked,
            ).normalized()
        }.getOrNull()
    }

    private fun snapshotFile(context: Context): File {
        return File(context.applicationContext.filesDir, "filter_config_snapshot.json")
    }

    private fun decodeLines(raw: String?): List<String> {
        if (raw.isNullOrBlank()) return emptyList()
        return raw.split('\n').mapNotNull { line ->
            val trimmed = line.trim()
            if (trimmed.isEmpty()) null else trimmed
        }
    }

    private fun encodeLines(items: List<String>): String = items.joinToString("\n")
}
