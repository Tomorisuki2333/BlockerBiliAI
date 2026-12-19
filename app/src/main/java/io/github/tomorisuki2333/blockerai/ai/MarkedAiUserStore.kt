package io.github.tomorisuki2333.blockerai.ai

import android.content.Context
import java.io.File
import java.util.concurrent.atomic.AtomicLong

data class MarkedAiUser(
    val mid: Long,
    val authorName: String,
    val sampleMessage: String = "",
    val markedAtMs: Long = System.currentTimeMillis()
)

/**
 * Thread-safe persistent store for users locally marked as AI via Bilibili's comment three-dot menu.
 * Persists in the module's private files directory (`marked_ai_users.json`) inside `:ai_engine`
 * and is shared with both Bilibili (via `AiInferenceProvider`) and `MainActivity`.
 *
 * Uses pure-Kotlin JSON encoding/decoding (no `org.json` dependency) so serialization is identical
 * across Android runtime and JVM unit tests.
 */
object MarkedAiUserStore {
    private const val FILE_NAME = "marked_ai_users.json"
    private const val MAX_USERS = 10_000
    private const val MAX_SAMPLE_LEN = 300

    private val lock = Any()
    private val versionCounter = AtomicLong(1L)

    @Volatile
    private var cached: LinkedHashMap<Long, MarkedAiUser>? = null

    fun version(): Long = versionCounter.get()

    fun list(context: Context): List<MarkedAiUser> = synchronized(lock) {
        ensureLoaded(context).values.sortedByDescending { it.markedAtMs }
    }

    fun uids(context: Context): LongArray = synchronized(lock) {
        val map = ensureLoaded(context)
        val arr = LongArray(map.size)
        var i = 0
        for (mid in map.keys) {
            arr[i++] = mid
        }
        arr
    }

    fun addOrUpdate(
        context: Context,
        mid: Long,
        authorName: String,
        sampleMessage: String = ""
    ): LongArray = synchronized(lock) {
        val map = ensureLoaded(context)
        if (mid > 0L) {
            val cleanName = authorName.trim().ifEmpty { "UID:$mid" }.take(64)
            val cleanMsg = sampleMessage.trim().take(MAX_SAMPLE_LEN)
            val prev = map[mid]
            val mergedMsg = cleanMsg.ifEmpty { prev?.sampleMessage.orEmpty() }
            map[mid] = MarkedAiUser(
                mid = mid,
                authorName = cleanName,
                sampleMessage = mergedMsg,
                markedAtMs = System.currentTimeMillis()
            )
            if (map.size > MAX_USERS) {
                val oldestKey = map.entries.minByOrNull { it.value.markedAtMs }?.key
                if (oldestKey != null) map.remove(oldestKey)
            }
            saveLocked(context, map)
            versionCounter.incrementAndGet()
        }
        val arr = LongArray(map.size)
        var i = 0
        for (k in map.keys) arr[i++] = k
        arr
    }

    fun remove(context: Context, mid: Long): LongArray = synchronized(lock) {
        val map = ensureLoaded(context)
        if (map.remove(mid) != null) {
            saveLocked(context, map)
            versionCounter.incrementAndGet()
        }
        val arr = LongArray(map.size)
        var i = 0
        for (k in map.keys) arr[i++] = k
        arr
    }

    fun clear(context: Context): LongArray = synchronized(lock) {
        val map = ensureLoaded(context)
        if (map.isNotEmpty()) {
            map.clear()
            saveLocked(context, map)
            versionCounter.incrementAndGet()
        }
        LongArray(0)
    }

    fun encodeJson(users: Collection<MarkedAiUser>): String {
        val sb = StringBuilder(users.size * 96 + 2)
        sb.append('[')
        var first = true
        for (u in users) {
            if (!first) sb.append(',')
            first = false
            sb.append("{\"mid\":").append(u.mid)
            sb.append(",\"authorName\":").append(jsonQuote(u.authorName))
            sb.append(",\"sampleMessage\":").append(jsonQuote(u.sampleMessage))
            sb.append(",\"markedAtMs\":").append(u.markedAtMs)
            sb.append('}')
        }
        sb.append(']')
        return sb.toString()
    }

    fun decodeJson(raw: String?): List<MarkedAiUser> {
        if (raw.isNullOrBlank()) return emptyList()
        return runCatching {
            val p = MiniJsonParser(raw)
            val arr = p.parseArray() ?: return emptyList()
            val out = ArrayList<MarkedAiUser>(arr.size)
            for (obj in arr) {
                val mid = (obj["mid"] as? Number)?.toLong() ?: 0L
                if (mid <= 0L) continue
                val name = (obj["authorName"] as? String).orEmpty().ifEmpty { "UID:$mid" }
                val msg = (obj["sampleMessage"] as? String).orEmpty()
                val ts = (obj["markedAtMs"] as? Number)?.toLong() ?: 0L
                out.add(MarkedAiUser(mid = mid, authorName = name, sampleMessage = msg, markedAtMs = ts))
            }
            out
        }.getOrDefault(emptyList())
    }

    fun exportAsTrainingJsonl(users: Collection<MarkedAiUser>): String {
        val sb = StringBuilder()
        for (u in users) {
            val msg = u.sampleMessage.trim()
            if (msg.isEmpty()) continue
            sb.append("{\"mid\":").append(u.mid)
            sb.append(",\"author\":").append(jsonQuote(u.authorName))
            sb.append(",\"message\":").append(jsonQuote(msg))
            sb.append(",\"label\":1,\"subtype\":\"user_marked_ai\"}\n")
        }
        return sb.toString()
    }

    private fun jsonQuote(s: String): String {
        val sb = StringBuilder(s.length + 2)
        sb.append('"')
        for (ch in s) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> {
                    if (ch.code < 0x20) {
                        sb.append(String.format("\\u%04x", ch.code))
                    } else {
                        sb.append(ch)
                    }
                }
            }
        }
        sb.append('"')
        return sb.toString()
    }

    private class MiniJsonParser(private val src: String) {
        private var pos = 0

        fun parseArray(): List<Map<String, Any?>>? {
            skipWs()
            if (pos >= src.length || src[pos] != '[') return null
            pos++
            val list = ArrayList<Map<String, Any?>>()
            skipWs()
            if (pos < src.length && src[pos] == ']') {
                pos++
                return list
            }
            while (pos < src.length) {
                skipWs()
                val obj = parseObject() ?: break
                list.add(obj)
                skipWs()
                if (pos < src.length && src[pos] == ',') {
                    pos++
                } else if (pos < src.length && src[pos] == ']') {
                    pos++
                    break
                } else {
                    break
                }
            }
            return list
        }

        private fun parseObject(): Map<String, Any?>? {
            skipWs()
            if (pos >= src.length || src[pos] != '{') return null
            pos++
            val map = LinkedHashMap<String, Any?>()
            skipWs()
            if (pos < src.length && src[pos] == '}') {
                pos++
                return map
            }
            while (pos < src.length) {
                skipWs()
                val key = parseString() ?: break
                skipWs()
                if (pos >= src.length || src[pos] != ':') break
                pos++
                skipWs()
                val value = parseValue()
                map[key] = value
                skipWs()
                if (pos < src.length && src[pos] == ',') {
                    pos++
                } else if (pos < src.length && src[pos] == '}') {
                    pos++
                    break
                } else {
                    break
                }
            }
            return map
        }

        private fun parseValue(): Any? {
            skipWs()
            if (pos >= src.length) return null
            return when (src[pos]) {
                '"' -> parseString()
                '{', '[' -> skipComposite()
                't' -> { pos += 4; true }
                'f' -> { pos += 5; false }
                'n' -> { pos += 4; null }
                else -> parseNumber()
            }
        }

        private fun parseString(): String? {
            if (pos >= src.length || src[pos] != '"') return null
            pos++
            val sb = StringBuilder()
            while (pos < src.length) {
                val c = src[pos++]
                if (c == '"') return sb.toString()
                if (c == '\\' && pos < src.length) {
                    when (val esc = src[pos++]) {
                        '"' -> sb.append('"')
                        '\\' -> sb.append('\\')
                        '/' -> sb.append('/')
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            if (pos + 4 <= src.length) {
                                val hex = src.substring(pos, pos + 4)
                                pos += 4
                                hex.toIntOrNull(16)?.let { sb.append(it.toChar()) }
                            }
                        }
                        else -> sb.append(esc)
                    }
                } else {
                    sb.append(c)
                }
            }
            return sb.toString()
        }

        private fun parseNumber(): Long {
            val start = pos
            if (pos < src.length && (src[pos] == '-' || src[pos] == '+')) pos++
            while (pos < src.length && (src[pos].isDigit() || src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E')) {
                pos++
            }
            val token = src.substring(start, pos)
            return token.toLongOrNull() ?: token.toDoubleOrNull()?.toLong() ?: 0L
        }

        private fun skipComposite(): Any? {
            val open = src[pos++]
            val close = if (open == '{') '}' else ']'
            var depth = 1
            while (pos < src.length && depth > 0) {
                when (src[pos++]) {
                    '"' -> {
                        pos--
                        parseString()
                    }
                    open -> depth++
                    close -> depth--
                }
            }
            return null
        }

        private fun skipWs() {
            while (pos < src.length && src[pos].isWhitespace()) pos++
        }
    }

    private fun storageFile(context: Context): File = File(context.filesDir, FILE_NAME)

    private fun ensureLoaded(context: Context): LinkedHashMap<Long, MarkedAiUser> {
        cached?.let { return it }
        val map = LinkedHashMap<Long, MarkedAiUser>()
        val file = storageFile(context)
        if (file.isFile) {
            val raw = runCatching { file.readText(Charsets.UTF_8) }.getOrNull()
            for (u in decodeJson(raw)) {
                map[u.mid] = u
            }
        }
        cached = map
        return map
    }

    private fun saveLocked(context: Context, map: Map<Long, MarkedAiUser>) {
        runCatching {
            val file = storageFile(context)
            val tmp = File(file.parentFile, "$FILE_NAME.tmp")
            tmp.writeText(encodeJson(map.values), Charsets.UTF_8)
            if (!tmp.renameTo(file)) {
                file.writeText(encodeJson(map.values), Charsets.UTF_8)
                tmp.delete()
            }
        }
    }
}
