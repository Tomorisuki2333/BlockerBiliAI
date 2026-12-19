package io.github.tomorisuki2333.blockerai.cloud

import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.nio.charset.StandardCharsets

data class PublicListFetch(
    val notModified: Boolean,
    val body: String?,
    val etag: String?
)

/**
 * HTTPS-only client used exclusively from `:ai_engine`.
 * Never sends a GitHub token.
 */
object CloudHttpsClient {
    private const val CONNECT_TIMEOUT_MS = 8_000
    private const val READ_TIMEOUT_MS = 8_000

    fun fetchPublicList(url: String, etag: String?): PublicListFetch? {
        if (!url.startsWith("https://")) return null
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL(url).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = READ_TIMEOUT_MS
                instanceFollowRedirects = true
                setRequestProperty("Accept", "text/plain")
                if (!etag.isNullOrBlank()) {
                    setRequestProperty("If-None-Match", etag)
                }
            }
            val code = conn.responseCode
            if (code == HttpURLConnection.HTTP_NOT_MODIFIED) {
                return PublicListFetch(notModified = true, body = null, etag = etag)
            }
            if (code !in 200..299) return null
            val body = conn.inputStream.bufferedReader(StandardCharsets.UTF_8).use(BufferedReader::readText)
            PublicListFetch(
                notModified = false,
                body = body,
                etag = conn.getHeaderField("ETag")
            )
        } catch (_: Throwable) {
            null
        } finally {
            conn?.disconnect()
        }
    }

    fun postJson(url: String, json: String): Boolean {
        if (!url.startsWith("https://")) return false
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL(url).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = READ_TIMEOUT_MS
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("Accept", "application/json")
            }
            conn.outputStream.use { it.write(json.toByteArray(StandardCharsets.UTF_8)) }
            conn.responseCode in 200..299
        } catch (_: Throwable) {
            false
        } finally {
            conn?.disconnect()
        }
    }
}
