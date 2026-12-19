package io.github.tomorisuki2333.blockerai.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import io.github.tomorisuki2333.blockerai.core.WordPieceTokenizer
import org.json.JSONObject
import java.nio.LongBuffer
import kotlin.math.exp

/**
 * Local QUInt8 Chinese BERT (`hfl/minirbt-h256`, 6L H256, full 21128 vocab) ONNX sequence classifier
 * running inside the isolated `:ai_engine` process. Automatically unpacks `builtin_yubagu_onnx_v4.zip`
 * and uses `do_lower_case=false`, `max_length=192`.
 */
object OnnxCommentClassifier {
    private const val TAG = "PingbiYubaguAI"
    private const val DEFAULT_MAX_SEQ_LEN = 192
    private const val MAX_CHUNK_BATCH = 24

    private val lock = Any()
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var tokenizer: WordPieceTokenizer? = null
    private var loadedModelLastModified: Long = -1L
    private var loadedVocabLastModified: Long = -1L
    private var loadedMetaLastModified: Long = -1L
    private var maxSeqLen: Int = DEFAULT_MAX_SEQ_LEN
    private var needsTokenTypeIds: Boolean = true

    fun isReady(context: Context): Boolean {
        ModelStorage.ensureBuiltinInstalled(context)
        return ModelStorage.status(context).installed
    }

    fun predictBatch(context: Context, texts: List<String>): FloatArray? {
        if (texts.isEmpty()) return FloatArray(0)
        synchronized(lock) {
            if (!ensureLoadedLocked(context)) return null
            if (texts.size <= MAX_CHUNK_BATCH) {
                return runChunkLocked(texts)
            }
            val all = FloatArray(texts.size)
            var offset = 0
            while (offset < texts.size) {
                val end = minOf(offset + MAX_CHUNK_BATCH, texts.size)
                val chunkProbs = runChunkLocked(texts.subList(offset, end)) ?: return null
                System.arraycopy(chunkProbs, 0, all, offset, chunkProbs.size)
                offset = end
            }
            return all
        }
    }

    private fun runChunkLocked(texts: List<String>): FloatArray? {
        val activeSession = session ?: return null
        val activeEnv = env ?: return null
        val activeTokenizer = tokenizer ?: return null

        val rawTokens = texts.map { activeTokenizer.tokenize(it) }
        val maxTokens = rawTokens.maxOfOrNull { it.size } ?: 0
        val seqLen = minOf(maxSeqLen, maxOf(4, maxTokens + 2))
        val batchSize = texts.size

        val inputIds = LongArray(batchSize * seqLen) { activeTokenizer.padId }
        val attentionMask = LongArray(batchSize * seqLen) { 0L }
        val tokenTypeIds = if (needsTokenTypeIds) LongArray(batchSize * seqLen) { 0L } else null

        for (b in 0 until batchSize) {
            val base = b * seqLen
            val toks = rawTokens[b]
            val used = minOf(toks.size, seqLen - 2)
            inputIds[base] = activeTokenizer.clsId
            attentionMask[base] = 1L
            for (i in 0 until used) {
                inputIds[base + 1 + i] = toks[i]
                attentionMask[base + 1 + i] = 1L
            }
            inputIds[base + 1 + used] = activeTokenizer.sepId
            attentionMask[base + 1 + used] = 1L
        }

        val shape = longArrayOf(batchSize.toLong(), seqLen.toLong())
        var idsTensor: OnnxTensor? = null
        var maskTensor: OnnxTensor? = null
        var typeTensor: OnnxTensor? = null
        var result: OrtSession.Result? = null

        return try {
            idsTensor = OnnxTensor.createTensor(activeEnv, LongBuffer.wrap(inputIds), shape)
            maskTensor = OnnxTensor.createTensor(activeEnv, LongBuffer.wrap(attentionMask), shape)
            val feeds = HashMap<String, OnnxTensor>(3).apply {
                put("input_ids", idsTensor)
                put("attention_mask", maskTensor)
                if (tokenTypeIds != null) {
                    typeTensor = OnnxTensor.createTensor(activeEnv, LongBuffer.wrap(tokenTypeIds), shape)
                    put("token_type_ids", typeTensor!!)
                }
            }
            result = activeSession.run(feeds)
            extractPositiveProbabilities(result, batchSize)
        } catch (t: Throwable) {
            Log.w(TAG, "ONNX batch inference failed: ${t.message}", t)
            null
        } finally {
            runCatching { result?.close() }
            runCatching { idsTensor?.close() }
            runCatching { maskTensor?.close() }
            runCatching { typeTensor?.close() }
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun extractPositiveProbabilities(result: OrtSession.Result, batchSize: Int): FloatArray {
        val rawValue = result[0].value
        val probs = FloatArray(batchSize)
        when (rawValue) {
            is Array<*> -> {
                for (i in 0 until minOf(batchSize, rawValue.size)) {
                    val row = rawValue[i] as? FloatArray ?: continue
                    probs[i] = if (row.size >= 2) {
                        softmaxPositive(row[0], row[1])
                    } else if (row.size == 1) {
                        sigmoid(row[0])
                    } else {
                        0f
                    }
                }
            }
            is FloatArray -> {
                if (rawValue.size >= batchSize * 2) {
                    for (i in 0 until batchSize) {
                        probs[i] = softmaxPositive(rawValue[i * 2], rawValue[i * 2 + 1])
                    }
                } else if (rawValue.size >= batchSize) {
                    for (i in 0 until batchSize) {
                        probs[i] = sigmoid(rawValue[i])
                    }
                }
            }
        }
        return probs
    }

    private fun softmaxPositive(negLogit: Float, posLogit: Float): Float {
        val maxVal = maxOf(negLogit, posLogit)
        val e0 = exp((negLogit - maxVal).toDouble())
        val e1 = exp((posLogit - maxVal).toDouble())
        return (e1 / (e0 + e1)).toFloat()
    }

    private fun sigmoid(x: Float): Float {
        return (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()
    }

    private fun parseMetaOptions(metaText: String): Pair<Int, Boolean> {
        var resolvedMaxLen = DEFAULT_MAX_SEQ_LEN
        // BAAI/bge-small-zh-v1.5 uses BertNormalizer(lowercase=False, strip_accents=None)
        var resolvedLowerCase = false
        if (metaText.isNotBlank()) {
            runCatching {
                val obj = JSONObject(metaText)
                val ml = obj.optInt("max_length", DEFAULT_MAX_SEQ_LEN)
                if (ml in 32..512) resolvedMaxLen = ml
                if (obj.has("do_lower_case")) {
                    resolvedLowerCase = obj.optBoolean("do_lower_case", false)
                } else {
                    val backbone = obj.optString("backbone", "").lowercase()
                    resolvedLowerCase = backbone.isNotEmpty() && !backbone.contains("bge-small-zh")
                }
            }
        }
        return resolvedMaxLen to resolvedLowerCase
    }

    private fun ensureLoadedLocked(context: Context): Boolean {
        ModelStorage.ensureBuiltinInstalled(context)
        val onnx = ModelStorage.onnxFile(context)
        val vocab = ModelStorage.vocabFile(context)
        val meta = ModelStorage.metaFile(context)
        if (!onnx.isFile || !vocab.isFile || onnx.length() < 1024L || vocab.length() < 256L) {
            closeSessionLocked()
            return false
        }

        val mMod = onnx.lastModified()
        val vMod = vocab.lastModified()
        val metaMod = if (meta.isFile) meta.lastModified() else 0L
        if (session != null && tokenizer != null &&
            mMod == loadedModelLastModified &&
            vMod == loadedVocabLastModified &&
            metaMod == loadedMetaLastModified
        ) {
            return true
        }

        closeSessionLocked()
        return try {
            val metaText = if (meta.isFile) runCatching { meta.readText(Charsets.UTF_8) }.getOrDefault("") else ""
            val (parsedMaxLen, doLowerCase) = parseMetaOptions(metaText)

            val ortEnv = env ?: OrtEnvironment.getEnvironment().also { env = it }
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val ortSession = ortEnv.createSession(onnx.absolutePath, opts)
            val vocabLines = vocab.readLines(Charsets.UTF_8)
            val wp = WordPieceTokenizer(
                vocabLines = vocabLines,
                maxLength = parsedMaxLen,
                doLowerCase = doLowerCase
            )

            session = ortSession
            tokenizer = wp
            maxSeqLen = parsedMaxLen
            needsTokenTypeIds = ortSession.inputNames.contains("token_type_ids")
            loadedModelLastModified = mMod
            loadedVocabLastModified = vMod
            loadedMetaLastModified = metaMod
            Log.i(
                TAG,
                "Loaded ONNX model (${onnx.length() / 1024} KB), vocab=${vocabLines.size}, " +
                    "maxLen=$parsedMaxLen, lower=$doLowerCase, inputs=${ortSession.inputNames}"
            )
            true
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize ONNX session: ${t.message}", t)
            closeSessionLocked()
            false
        }
    }

    private fun closeSessionLocked() {
        runCatching { session?.close() }
        session = null
        tokenizer = null
        loadedModelLastModified = -1L
        loadedVocabLastModified = -1L
        loadedMetaLastModified = -1L
    }
}
