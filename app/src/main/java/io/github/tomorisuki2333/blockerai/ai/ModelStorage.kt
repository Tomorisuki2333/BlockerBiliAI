package io.github.tomorisuki2333.blockerai.ai

import android.content.Context
import android.os.Process
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.io.RandomAccessFile
import java.util.Locale
import java.util.zip.ZipInputStream

enum class ModelSource(val label: String) {
    NONE("未安装"),
    BUILTIN("内置实测模型"),
    CUSTOM("自定义导入模型")
}

data class ModelStatus(
    val installed: Boolean,
    val hasOnnx: Boolean,
    val hasVocab: Boolean,
    val modelSizeBytes: Long,
    val metaText: String,
    val source: ModelSource = ModelSource.NONE
)

object ModelStorage {
    private const val DIR_NAME = "ai_model"
    const val BUILTIN_ASSET_NAME = "builtin_yubagu_onnx_v4.zip"
    private const val BUILTIN_VERSION_TAG = "yubagu_onnx_v4_minirbt_20261219"

    const val FILE_ONNX = "model_int8.onnx"
    const val FILE_VOCAB = "vocab.txt"
    const val FILE_META = "meta.json"
    private const val FILE_SOURCE = ".source"
    private const val FILE_BUILTIN_VER = ".builtin_ver"

    private val unpackLock = Any()

    fun modelDir(context: Context): File = File(context.filesDir, DIR_NAME).apply { mkdirs() }
    fun onnxFile(context: Context): File = File(modelDir(context), FILE_ONNX)
    fun vocabFile(context: Context): File = File(modelDir(context), FILE_VOCAB)
    fun metaFile(context: Context): File = File(modelDir(context), FILE_META)
    private fun sourceFile(context: Context): File = File(modelDir(context), FILE_SOURCE)
    private fun builtinVerFile(context: Context): File = File(modelDir(context), FILE_BUILTIN_VER)

    fun hasBuiltinAsset(context: Context): Boolean {
        return runCatching {
            context.assets.open(BUILTIN_ASSET_NAME).use { true }
        }.getOrDefault(false)
    }

    private fun <T> withCrossProcessLock(context: Context, block: () -> T): T {
        synchronized(unpackLock) {
            val lockFile = File(modelDir(context), ".unpack.lock")
            return RandomAccessFile(lockFile, "rw").use { raf ->
                val lock = raf.channel.lock()
                try {
                    block()
                } finally {
                    runCatching { lock.release() }
                }
            }
        }
    }

    /**
     * Automatically extracts the bundled trained `minirbt-h256` INT8 ONNX model (`builtin_yubagu_onnx_v4.zip`)
     * from APK assets on first launch or after an APK upgrade with a newer built-in model, without overwriting
     * pre-existing custom models.
     */
    fun ensureBuiltinInstalled(context: Context): Boolean {
        return withCrossProcessLock(context) {
            val currentSource = readSource(context)
            val onnx = onnxFile(context)
            val vocab = vocabFile(context)
            val filesOk = onnx.isFile && onnx.length() > 1024L && vocab.isFile && vocab.length() > 256L

            // Respect user's custom imported model
            if (currentSource == ModelSource.CUSTOM && filesOk) {
                return@withCrossProcessLock true
            }
            // Already unpacked this exact built-in version
            val installedVer = runCatching { builtinVerFile(context).readText().trim() }.getOrDefault("")
            if (currentSource == ModelSource.BUILTIN && filesOk && installedVer == BUILTIN_VERSION_TAG) {
                return@withCrossProcessLock true
            }
            if (!hasBuiltinAsset(context)) {
                return@withCrossProcessLock filesOk
            }
            runCatching {
                extractZipStream(context, context.assets.open(BUILTIN_ASSET_NAME))
                sourceFile(context).writeText("builtin")
                builtinVerFile(context).writeText(BUILTIN_VERSION_TAG)
                true
            }.getOrDefault(filesOk)
        }
    }

    fun status(context: Context): ModelStatus {
        val onnx = onnxFile(context)
        val vocab = vocabFile(context)
        val meta = metaFile(context)
        val hasOnnx = onnx.isFile && onnx.length() > 1024L
        val hasVocab = vocab.isFile && vocab.length() > 256L
        val metaText = if (meta.isFile) runCatching { meta.readText().trim() }.getOrDefault("") else ""
        val installed = hasOnnx && hasVocab
        val src = if (!installed) ModelSource.NONE else readSource(context).takeIf { it != ModelSource.NONE } ?: ModelSource.CUSTOM
        return ModelStatus(
            installed = installed,
            hasOnnx = hasOnnx,
            hasVocab = hasVocab,
            modelSizeBytes = if (hasOnnx) onnx.length() else 0L,
            metaText = metaText,
            source = src
        )
    }

    private fun extractZipStream(context: Context, rawStream: InputStream): Pair<Boolean, Boolean> {
        val dir = modelDir(context)
        var importedOnnx = false
        var importedVocab = false
        ZipInputStream(rawStream).use { zis ->
            while (true) {
                val entry = zis.nextEntry ?: break
                if (entry.isDirectory) {
                    zis.closeEntry()
                    continue
                }
                val base = File(entry.name).name.lowercase()
                val target = when {
                    base.endsWith(".onnx") -> {
                        importedOnnx = true
                        File(dir, FILE_ONNX)
                    }
                    base == "vocab.txt" -> {
                        importedVocab = true
                        File(dir, FILE_VOCAB)
                    }
                    base == "meta.json" -> File(dir, FILE_META)
                    else -> null
                }
                if (target != null) {
                    val tmp = File(dir, "${target.name}.${Process.myPid()}.tmp")
                    FileOutputStream(tmp).use { out -> zis.copyTo(out) }
                    if (target.exists()) target.delete()
                    tmp.renameTo(target)
                }
                zis.closeEntry()
            }
        }
        return importedOnnx to importedVocab
    }

    private fun readSource(context: Context): ModelSource {
        val f = sourceFile(context)
        if (!f.isFile) return ModelSource.NONE
        return when (runCatching { f.readText().trim().lowercase() }.getOrDefault("")) {
            "builtin" -> ModelSource.BUILTIN
            "custom" -> ModelSource.CUSTOM
            else -> ModelSource.NONE
        }
    }

    fun formatMetaSummary(metaText: String): String {
        if (metaText.isBlank()) return ""
        return runCatching {
            val obj = JSONObject(metaText)
            val name = obj.optString("name", "yubagu-onnx")
            val f1 = obj.optDouble("val_f1", -1.0)
            val acc = obj.optDouble("val_acc", -1.0)
            val hn = obj.optString("hard_neg_fp", "")
            buildString {
                append(name)
                if (f1 > 0) append(String.format(Locale.US, " · Val F1 %.1f%%", f1 * 100.0))
                if (acc > 0) append(String.format(Locale.US, " · Acc %.1f%%", acc * 100.0))
                if (hn.isNotEmpty()) append(" · 硬负例误杀 $hn")
            }
        }.getOrDefault(metaText.take(120))
    }

    fun formatCompactStatusText(st: ModelStatus): String {
        if (!st.installed) return "未就绪"
        val mb = st.modelSizeBytes / (1024.0 * 1024.0)
        return runCatching {
            val obj = JSONObject(st.metaText)
            val ver = obj.optString("version", "")
            val f1 = obj.optDouble("val_f1", -1.0).takeIf { it > 0 } ?: obj.optDouble("val_all_f1", -1.0)
            val hn = obj.optString("hard_neg_fp", "")
            buildString {
                if (ver.isNotEmpty()) append("v$ver · ")
                append(String.format(Locale.US, "INT8 %.1f MB", mb))
                if (f1 > 0) append(String.format(Locale.US, " · F1 %.1f%%", f1 * 100.0))
                if (hn.isNotEmpty()) append(" · 误杀 $hn")
            }
        }.getOrDefault(String.format(Locale.US, "INT8 %.1f MB", mb))
    }

    fun formatStatusText(st: ModelStatus): String {
        if (!st.installed) {
            val missing = buildList {
                if (!st.hasOnnx) add("model_int8.onnx")
                if (!st.hasVocab) add("vocab.txt")
            }.joinToString("、")
            return "模型状态：未就绪（缺少 $missing）。"
        }
        val mb = st.modelSizeBytes / (1024.0 * 1024.0)
        val summary = formatMetaSummary(st.metaText)
        val srcTag = when (st.source) {
            ModelSource.BUILTIN -> "内置实测模型已就绪"
            ModelSource.CUSTOM -> "自定义模型已就绪"
            ModelSource.NONE -> "本地模型已就绪"
        }
        val header = String.format(Locale.US, "%s（INT8 ONNX %.1f MB + vocab.txt）", srcTag, mb)
        return if (summary.isNotEmpty()) "$header\n$summary" else header
    }
}
