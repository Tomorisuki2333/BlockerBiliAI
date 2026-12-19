package io.github.tomorisuki2333.blockerai.ai

import org.junit.Assert.assertTrue
import org.junit.Test

class ModelStatusFormatTest {

    @Test
    fun formatStatusTextDoesNotCrashWhenMetaContainsPercentages() {
        // Exact meta.json embedded inside yubagu_onnx_v1.zip
        val realMeta = """
            {
              "name": "yubagu-bge-small-zh-int8",
              "version": "1.0",
              "backbone": "BAAI/bge-small-zh-v1.5",
              "quantization": "INT8 dynamic (MatMul/Gemm)",
              "max_length": 192,
              "val_f1": 0.9377,
              "val_acc": 0.9409,
              "hard_neg_fp": "1/74",
              "built_at": "2026-12-18 23:01"
            }
        """.trimIndent()

        val status = ModelStatus(
            installed = true,
            hasOnnx = true,
            hasVocab = true,
            modelSizeBytes = 57443389L,
            metaText = realMeta,
            source = ModelSource.BUILTIN
        )
        val rendered = ModelStorage.formatStatusText(status)
        assertTrue(rendered.contains("内置实测模型已就绪"))
        assertTrue(rendered.contains("54.8 MB"))
        // Even on JVM without org.json implementation (Android stub returns null/default in unit tests),
        // fallback or JSON summary must never throw UnknownFormatConversionException!
        assertTrue(rendered.contains("yubagu-bge-small-zh-int8"))
    }

    @Test
    fun formatStatusTextHandlesRawPercentSignsInFallbackMeta() {
        val status = ModelStatus(
            installed = true,
            hasOnnx = true,
            hasVocab = true,
            modelSizeBytes = 24 * 1024 * 1024L,
            metaText = "Val F1 93.8% · Acc 94.1% · %s %d",
            source = ModelSource.CUSTOM
        )
        val rendered = ModelStorage.formatStatusText(status)
        assertTrue(rendered.contains("自定义模型已就绪"))
        assertTrue(rendered.contains("93.8%"))
    }
}
