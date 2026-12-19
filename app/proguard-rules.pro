-keep,allowoptimization,allowobfuscation public class * extends io.github.libxposed.api.XposedModule {
    public <init>();
}
-keep class io.github.tomorisuki2333.blockerai.XposedEntry { *; }
-keep class io.github.tomorisuki2333.blockerai.ai.AiInferenceProvider { *; }
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
-adaptresourcefilecontents META-INF/xposed/java_init.list
-dontwarn io.github.libxposed.api.**
-dontwarn io.github.libxposed.annotation.**
