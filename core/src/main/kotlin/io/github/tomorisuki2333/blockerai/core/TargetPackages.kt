package io.github.tomorisuki2333.blockerai.core

/**
 * Shared Bilibili target package list kept free of any `libxposed` dependency so both the companion
 * UI process and isolated `:ai_engine` process can reference it without triggering class loading of
 * `XposedEntry` (whose `compileOnly` superclass `XposedModule` only exists in hooked host processes).
 */
object TargetPackages {
    val ALL: Set<String> = setOf(
        "tv.danmaku.bili",
        "com.bilibili.app.in",
        "com.bilibili.app.blue",
        "tv.danmaku.bilibilihd"
    )
}
