package io.github.tomorisuki2333.blockerai

import android.app.Application
import android.app.Instrumentation
import android.content.SharedPreferences
import android.util.Log
import io.github.libxposed.api.XposedInterface
import io.github.libxposed.api.XposedModule
import io.github.libxposed.api.XposedModuleInterface
import io.github.tomorisuki2333.blockerai.config.PrefsStore
import io.github.tomorisuki2333.blockerai.core.CommentFilterEngine
import io.github.tomorisuki2333.blockerai.core.TargetPackages
import io.github.tomorisuki2333.blockerai.hook.BiliCommentHook
import io.github.tomorisuki2333.blockerai.hook.HostReflect
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Xposed API 102 module entry point for 「屏蔽鱼八股」.
 */
class XposedEntry : XposedModule() {

    private val tag = "PingbiYubagu"
    private val hooked = AtomicBoolean(false)

    @Volatile
    private var processName: String = ""

    @Volatile
    private var remotePrefs: SharedPreferences? = null

    @Volatile
    private var compiledFilter: CommentFilterEngine.CompiledFilter =
        CommentFilterEngine.compile(PrefsStore.read(null))

    private val prefChangeListener = SharedPreferences.OnSharedPreferenceChangeListener { prefs, _ ->
        compiledFilter = CommentFilterEngine.compile(PrefsStore.read(prefs))
    }

    override fun onModuleLoaded(param: XposedModuleInterface.ModuleLoadedParam) {
        processName = param.processName
        log(
            Log.INFO,
            tag,
            "Loaded in ${param.processName} (API ${apiVersion}, $frameworkName $frameworkVersion)"
        )
    }

    override fun onHotReloading(param: XposedModuleInterface.HotReloadingParam): Boolean {
        return false
    }

    override fun onPackageReady(param: XposedModuleInterface.PackageReadyParam) {
        if (!param.isFirstPackage) return
        val pkg = param.packageName
        if (pkg !in TARGET_PACKAGES &&
            HostReflect.findClassOrNull(param.classLoader, "tv.danmaku.bili.MainActivityV2") == null
        ) {
            return
        }
        // Only hook main UI process; skip :web / :push / :download subprocesses.
        if (processName.isNotEmpty() && processName != pkg && processName.contains(":")) {
            return
        }

        remotePrefs = try {
            getRemotePreferences(PrefsStore.PREF_GROUP).also { prefs ->
                compiledFilter = CommentFilterEngine.compile(PrefsStore.read(prefs))
                prefs.registerOnSharedPreferenceChangeListener(prefChangeListener)
            }
        } catch (t: Throwable) {
            log(Log.WARN, tag, "RemotePreferences unavailable, using defaults: ${t.message}")
            null
        }

        if (!hooked.compareAndSet(false, true)) return

        val commentHook = BiliCommentHook(this) { compiledFilter }
        val callOnCreate = HostReflect.findMethodExact(
            Instrumentation::class.java,
            "callApplicationOnCreate",
            Application::class.java
        )
        if (callOnCreate == null) {
            commentHook.install(param.classLoader)
            return
        }

        var handle: XposedInterface.HookHandle? = null
        handle = hook(callOnCreate)
            .setExceptionMode(XposedInterface.ExceptionMode.PROTECTIVE)
            .intercept { chain ->
                val result = chain.proceed()
                val app = chain.getArg(0) as? Application
                if (app != null && app.packageName == pkg) {
                    handle?.unhook()
                    handle = null
                    commentHook.install(app.classLoader ?: param.classLoader, app)
                }
                result
            }
    }

    companion object {
        val TARGET_PACKAGES: Set<String> = TargetPackages.ALL
    }
}
