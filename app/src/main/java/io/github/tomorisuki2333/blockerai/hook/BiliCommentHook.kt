package io.github.tomorisuki2333.blockerai.hook

import android.content.Context
import android.util.Log
import io.github.libxposed.api.XposedInterface
import io.github.tomorisuki2333.blockerai.ai.RemoteAiClient
import io.github.tomorisuki2333.blockerai.core.CommentFilterEngine
import io.github.tomorisuki2333.blockerai.core.PinnedCommentRegistry
import io.github.tomorisuki2333.blockerai.core.ReplyNodeAdapter
import io.github.tomorisuki2333.blockerai.core.ReplyTreeFilter
import java.lang.reflect.InvocationTargetException
import java.lang.reflect.Method
import java.lang.reflect.Modifier
import java.lang.reflect.Proxy
import java.util.Collections
import java.util.WeakHashMap
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Hooks both Bilibili Android comment gRPC/Moss pipelines at the response layer:
 * 1. KNTR Compose pipeline: `com.bapis.bilibili.main.community.reply.v1.KReplyMoss`
 *    (`KMainListReply`, `KDetailListReply`, `KDialogListReply`, `KFoldListResp`, `KPreviewListReply`, `KHotspotPageResp`)
 * 2. Native `comment3` pipeline: `com.bapis.bilibili.main.community.reply.v1.ReplyMoss`
 *    (`MainListReply`, `DetailListReply`, `DialogListReply`, `FoldListResp`, `PreviewListReply`, `HotspotPageResp`)
 */
class BiliCommentHook(
    private val xposed: XposedInterface,
    private val filterProvider: () -> CommentFilterEngine.CompiledFilter
) {
    private val tag = "PingbiYubagu"
    private val installed = AtomicBoolean(false)
    private val pinnedRegistry = PinnedCommentRegistry()

    @Volatile
    private var aiClient: RemoteAiClient? = null

    @Volatile
    private var blockedUserCache: BlockedUserCache? = null

    @Volatile
    private var menuHook: BiliCommentMenuHook? = null

    private val wrappedKCallbacks = Collections.synchronizedSet(
        Collections.newSetFromMap(WeakHashMap<Any, Boolean>())
    )
    private val wrappedJavaCallbacks = Collections.synchronizedSet(
        Collections.newSetFromMap(WeakHashMap<Any, Boolean>())
    )

    private val kReplyAdapter = object : ReplyNodeAdapter<Any> {
        override fun idOf(node: Any): Long =
            (HostReflect.callZeroArg(node, "getId") as? Number)?.toLong() ?: 0L

        override fun oidOf(node: Any): Long =
            (HostReflect.callZeroArg(node, "getOid") as? Number)?.toLong() ?: 0L

        override fun authorMidOf(node: Any): Long = extractAuthorMid(node)

        override fun authorNameOf(node: Any): String = extractAuthorName(node)

        override fun authorLevelOf(node: Any): Int = extractAuthorLevel(node)

        override fun likeCountOf(node: Any): Long =
            (HostReflect.callZeroArg(node, "getLike") as? Number)?.toLong() ?: 0L

        override fun isSeniorOf(node: Any): Boolean = extractIsSenior(node)

        override fun messageOf(node: Any): String {
            val content = HostReflect.callZeroArg(node, "getContent") ?: return ""
            return HostReflect.callZeroArg(content, "getMessage") as? String ?: ""
        }

        @Suppress("UNCHECKED_CAST")
        override fun subRepliesOf(node: Any): List<Any> {
            return (HostReflect.callZeroArg(node, "getReplies") as? List<Any>).orEmpty()
        }

        override fun countOf(node: Any): Long =
            (HostReflect.callZeroArg(node, "getCount") as? Number)?.toLong() ?: 0L

        override fun updateSubReplies(node: Any, kept: List<Any>, newCount: Long) {
            val oldCount = countOf(node)
            val original = HostReflect.callZeroArg(node, "getReplies") as? List<*>
            if (original != null) {
                replaceKList(node, original, kept)
            }
            HostReflect.updateKReplyCount(node, oldCount, newCount)
        }
    }

    private val javaReplyAdapter = object : ReplyNodeAdapter<Any> {
        override fun idOf(node: Any): Long =
            (HostReflect.callZeroArg(node, "getId") as? Number)?.toLong() ?: 0L

        override fun oidOf(node: Any): Long =
            (HostReflect.callZeroArg(node, "getOid") as? Number)?.toLong() ?: 0L

        override fun authorMidOf(node: Any): Long = extractAuthorMid(node)

        override fun authorNameOf(node: Any): String = extractAuthorName(node)

        override fun authorLevelOf(node: Any): Int = extractAuthorLevel(node)

        override fun likeCountOf(node: Any): Long =
            (HostReflect.callZeroArg(node, "getLike") as? Number)?.toLong() ?: 0L

        override fun isSeniorOf(node: Any): Boolean = extractIsSenior(node)

        override fun messageOf(node: Any): String {
            val content = HostReflect.callZeroArg(node, "getContent") ?: return ""
            return HostReflect.callZeroArg(content, "getMessage") as? String ?: ""
        }

        @Suppress("UNCHECKED_CAST")
        override fun subRepliesOf(node: Any): List<Any> {
            return (HostReflect.callZeroArg(node, "getRepliesList") as? List<Any>).orEmpty()
        }

        override fun countOf(node: Any): Long =
            (HostReflect.callZeroArg(node, "getCount") as? Number)?.toLong() ?: 0L

        override fun updateSubReplies(node: Any, kept: List<Any>, newCount: Long) {
            replaceJavaRepliesList(node, kept)
            HostReflect.callOneArg(node, "setCount", Long::class.javaPrimitiveType!!, newCount)
        }
    }

    fun install(classLoader: ClassLoader, hostContext: Context? = null) {
        val appCtx = hostContext?.applicationContext ?: hostContext
        if (appCtx != null && aiClient == null) {
            val client = RemoteAiClient(appCtx, isHostProcess = true)
            aiClient = client
            blockedUserCache = BlockedUserCache(appCtx, client)
            // Pre-warm the :ai_engine process and ONNX session in the background (non-blocking, once).
            runCatching {
                val compiled = filterProvider()
                if (compiled.config.enabled && compiled.config.aiEnabled) {
                    client.warmupAsync()
                }
            }
        }
        if (!installed.compareAndSet(false, true)) return
        val kCount = installKntrPipeline(classLoader)
        val jCount = installNativePipeline(classLoader)
        val cache = blockedUserCache
        if (appCtx != null && cache != null) {
            menuHook = BiliCommentMenuHook(
                xposed = xposed,
                hostAppContext = appCtx,
                blockedUserCache = cache,
                isEnabledProvider = { filterProvider().config.enabled },
                isDebugProvider = { filterProvider().config.debugLog }
            ).also { it.install(classLoader) }
        }
        xposed.log(
            Log.INFO,
            tag,
            "Installed comment hooks v2.4: KReplyMoss=$kCount methods, ReplyMoss=$jCount methods"
        )
    }

    private fun installKntrPipeline(classLoader: ClassLoader): Int {
        val kReplyMoss = HostReflect.findClassOrNull(classLoader, CLASS_K_REPLY_MOSS) ?: return 0
        var hooked = 0
        for (method in kReplyMoss.declaredMethods) {
            if (Modifier.isAbstract(method.modifiers)) continue
            if (method.name !in TARGET_ASYNC_METHODS) continue
            val cbIdx = findOnNextCallbackParamIndex(method)
            if (cbIdx < 0) continue
            val cbIface = method.parameterTypes[cbIdx]
            runCatching {
                xposed.hook(method)
                    .setExceptionMode(XposedInterface.ExceptionMode.PROTECTIVE)
                    .intercept { chain ->
                        val origCb = chain.getArg(cbIdx)
                        if (origCb == null || wrappedKCallbacks.contains(origCb)) {
                            return@intercept chain.proceed()
                        }
                        val proxy = Proxy.newProxyInstance(
                            cbIface.classLoader,
                            arrayOf(cbIface)
                        ) { proxyObj, m, args ->
                            when (m.name) {
                                "equals" -> return@newProxyInstance (proxyObj === args?.getOrNull(0))
                                "hashCode" -> return@newProxyInstance System.identityHashCode(proxyObj)
                                "toString" -> return@newProxyInstance "YubaguKCallbackProxy($origCb)"
                            }
                            if (m.name == "onNext" && args != null && args.size == 1 && args[0] != null) {
                                runCatching {
                                    filterKntrResponse(args[0])
                                }.onFailure { err ->
                                    xposed.log(Log.WARN, tag, "KNTR filter error: ${err.message}", err)
                                }
                            }
                            invokeUnwrapped(m, origCb, args)
                        }
                        wrappedKCallbacks.add(proxy)
                        val newArgs = chain.args.toTypedArray()
                        newArgs[cbIdx] = proxy
                        chain.proceed(newArgs)
                    }
                hooked++
            }.onFailure { err ->
                xposed.log(Log.WARN, tag, "Failed hooking KReplyMoss.${method.name}: ${err.message}")
            }
        }
        return hooked
    }

    private fun installNativePipeline(classLoader: ClassLoader): Int {
        val replyMoss = HostReflect.findClassOrNull(classLoader, CLASS_JAVA_REPLY_MOSS) ?: return 0
        var hooked = 0
        for (method in replyMoss.declaredMethods) {
            if (Modifier.isAbstract(method.modifiers)) continue

            if (method.name in TARGET_ASYNC_METHODS) {
                val cbIdx = findOnNextCallbackParamIndex(method)
                if (cbIdx >= 0) {
                    val cbIface = method.parameterTypes[cbIdx]
                    runCatching {
                        xposed.hook(method)
                            .setExceptionMode(XposedInterface.ExceptionMode.PROTECTIVE)
                            .intercept { chain ->
                                val origCb = chain.getArg(cbIdx)
                                if (origCb == null || wrappedJavaCallbacks.contains(origCb)) {
                                    return@intercept chain.proceed()
                                }
                                val proxy = Proxy.newProxyInstance(
                                    cbIface.classLoader,
                                    arrayOf(cbIface)
                                ) { proxyObj, m, args ->
                                    when (m.name) {
                                        "equals" -> return@newProxyInstance (proxyObj === args?.getOrNull(0))
                                        "hashCode" -> return@newProxyInstance System.identityHashCode(proxyObj)
                                        "toString" -> return@newProxyInstance "YubaguJavaCallbackProxy($origCb)"
                                    }
                                    if (m.name == "onNext" && args != null && args.size == 1 && args[0] != null) {
                                        runCatching {
                                            filterJavaResponse(args[0])
                                        }.onFailure { err ->
                                            xposed.log(Log.WARN, tag, "Native async filter error: ${err.message}", err)
                                        }
                                    }
                                    invokeUnwrapped(m, origCb, args)
                                }
                                wrappedJavaCallbacks.add(proxy)
                                val newArgs = chain.args.toTypedArray()
                                newArgs[cbIdx] = proxy
                                chain.proceed(newArgs)
                            }
                        hooked++
                    }.onFailure { err ->
                        xposed.log(Log.WARN, tag, "Failed hooking async ReplyMoss.${method.name}: ${err.message}")
                    }
                    continue
                }
            }

            if (method.name in TARGET_SYNC_METHODS &&
                method.parameterCount == 1 &&
                method.returnType != Void.TYPE
            ) {
                runCatching {
                    xposed.hook(method)
                        .setExceptionMode(XposedInterface.ExceptionMode.PROTECTIVE)
                        .intercept { chain ->
                            val result = chain.proceed()
                            if (result != null) {
                                runCatching {
                                    filterJavaResponse(result)
                                }.onFailure { err ->
                                    xposed.log(Log.WARN, tag, "Native sync filter error: ${err.message}", err)
                                }
                            }
                            result
                        }
                    hooked++
                }.onFailure { err ->
                    xposed.log(Log.WARN, tag, "Failed hooking sync ReplyMoss.${method.name}: ${err.message}")
                }
            }
        }
        return hooked
    }

    @Suppress("UNCHECKED_CAST")
    private fun filterKntrResponse(response: Any) {
        val compiled = filterProvider()
        if (!compiled.config.enabled) return
        val scorer = if (compiled.config.aiEnabled) aiClient else null
        val blockedUids = blockedUserCache?.snapshot().orEmpty()

        when (response.javaClass.simpleName) {
            "KMainListReply" -> {
                val roots = HostReflect.callZeroArg(response, "getReplies") as? List<Any> ?: return
                val pinned = collectKPinnedRpids(response)
                val oidHint = roots.firstOrNull()?.let { kReplyAdapter.oidOf(it) }
                    ?: extractOidFromKPinned(response)
                val res = ReplyTreeFilter.filterMainReplies(
                    roots = roots,
                    pinnedRpidsInBatch = pinned,
                    oidHint = oidHint,
                    compiled = compiled,
                    pinnedRegistry = pinnedRegistry,
                    adapter = kReplyAdapter,
                    aiScorer = scorer,
                    blockedUids = blockedUids
                )
                if (res.changed) {
                    replaceKList(response, roots, res.kept)
                    logFilterStats("KMainListReply", compiled.config.debugLog, res.stats)
                }
            }

            "KDetailListReply" -> {
                val root = HostReflect.callZeroArg(response, "getRoot") ?: return
                val subs = HostReflect.callZeroArg(root, "getReplies") as? List<Any> ?: return
                val res = ReplyTreeFilter.filterSubReplies(subs, compiled, kReplyAdapter, scorer, blockedUids)
                if (res.changed) {
                    val oldCount = kReplyAdapter.countOf(root)
                    replaceKList(root, subs, res.kept)
                    HostReflect.updateKReplyCount(root, oldCount, maxOf(0L, oldCount - res.stats.removedSubs))
                    logFilterStats("KDetailListReply", compiled.config.debugLog, res.stats)
                }
            }

            "KPreviewListReply", "KHotspotPageResp" -> {
                val roots = HostReflect.callZeroArg(response, "getReplies") as? List<Any> ?: return
                val oidHint = roots.firstOrNull()?.let { kReplyAdapter.oidOf(it) } ?: 0L
                val res = ReplyTreeFilter.filterMainReplies(
                    roots = roots,
                    pinnedRpidsInBatch = emptyList(),
                    oidHint = oidHint,
                    compiled = compiled,
                    pinnedRegistry = pinnedRegistry,
                    adapter = kReplyAdapter,
                    aiScorer = scorer,
                    blockedUids = blockedUids
                )
                if (res.changed) {
                    replaceKList(response, roots, res.kept)
                    logFilterStats(response.javaClass.simpleName, compiled.config.debugLog, res.stats)
                }
            }

            "KDialogListReply", "KFoldListResp" -> {
                val replies = HostReflect.callZeroArg(response, "getReplies") as? List<Any> ?: return
                val res = ReplyTreeFilter.filterSubReplies(replies, compiled, kReplyAdapter, scorer, blockedUids)
                if (res.changed) {
                    replaceKList(response, replies, res.kept)
                    logFilterStats(response.javaClass.simpleName, compiled.config.debugLog, res.stats)
                }
            }
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun filterJavaResponse(response: Any) {
        val compiled = filterProvider()
        if (!compiled.config.enabled) return
        val scorer = if (compiled.config.aiEnabled) aiClient else null
        val blockedUids = blockedUserCache?.snapshot().orEmpty()

        when (response.javaClass.simpleName) {
            "MainListReply" -> {
                val roots = HostReflect.callZeroArg(response, "getRepliesList") as? List<Any> ?: return
                val pinned = collectJavaPinnedRpids(response)
                val oidHint = roots.firstOrNull()?.let { javaReplyAdapter.oidOf(it) }
                    ?: extractOidFromJavaPinned(response)
                val res = ReplyTreeFilter.filterMainReplies(
                    roots = roots,
                    pinnedRpidsInBatch = pinned,
                    oidHint = oidHint,
                    compiled = compiled,
                    pinnedRegistry = pinnedRegistry,
                    adapter = javaReplyAdapter,
                    aiScorer = scorer,
                    blockedUids = blockedUids
                )
                if (res.changed) {
                    replaceJavaRepliesList(response, res.kept)
                    logFilterStats("MainListReply", compiled.config.debugLog, res.stats)
                }
            }

            "DetailListReply" -> {
                val root = HostReflect.callZeroArg(response, "getRoot") ?: return
                val subs = HostReflect.callZeroArg(root, "getRepliesList") as? List<Any> ?: return
                val res = ReplyTreeFilter.filterSubReplies(subs, compiled, javaReplyAdapter, scorer, blockedUids)
                if (res.changed) {
                    val oldCount = javaReplyAdapter.countOf(root)
                    replaceJavaRepliesList(root, res.kept)
                    HostReflect.callOneArg(
                        root,
                        "setCount",
                        Long::class.javaPrimitiveType!!,
                        maxOf(0L, oldCount - res.stats.removedSubs)
                    )
                    logFilterStats("DetailListReply", compiled.config.debugLog, res.stats)
                }
            }

            "PreviewListReply", "HotspotPageResp" -> {
                val roots = HostReflect.callZeroArg(response, "getRepliesList") as? List<Any> ?: return
                val oidHint = roots.firstOrNull()?.let { javaReplyAdapter.oidOf(it) } ?: 0L
                val res = ReplyTreeFilter.filterMainReplies(
                    roots = roots,
                    pinnedRpidsInBatch = emptyList(),
                    oidHint = oidHint,
                    compiled = compiled,
                    pinnedRegistry = pinnedRegistry,
                    adapter = javaReplyAdapter,
                    aiScorer = scorer,
                    blockedUids = blockedUids
                )
                if (res.changed) {
                    replaceJavaRepliesList(response, res.kept)
                    logFilterStats(response.javaClass.simpleName, compiled.config.debugLog, res.stats)
                }
            }

            "DialogListReply", "FoldListResp" -> {
                val replies = HostReflect.callZeroArg(response, "getRepliesList") as? List<Any> ?: return
                val res = ReplyTreeFilter.filterSubReplies(replies, compiled, javaReplyAdapter, scorer, blockedUids)
                if (res.changed) {
                    replaceJavaRepliesList(response, res.kept)
                    logFilterStats(response.javaClass.simpleName, compiled.config.debugLog, res.stats)
                }
            }
        }
    }

    private fun extractAuthorMid(replyNode: Any): Long {
        val direct = (HostReflect.callZeroArg(replyNode, "getMid") as? Number)?.toLong() ?: 0L
        if (direct > 0L) return direct
        val memberV2 = HostReflect.callZeroArg(replyNode, "getMemberV2")
        if (memberV2 != null) {
            val basic = HostReflect.callZeroArg(memberV2, "getBasic")
            val midV2 = (HostReflect.callZeroArg(basic, "getMid") as? Number)?.toLong() ?: 0L
            if (midV2 > 0L) return midV2
        }
        val member = HostReflect.callZeroArg(replyNode, "getMember")
        return (HostReflect.callZeroArg(member, "getMid") as? Number)?.toLong() ?: 0L
    }

    private fun extractAuthorName(replyNode: Any): String {
        val memberV2 = HostReflect.callZeroArg(replyNode, "getMemberV2")
        if (memberV2 != null) {
            val basic = HostReflect.callZeroArg(memberV2, "getBasic")
            val nameV2 = HostReflect.callZeroArg(basic, "getName") as? String
            if (!nameV2.isNullOrEmpty()) return nameV2
        }
        val member = HostReflect.callZeroArg(replyNode, "getMember")
        return HostReflect.callZeroArg(member, "getName") as? String ?: ""
    }

    private fun extractAuthorLevel(replyNode: Any): Int {
        val memberV2 = HostReflect.callZeroArg(replyNode, "getMemberV2")
        if (memberV2 != null) {
            val basic = HostReflect.callZeroArg(memberV2, "getBasic")
            val lvl = (HostReflect.callZeroArg(basic, "getLevel") as? Number)?.toInt()
            if (lvl != null && lvl >= 0) return lvl
        }
        val member = HostReflect.callZeroArg(replyNode, "getMember")
        return (HostReflect.callZeroArg(member, "getLevel") as? Number)?.toInt() ?: -1
    }

    private fun extractIsSenior(replyNode: Any): Boolean {
        val memberV2 = HostReflect.callZeroArg(replyNode, "getMemberV2")
        if (memberV2 != null) {
            val senior = HostReflect.callZeroArg(memberV2, "getSenior")
            val s = (HostReflect.callZeroArg(senior, "getIsSeniorMember") as? Number)?.toInt()
            if (s != null && s > 0) return true
        }
        val member = HostReflect.callZeroArg(replyNode, "getMember")
        val oldSenior = (HostReflect.callZeroArg(member, "getIsSeniorMember") as? Number)?.toInt()
        return oldSenior != null && oldSenior > 0
    }

    private fun collectKPinnedRpids(kMainListReply: Any): List<Long> {
        val out = ArrayList<Long>(4)
        (HostReflect.callZeroArg(kMainListReply, "getTopReplies") as? List<*>)?.forEach { item ->
            val id = item?.let { kReplyAdapter.idOf(it) } ?: 0L
            if (id > 0L) out.add(id)
        }
        for (getter in TOP_SINGLE_GETTERS) {
            val top = HostReflect.callZeroArg(kMainListReply, getter) ?: continue
            val id = kReplyAdapter.idOf(top)
            if (id > 0L) out.add(id)
        }
        return out
    }

    private fun extractOidFromKPinned(kMainListReply: Any): Long {
        (HostReflect.callZeroArg(kMainListReply, "getTopReplies") as? List<*>)?.firstOrNull()?.let {
            val oid = kReplyAdapter.oidOf(it)
            if (oid > 0L) return oid
        }
        for (getter in TOP_SINGLE_GETTERS) {
            val top = HostReflect.callZeroArg(kMainListReply, getter) ?: continue
            val oid = kReplyAdapter.oidOf(top)
            if (oid > 0L) return oid
        }
        return 0L
    }

    private fun collectJavaPinnedRpids(mainListReply: Any): List<Long> {
        val out = ArrayList<Long>(4)
        (HostReflect.callZeroArg(mainListReply, "getTopRepliesList") as? List<*>)?.forEach { item ->
            val id = item?.let { javaReplyAdapter.idOf(it) } ?: 0L
            if (id > 0L) out.add(id)
        }
        for (getter in TOP_SINGLE_GETTERS) {
            val top = HostReflect.callZeroArg(mainListReply, getter) ?: continue
            val id = javaReplyAdapter.idOf(top)
            if (id > 0L) out.add(id)
        }
        return out
    }

    private fun extractOidFromJavaPinned(mainListReply: Any): Long {
        (HostReflect.callZeroArg(mainListReply, "getTopRepliesList") as? List<*>)?.firstOrNull()?.let {
            val oid = javaReplyAdapter.oidOf(it)
            if (oid > 0L) return oid
        }
        for (getter in TOP_SINGLE_GETTERS) {
            val top = HostReflect.callZeroArg(mainListReply, getter) ?: continue
            val oid = javaReplyAdapter.oidOf(top)
            if (oid > 0L) return oid
        }
        return 0L
    }

    @Suppress("UNCHECKED_CAST")
    private fun replaceKList(container: Any, originalList: List<*>, kept: List<Any>) {
        if (originalList === kept) return
        if (originalList is MutableList<*>) {
            val copy = ArrayList(kept)
            val mutated = runCatching {
                val mutable = originalList as MutableList<Any>
                mutable.clear()
                mutable.addAll(copy)
            }.isSuccess
            if (mutated) return
        }
        val backingField = HostReflect.findBackingListField(container, originalList) ?: return
        runCatching {
            backingField.set(container, ArrayList(kept))
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun replaceJavaRepliesList(container: Any, kept: List<Any>) {
        HostReflect.callZeroArg(container, "ensureRepliesIsMutable")
        val list = HostReflect.callZeroArg(container, "getRepliesList")
        if (list === kept) return
        val copy = ArrayList(kept)
        if (list is MutableList<*>) {
            val ok = runCatching {
                val mutable = list as MutableList<Any>
                mutable.clear()
                mutable.addAll(copy)
            }.isSuccess
            if (ok) return
        }
        HostReflect.callZeroArg(container, "clearReplies")
        HostReflect.callOneArg(container, "addAllReplies", Iterable::class.java, copy)
    }

    private fun findOnNextCallbackParamIndex(method: Method): Int {
        return method.parameterTypes.indexOfFirst { paramType ->
            paramType.isInterface && paramType.methods.any { m -> m.name == "onNext" }
        }
    }

    private fun invokeUnwrapped(method: Method, target: Any, args: Array<Any?>?): Any? {
        return try {
            method.invoke(target, *(args ?: emptyArray()))
        } catch (e: InvocationTargetException) {
            throw e.targetException ?: e
        }
    }

    private fun logFilterStats(
        source: String,
        debug: Boolean,
        stats: io.github.tomorisuki2333.blockerai.core.FilterStats
    ) {
        if (!debug) return
        xposed.log(
            Log.INFO,
            tag,
            "[$source] blocked roots=${stats.removedRoots}, subs=${stats.removedSubs}, aiEval=${stats.aiEvaluated}, aiBlocked=${stats.aiBlocked}"
        )
    }

    companion object {
        private const val CLASS_K_REPLY_MOSS = "com.bapis.bilibili.main.community.reply.v1.KReplyMoss"
        private const val CLASS_JAVA_REPLY_MOSS = "com.bapis.bilibili.main.community.reply.v1.ReplyMoss"

        private val TARGET_ASYNC_METHODS = setOf(
            "mainList", "detailList", "dialogList", "foldList", "previewList", "hotspotPage"
        )
        private val TARGET_SYNC_METHODS = setOf(
            "executeMainList", "mainList",
            "executeDetailList", "detailList",
            "executeDialogList", "dialogList",
            "executeFoldList", "foldList",
            "executePreviewList", "previewList",
            "executeHotspotPage", "hotspotPage"
        )
        private val TOP_SINGLE_GETTERS = arrayOf("getUpTop", "getAdminTop", "getVoteTop")
    }
}
