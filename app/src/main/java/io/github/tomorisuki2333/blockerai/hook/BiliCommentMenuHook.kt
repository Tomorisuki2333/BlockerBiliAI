package io.github.tomorisuki2333.blockerai.hook

import android.content.Context
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.os.Handler
import android.os.Looper
import android.text.TextUtils
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import io.github.libxposed.api.XposedInterface
import java.lang.reflect.Modifier
import java.lang.reflect.Proxy
import java.util.ArrayDeque
import java.util.IdentityHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

internal data class TargetCommentInfo(
    val mid: Long,
    val authorName: String,
    val message: String,
    val rpid: Long = 0L,
    val pageType: Any? = null,
    val dispatcher: Any? = null
)

/**
 * Pure-reflection extractors for Bilibili's comment three-dot menu models (both native `comment3`
 * and KNTR Compose). Kept free of Android framework calls so they can be unit-tested on JVM.
 */
internal object CommentMenuExtractor {

    private const val CLASS_COMMENT_ITEM = "com.bilibili.app.comment3.data.model.CommentItem"
    private const val CLASS_PAGE_TYPE = "com.bilibili.app.comment3.ui.view.d"
    private const val CLASS_REMOVE_REDUCER =
        "com.bilibili.app.comment3.reducer.MainListReducer\$handleRemoveCommentItem\$1"

    private val RE_USER_MID = Regex("""User\(mid=(\d+)""")
    private val RE_USER_NAME = Regex("""name=(.*?), nameRender=""", RegexOption.DOT_MATCHES_ALL)
    private val RE_COMMENT_ID = Regex("""CommentItem\(id=(\d+)""")

    private val RE_KNTR_COMMENT_ID = Regex("""commentId=(\d+)""")
    private val RE_KNTR_AUTHOR_MID = Regex("""authorMid=(\d+)""")
    private val RE_KNTR_CURRENT_MID = Regex("""currentUserMid=(\d+)""")
    private val RE_KNTR_AUTHOR_NAME =
        Regex("""authorName=(.*?), presetReplyText=""", RegexOption.DOT_MATCHES_ALL)
    private val RE_KNTR_RAW_TEXT =
        Regex("""rawText=(.*?), upMid=""", RegexOption.DOT_MATCHES_ALL)

    /**
     * Extracts target comment metadata from a `CommentMoreMenuDialog` instance by walking its
     * `Function1` click callback (including unwrapping `java.lang.reflect.Proxy` wrappers such as
     * BiliRoaming's `CopyCommentHook`).
     */
    fun extractFromComment3Dialog(dialog: Any): TargetCommentInfo? {
        val fnRoots = ArrayList<Any>(2)
        var clazz: Class<*>? = dialog.javaClass
        while (clazz != null && clazz != Any::class.java) {
            for (field in clazz.declaredFields) {
                if (Modifier.isStatic(field.modifiers)) continue
                val typeName = field.type.name
                if (typeName == "kotlin.jvm.functions.Function1" || typeName.endsWith(".Function1")) {
                    runCatching {
                        field.isAccessible = true
                        field.get(dialog)?.let { fnRoots.add(it) }
                    }
                }
            }
            clazz = clazz.superclass
        }
        if (fnRoots.isEmpty()) return null
        return extractFromCallbackGraph(fnRoots)
    }

    internal fun extractFromCallbackGraph(roots: List<Any>): TargetCommentInfo? {
        val visited = IdentityHashMap<Any, Boolean>()
        val queue = ArrayDeque<Pair<Any, Int>>()
        for (r in roots) {
            if (visited.put(r, true) == null) {
                queue.add(r to 0)
            }
        }

        var commentItem: Any? = null
        var pageType: Any? = null
        var dispatcher: Any? = null
        var messageHint = ""

        var steps = 0
        while (queue.isNotEmpty() && steps < 48) {
            val (cur, depth) = queue.removeFirst()
            steps++
            val curClass = cur.javaClass
            val curName = curClass.name

            if (curName == CLASS_COMMENT_ITEM && commentItem == null) {
                commentItem = cur
                continue
            }
            if ((curName == CLASS_PAGE_TYPE || curName.startsWith("$CLASS_PAGE_TYPE\$")) && pageType == null) {
                pageType = cur
                continue
            }
            if (dispatcher == null) {
                val disp = HostReflect.callZeroArg(cur, "getDispatcher")
                if (disp != null) {
                    dispatcher = disp
                }
            }

            if (depth >= 4) continue

            if (Proxy.isProxyClass(curClass)) {
                runCatching { Proxy.getInvocationHandler(cur) }.getOrNull()?.let { handler ->
                    if (visited.put(handler, true) == null) {
                        queue.add(handler to depth + 1)
                    }
                }
                continue
            }

            if (shouldSkipTraversal(curName)) continue

            var scanClass: Class<*>? = curClass
            while (scanClass != null && scanClass != Any::class.java && !shouldSkipTraversal(scanClass.name)) {
                for (field in scanClass.declaredFields) {
                    if (Modifier.isStatic(field.modifiers)) continue
                    if (field.type.isPrimitive || field.type.isArray) continue
                    val value = runCatching {
                        field.isAccessible = true
                        field.get(cur)
                    }.getOrNull() ?: continue

                    if (value is String) {
                        if (messageHint.isEmpty() && value.length >= 2 &&
                            value != "1" && value != "2" &&
                            !value.startsWith("http://") && !value.startsWith("https://")
                        ) {
                            messageHint = value
                        }
                        continue
                    }

                    val vName = value.javaClass.name
                    if (vName == CLASS_COMMENT_ITEM && commentItem == null) {
                        commentItem = value
                        continue
                    }
                    if ((vName == CLASS_PAGE_TYPE || vName.startsWith("$CLASS_PAGE_TYPE\$")) && pageType == null) {
                        pageType = value
                        continue
                    }
                    if (!shouldSkipTraversal(vName) && visited.put(value, true) == null) {
                        queue.add(value to depth + 1)
                    }
                }
                scanClass = scanClass.superclass
            }
        }

        val item = commentItem ?: return null
        return extractFromCommentItem(item, pageType, dispatcher, messageHint)
    }

    internal fun extractFromCommentItem(
        commentItem: Any,
        pageType: Any? = null,
        dispatcher: Any? = null,
        messageHint: String = ""
    ): TargetCommentInfo? {
        val itemStr = runCatching { commentItem.toString() }.getOrDefault("")
        val rpid = RE_COMMENT_ID.find(itemStr)?.groupValues?.getOrNull(1)?.toLongOrNull()
            ?: firstLongField(commentItem)

        var headerObj: Any? = null
        var originalContentObj: Any? = null

        for (field in commentItem.javaClass.declaredFields) {
            if (Modifier.isStatic(field.modifiers) || field.type.isPrimitive) continue
            val value = runCatching {
                field.isAccessible = true
                field.get(commentItem)
            }.getOrNull() ?: continue

            val clsName = value.javaClass.name
            if (headerObj == null && (clsName.endsWith("\$f") || runCatching { value.toString().startsWith("Header(") }.getOrDefault(false))) {
                val ts = runCatching { value.toString() }.getOrDefault("")
                if (ts.startsWith("Header(") || clsName == "$CLASS_COMMENT_ITEM\$f") {
                    headerObj = value
                    continue
                }
            }
            if (originalContentObj == null && (clsName.endsWith("\$i") || runCatching { value.toString().startsWith("Translatable(") }.getOrDefault(false))) {
                val ts = runCatching { value.toString() }.getOrDefault("")
                if (ts.startsWith("Translatable(") || clsName == "$CLASS_COMMENT_ITEM\$i") {
                    originalContentObj = value
                }
            }
        }

        val userObj = headerObj?.let { findUserObject(it) } ?: return null
        val userStr = runCatching { userObj.toString() }.getOrDefault("")

        val mid = RE_USER_MID.find(userStr)?.groupValues?.getOrNull(1)?.toLongOrNull()
            ?: firstLongField(userObj)
        if (mid <= 0L) return null

        val authorName = RE_USER_NAME.find(userStr)?.groupValues?.getOrNull(1)?.trim()
            ?.takeIf { it.isNotEmpty() && it != "null" }
            ?: extractUserNameFromFields(userObj)
            ?: "UID:$mid"

        val message = originalContentObj?.let { extractMessageFromTranslatable(it) }
            ?.takeIf { it.isNotBlank() }
            ?: messageHint

        return TargetCommentInfo(
            mid = mid,
            authorName = authorName,
            message = message,
            rpid = rpid,
            pageType = pageType,
            dispatcher = dispatcher
        )
    }

    /**
     * Extracts target comment metadata from KNTR Compose's `MoreMenuOverlay` (`Lcno1;`) data class.
     * Uses unobfuscated Kotlin data-class `toString()` field labels so it survives R8 field renaming.
     */
    fun extractFromKntrOverlay(overlay: Any?): TargetCommentInfo? {
        overlay ?: return null
        val str = runCatching { overlay.toString() }.getOrNull() ?: return null
        if (!str.startsWith("MoreMenuOverlay(")) return null

        val mid = RE_KNTR_AUTHOR_MID.find(str)?.groupValues?.getOrNull(1)?.toLongOrNull() ?: 0L
        if (mid <= 0L) return null

        val currentMid = RE_KNTR_CURRENT_MID.find(str)?.groupValues?.getOrNull(1)?.toLongOrNull() ?: 0L
        if (currentMid > 0L && mid == currentMid) {
            return null // Do not offer to block the user's own account
        }

        val rpid = RE_KNTR_COMMENT_ID.find(str)?.groupValues?.getOrNull(1)?.toLongOrNull() ?: 0L
        val authorName = RE_KNTR_AUTHOR_NAME.find(str)?.groupValues?.getOrNull(1)?.trim()
            ?.takeIf { it.isNotEmpty() && it != "null" }
            ?: "UID:$mid"
        val rawText = RE_KNTR_RAW_TEXT.find(str)?.groupValues?.getOrNull(1)?.trim().orEmpty()

        return TargetCommentInfo(
            mid = mid,
            authorName = authorName,
            message = rawText,
            rpid = rpid
        )
    }

    /**
     * Best-effort local removal of the blocked comment from the currently open `comment3` list
     * without hardcoding obfuscated action class names: resolves the RemoveCommentItem action type
     * directly from unobfuscated `MainListReducer$handleRemoveCommentItem$1.$action`.
     */
    fun tryRemoveCommentFromCurrentList(classLoader: ClassLoader, info: TargetCommentInfo): Boolean {
        val dispatcher = info.dispatcher ?: return false
        val pageType = info.pageType ?: return false
        if (info.rpid <= 0L) return false

        return runCatching {
            val reducerLambda = HostReflect.findClassOrNull(classLoader, CLASS_REMOVE_REDUCER)
                ?: return false
            val actionField = reducerLambda.declaredFields.firstOrNull { it.name == "\$action" }
                ?: return false
            val actionClass = actionField.type
            val ctor = actionClass.declaredConstructors.firstOrNull { c ->
                val pts = c.parameterTypes
                pts.size == 2 &&
                    pts[0] == Long::class.javaPrimitiveType &&
                    pts[1].isAssignableFrom(pageType.javaClass)
            } ?: return false
            ctor.isAccessible = true
            val actionObj = ctor.newInstance(info.rpid, pageType)

            // Walk superclass hierarchy for the action dispatch method `(Dispatcher, boolean)`
            var sup: Class<*>? = actionClass.superclass
            while (sup != null && sup != Any::class.java) {
                val dispatchMethod = sup.declaredMethods.firstOrNull { m ->
                    !Modifier.isStatic(m.modifiers) &&
                        m.parameterCount == 2 &&
                        m.parameterTypes[1] == Boolean::class.javaPrimitiveType &&
                        m.parameterTypes[0].isAssignableFrom(dispatcher.javaClass)
                }
                if (dispatchMethod != null) {
                    dispatchMethod.isAccessible = true
                    dispatchMethod.invoke(actionObj, dispatcher, false)
                    return true
                }
                sup = sup.superclass
            }
            false
        }.getOrDefault(false)
    }

    private fun findUserObject(header: Any): Any? {
        for (field in header.javaClass.declaredFields) {
            if (Modifier.isStatic(field.modifiers) || field.type.isPrimitive) continue
            val value = runCatching {
                field.isAccessible = true
                field.get(header)
            }.getOrNull() ?: continue
            val ts = runCatching { value.toString() }.getOrDefault("")
            if (ts.startsWith("User(mid=") || value.javaClass.name.endsWith("\$f\$c")) {
                return value
            }
        }
        return null
    }

    private fun extractUserNameFromFields(userObj: Any): String? {
        val stringValues = ArrayList<String>(3)
        for (field in userObj.javaClass.declaredFields) {
            if (Modifier.isStatic(field.modifiers) || field.type != String::class.java) continue
            val v = runCatching {
                field.isAccessible = true
                field.get(userObj) as? String
            }.getOrNull()?.trim().orEmpty()
            if (v.isNotEmpty()) stringValues.add(v)
        }
        return stringValues.firstOrNull {
            !it.startsWith("http://") && !it.startsWith("https://") && !it.startsWith("@")
        }
    }

    private fun extractMessageFromTranslatable(translatable: Any): String? {
        for (field in translatable.javaClass.declaredFields) {
            if (Modifier.isStatic(field.modifiers) || field.type.isPrimitive) continue
            val contentObj = runCatching {
                field.isAccessible = true
                field.get(translatable)
            }.getOrNull() ?: continue
            if (contentObj is Collection<*> || contentObj is Map<*, *>) continue
            for (cf in contentObj.javaClass.declaredFields) {
                if (Modifier.isStatic(cf.modifiers) || cf.type != String::class.java) continue
                val text = runCatching {
                    cf.isAccessible = true
                    cf.get(contentObj) as? String
                }.getOrNull()
                if (!text.isNullOrBlank()) return text
            }
        }
        return null
    }

    private fun firstLongField(obj: Any): Long {
        for (field in obj.javaClass.declaredFields) {
            if (Modifier.isStatic(field.modifiers) || field.type != Long::class.javaPrimitiveType) continue
            val v = runCatching {
                field.isAccessible = true
                field.getLong(obj)
            }.getOrDefault(0L)
            if (v > 0L) return v
        }
        return 0L
    }

    private fun shouldSkipTraversal(className: String): Boolean {
        return className.startsWith("java.") ||
            className.startsWith("javax.") ||
            className.startsWith("android.") ||
            className.startsWith("androidx.") ||
            className.startsWith("kotlinx.") ||
            className.startsWith("kotlin.collections.") ||
            className.startsWith("kotlin.coroutines.") ||
            className.startsWith("com.google.")
    }
}

/**
 * Hooks Bilibili's comment three-dot ("more") popup menu across BOTH UI implementations:
 * 1. Native `comment3` BottomSheet (`com.bilibili.app.comment3.ui.widget.menu.CommentMoreMenuDialog`)
 * 2. KNTR Compose menu (`kntr.common.comment.page.ui.CommentMoreMenuKt` + `moremenu` sheets/bubbles)
 *
 * Appends a native-styled bottom entry named "标记为AI并屏蔽此用户" that locally persists the user's
 * UID (`mid`) and immediately hides all of that user's comments across every video.
 */
internal class BiliCommentMenuHook(
    private val xposed: XposedInterface,
    private val hostAppContext: Context,
    private val blockedUserCache: BlockedUserCache,
    private val isEnabledProvider: () -> Boolean,
    private val isDebugProvider: () -> Boolean
) {
    private val tag = "PingbiYubagu"
    private val installed = AtomicBoolean(false)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val activeKntrComment = ThreadLocal<TargetCommentInfo?>()

    fun install(classLoader: ClassLoader) {
        if (!installed.compareAndSet(false, true)) return
        val c3Ok = installComment3DialogHook(classLoader)
        val kntrCount = installKntrMenuHook(classLoader)
        xposed.log(
            Log.INFO,
            tag,
            "Installed comment menu hooks: comment3Dialog=$c3Ok, kntrMenuMethods=$kntrCount"
        )
    }

    private fun installComment3DialogHook(classLoader: ClassLoader): Boolean {
        val dialogClass = HostReflect.findClassOrNull(classLoader, CLASS_COMMENT3_DIALOG)
            ?: return false
        val onViewCreated = dialogClass.declaredMethods.firstOrNull { m ->
            m.name == "onViewCreated" &&
                m.parameterCount == 2 &&
                View::class.java.isAssignableFrom(m.parameterTypes[0])
        } ?: return false

        return runCatching {
            xposed.hook(onViewCreated)
                .setExceptionMode(XposedInterface.ExceptionMode.PROTECTIVE)
                .intercept { chain ->
                    val result = chain.proceed()
                    if (isEnabledProvider()) {
                        val dialog = chain.thisObject
                        val rootView = chain.getArg(0) as? View
                        if (dialog != null && rootView != null) {
                            runCatching {
                                injectComment3MenuEntry(classLoader, dialog, rootView)
                            }.onFailure { err ->
                                xposed.log(Log.WARN, tag, "comment3 menu inject failed: ${err.message}")
                            }
                        }
                    }
                    result
                }
            true
        }.onFailure { err ->
            xposed.log(Log.WARN, tag, "Failed hooking CommentMoreMenuDialog.onViewCreated: ${err.message}")
        }.getOrDefault(false)
    }

    private fun injectComment3MenuEntry(classLoader: ClassLoader, dialog: Any, rootView: View) {
        val info = CommentMenuExtractor.extractFromComment3Dialog(dialog) ?: return
        val container = findMenuCardContainer(rootView) ?: return
        if (container.findViewWithTag<View>(INJECTED_VIEW_TAG) != null) return

        val ctx = rootView.context
        val alreadyBlocked = blockedUserCache.isBlocked(info.mid)
        val card = buildNativeMatchedMenuCard(
            ctx = ctx,
            siblingGroup = findFirstVisibleChild(container),
            alreadyBlocked = alreadyBlocked,
            info = info
        ) {
            handleMarkOrUnmark(classLoader, ctx, info, alreadyBlocked)
            dismissDialogSafely(dialog)
        }
        card.tag = INJECTED_VIEW_TAG

        val lp = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        ).apply {
            topMargin = dp(ctx, 16f)
        }
        container.addView(card, lp)
    }

    /**
     * Walks `cmt3_more_menu_dialog` to locate the vertical `LinearLayout` inside the
     * `NestedScrollView` holding the group `RecyclerView` cards. Avoids hardcoded `0x7f` IDs.
     */
    private fun findMenuCardContainer(rootView: View): LinearLayout? {
        val queue = ArrayDeque<View>()
        queue.add(rootView)
        while (queue.isNotEmpty()) {
            val v = queue.removeFirst()
            if (v is ViewGroup) {
                val clsName = v.javaClass.name
                if (clsName.contains("NestedScrollView") && v.childCount > 0) {
                    val child = v.getChildAt(0)
                    if (child is LinearLayout && child.orientation == LinearLayout.VERTICAL) {
                        return child
                    }
                }
                for (i in 0 until v.childCount) {
                    queue.add(v.getChildAt(i))
                }
            }
        }
        // Fallback: first vertical LinearLayout containing at least 2 child views
        queue.add(rootView)
        while (queue.isNotEmpty()) {
            val v = queue.removeFirst()
            if (v is LinearLayout && v.orientation == LinearLayout.VERTICAL && v.childCount >= 2) {
                return v
            }
            if (v is ViewGroup) {
                for (i in 0 until v.childCount) queue.add(v.getChildAt(i))
            }
        }
        return null
    }

    private fun findFirstVisibleChild(group: ViewGroup): View? {
        for (i in 0 until group.childCount) {
            val c = group.getChildAt(i)
            if (c.visibility == View.VISIBLE) return c
        }
        return if (group.childCount > 0) group.getChildAt(0) else null
    }

    private fun buildNativeMatchedMenuCard(
        ctx: Context,
        siblingGroup: View?,
        alreadyBlocked: Boolean,
        info: TargetCommentInfo,
        onClick: () -> Unit
    ): View {
        val isNight = resolveIsDarkTheme(ctx, siblingGroup)
        val primaryTextColor = resolveHostColor(
            ctx,
            "Text1",
            fallback = if (isNight) 0xFFE7E9EC.toInt() else 0xFF18191C.toInt()
        )
        val secondaryTextColor = resolveHostColor(
            ctx,
            "Text3",
            fallback = if (isNight) 0xFF8C919B.toInt() else 0xFF9499A0.toInt()
        )
        val rippleColor = if (isNight) 0x22FFFFFF else 0x16000000

        val cardBgDrawable = resolveGroupCardBackground(ctx, siblingGroup, isNight)
        val card = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            isClickable = true
            isFocusable = true
            val pad = dp(ctx, 16f)
            setPadding(pad, pad, pad, pad)
            val mask = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dpF(ctx, 8f)
                setColor(Color.WHITE)
            }
            background = RippleDrawable(ColorStateList.valueOf(rippleColor), cardBgDrawable, mask)
            setOnClickListener { onClick() }
        }

        val iconView = ImageView(ctx).apply {
            setImageDrawable(AiBlockOutlineDrawable(primaryTextColor, dpF(ctx, 1.55f), alreadyBlocked))
            scaleType = ImageView.ScaleType.FIT_CENTER
        }
        val iconSize = dp(ctx, 20f)
        card.addView(iconView, LinearLayout.LayoutParams(iconSize, iconSize))

        val textColumn = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.START
        }
        val titleView = TextView(ctx).apply {
            text = if (alreadyBlocked) LABEL_UNBLOCK_USER else LABEL_MARK_AND_BLOCK
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            setTextColor(primaryTextColor)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        val safeName = info.authorName.take(18)
        val subtitleView = TextView(ctx).apply {
            text = if (alreadyBlocked) {
                "屏蔽鱼八股 · 已全站隐藏「$safeName」"
            } else {
                "屏蔽鱼八股 · 全站评论区自动屏蔽「$safeName」"
            }
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTextColor(secondaryTextColor)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setPadding(0, dp(ctx, 2f), 0, 0)
        }
        textColumn.addView(titleView)
        textColumn.addView(subtitleView)

        card.addView(
            textColumn,
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = dp(ctx, 8f)
            }
        )

        return card
    }

    private fun resolveGroupCardBackground(ctx: Context, siblingGroup: View?, isNight: Boolean): Drawable {
        // Prefer Bilibili's exact `cmt3_more_menu_group_bg` drawable resolved through the dialog's theme context
        val bgResId = runCatching {
            ctx.resources.getIdentifier("cmt3_more_menu_group_bg", "drawable", ctx.packageName)
        }.getOrDefault(0)
        if (bgResId != 0) {
            runCatching { ctx.getDrawable(bgResId)?.mutate() }.getOrNull()?.let { return it }
        }
        siblingGroup?.background?.constantState?.newDrawable(ctx.resources)?.mutate()?.let { return it }
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dpF(ctx, 8f)
            setColor(if (isNight) 0xFF23252A.toInt() else Color.WHITE)
        }
    }

    private fun resolveIsDarkTheme(ctx: Context, siblingGroup: View?): Boolean {
        val text1Id = runCatching {
            ctx.resources.getIdentifier("Text1", "color", ctx.packageName)
        }.getOrDefault(0)
        if (text1Id != 0) {
            val c = runCatching { ctx.getColor(text1Id) }.getOrNull()
            if (c != null) {
                // Bright Text1 => Dark theme
                return Color.luminance(c) > 0.5f
            }
        }
        val uiNight = (ctx.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        if (uiNight) return true
        val bgColor = (siblingGroup?.background as? GradientDrawable)?.color?.defaultColor
        if (bgColor != null) {
            return Color.luminance(bgColor) < 0.4f
        }
        return false
    }

    private fun resolveHostColor(ctx: Context, colorName: String, fallback: Int): Int {
        val id = runCatching {
            ctx.resources.getIdentifier(colorName, "color", ctx.packageName)
        }.getOrDefault(0)
        if (id != 0) {
            runCatching { ctx.getColor(id) }.getOrNull()?.let { return it }
        }
        return fallback
    }

    private fun dismissDialogSafely(dialog: Any) {
        if (HostReflect.callZeroArg(dialog, "dismissAllowingStateLoss") == null) {
            HostReflect.callZeroArg(dialog, "dismiss")
        }
    }

    // --- Pipeline B: KNTR Compose CommentMoreMenu ---

    private fun installKntrMenuHook(classLoader: ClassLoader): Int {
        val menuKt = HostReflect.findClassOrNull(classLoader, CLASS_KNTR_COMMENT_MORE_MENU)
            ?: return 0
        val targetMenuMethod = menuKt.declaredMethods.firstOrNull { m ->
            Modifier.isStatic(m.modifiers) &&
                m.parameterCount >= 14 &&
                m.parameterTypes.getOrNull(1)?.name == CLASS_KNTR_MENU_STYLE &&
                m.parameterTypes.getOrNull(2)?.name == "kotlin.jvm.functions.Function0"
        } ?: return 0

        var hooked = 0
        runCatching {
            xposed.hook(targetMenuMethod)
                .setExceptionMode(XposedInterface.ExceptionMode.PROTECTIVE)
                .intercept { chain ->
                    if (!isEnabledProvider()) return@intercept chain.proceed()
                    val info = CommentMenuExtractor.extractFromKntrOverlay(chain.getArg(0))
                    val prev = activeKntrComment.get()
                    activeKntrComment.set(info)
                    try {
                        chain.proceed()
                    } finally {
                        if (prev != null) activeKntrComment.set(prev) else activeKntrComment.remove()
                    }
                }
            hooked++
        }.onFailure { err ->
            xposed.log(Log.WARN, tag, "Failed hooking CommentMoreMenuKt: ${err.message}")
        }

        // Discover and hook MoreMenuSheet / MoreMenuPanel / MoreMenuBubble entrypoints dynamically
        val candidates = ArrayList<Class<*>>(28)
        HostReflect.findClassOrNull(classLoader, "$PKG_KNTR_MOREMENU.MoreMenuBubbleKt")
            ?.let { candidates.add(it) }
        HostReflect.findClassOrNull(classLoader, "$PKG_KNTR_MOREMENU.MoreMenuSheetKt")
            ?.let { candidates.add(it) }
        HostReflect.findClassOrNull(classLoader, "$PKG_KNTR_MOREMENU.MoreMenuPanelKt")
            ?.let { candidates.add(it) }
        for (ch in 'a'..'z') {
            HostReflect.findClassOrNull(classLoader, "$PKG_KNTR_MOREMENU.$ch")
                ?.let { candidates.add(it) }
        }

        for (cls in candidates) {
            for (method in cls.declaredMethods) {
                if (!Modifier.isStatic(method.modifiers)) continue
                val pts = method.parameterTypes
                if (pts.size !in 4..6) continue
                val listIdx = pts.indexOfFirst { it == List::class.java }
                val hasComposer = pts.any { it.name == "androidx.compose.runtime.Composer" }
                val hasFn0 = pts.any { it.name == "kotlin.jvm.functions.Function0" }
                val hasFn1 = pts.any { it.name == "kotlin.jvm.functions.Function1" }
                if (listIdx < 0 || !hasComposer || !hasFn0 || hasFn1) continue

                runCatching {
                    xposed.hook(method)
                        .setExceptionMode(XposedInterface.ExceptionMode.PROTECTIVE)
                        .intercept { chain ->
                            val info = activeKntrComment.get()
                            if (info == null || !isEnabledProvider()) {
                                return@intercept chain.proceed()
                            }
                            val groups = chain.getArg(listIdx) as? List<*>
                            if (groups.isNullOrEmpty()) {
                                return@intercept chain.proceed()
                            }
                            val augmented = augmentKntrMenuGroups(classLoader, groups, info)
                                ?: return@intercept chain.proceed()
                            val newArgs = chain.args.toTypedArray()
                            newArgs[listIdx] = augmented
                            chain.proceed(newArgs)
                        }
                    hooked++
                }.onFailure { err ->
                    xposed.log(Log.WARN, tag, "Failed hooking ${cls.simpleName}.${method.name}: ${err.message}")
                }
            }
        }
        return hooked
    }

    /**
     * Appends a dedicated card group containing a native Compose `MoreMenuEntry` (`Lwmo1;`) to the
     * end of `groups: List<List<MoreMenuEntry>>`.
     */
    private fun augmentKntrMenuGroups(
        classLoader: ClassLoader,
        groups: List<*>,
        info: TargetCommentInfo
    ): List<Any?>? {
        var sampleEntry: Any? = null
        var preferredIconEntry: Any? = null

        for (group in groups) {
            val entries = group as? List<*> ?: return null
            for (entry in entries) {
                if (entry == null) continue
                val ts = runCatching { entry.toString() }.getOrDefault("")
                if (!ts.startsWith("MoreMenuEntry(")) return null
                if (ts.contains(LABEL_MARK_AND_BLOCK) || ts.contains(LABEL_UNBLOCK_USER)) {
                    return null // Already injected during earlier recomposition
                }
                if (sampleEntry == null) sampleEntry = entry
                if (ts.contains("黑名单") || ts.contains("举报")) {
                    preferredIconEntry = entry
                }
            }
        }

        val template = preferredIconEntry ?: sampleEntry ?: return null
        val entryClass = template.javaClass
        val ctor = entryClass.declaredConstructors.firstOrNull { c ->
            val pts = c.parameterTypes
            pts.size == 5 &&
                pts[0] == String::class.java &&
                pts[1].name.contains("Painter") &&
                pts[2] == String::class.java &&
                pts[3].name.contains("Painter") &&
                pts[4].name == "kotlin.jvm.functions.Function0"
        } ?: return null

        val painterFields = entryClass.declaredFields.filter { f ->
            !Modifier.isStatic(f.modifiers) && f.type.name.contains("Painter")
        }
        val iconPainter = painterFields
            .sortedBy { if (it.name == "b") 0 else 1 }
            .firstNotNullOfOrNull { f ->
                runCatching {
                    f.isAccessible = true
                    f.get(template)
                }.getOrNull()
            } ?: return null

        val fn0Class = ctor.parameterTypes[4]
        val hostUnit = runCatching {
            classLoader.loadClass("kotlin.Unit").getField("INSTANCE").get(null)
        }.getOrNull() ?: Unit

        val alreadyBlocked = blockedUserCache.isBlocked(info.mid)
        val actionProxy = Proxy.newProxyInstance(
            fn0Class.classLoader,
            arrayOf(fn0Class)
        ) { proxyObj, m, args ->
            when (m.name) {
                "invoke" -> {
                    handleMarkOrUnmark(classLoader, hostAppContext, info, alreadyBlocked)
                    hostUnit
                }
                "equals" -> proxyObj === args?.getOrNull(0)
                "hashCode" -> System.identityHashCode(proxyObj)
                "toString" -> "YubaguMarkAiAction(${info.mid})"
                else -> null
            }
        }

        ctor.isAccessible = true
        val title = if (alreadyBlocked) LABEL_UNBLOCK_USER else LABEL_MARK_AND_BLOCK
        val desc = if (alreadyBlocked) {
            "屏蔽鱼八股 · 已全站隐藏「${info.authorName.take(16)}」"
        } else {
            "屏蔽鱼八股 · 全站评论区自动屏蔽"
        }
        val customEntry = runCatching {
            ctor.newInstance(title, iconPainter, desc, null, actionProxy)
        }.getOrNull() ?: return null

        val out = ArrayList<Any?>(groups.size + 1)
        out.addAll(groups)
        out.add(listOf(customEntry))
        return out
    }

    private fun handleMarkOrUnmark(
        classLoader: ClassLoader,
        toastContext: Context,
        info: TargetCommentInfo,
        alreadyBlocked: Boolean
    ) {
        if (alreadyBlocked) {
            blockedUserCache.unmark(info.mid)
            if (isDebugProvider()) {
                xposed.log(Log.INFO, tag, "Unmarked AI user: mid=${info.mid}, name=${info.authorName}")
            }
            showToast(toastContext, "已取消屏蔽「${info.authorName}」")
            return
        }

        blockedUserCache.markAndBlock(info.mid, info.authorName, info.message)
        val removedNow = CommentMenuExtractor.tryRemoveCommentFromCurrentList(classLoader, info)
        if (isDebugProvider()) {
            xposed.log(
                Log.INFO,
                tag,
                "Marked AI user & blocked: mid=${info.mid}, name=${info.authorName}, removedNow=$removedNow"
            )
        }
        val suffix = if (removedNow) "，已隐藏并全站生效" else "，所有视频评论区自动屏蔽"
        showToast(toastContext, "已标记为AI并屏蔽「${info.authorName}」$suffix")
    }

    private fun showToast(ctx: Context, message: String) {
        val appCtx = ctx.applicationContext ?: hostAppContext
        mainHandler.post {
            runCatching {
                Toast.makeText(appCtx, message, Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun dp(ctx: Context, value: Float): Int =
        (value * ctx.resources.displayMetrics.density).roundToInt()

    private fun dpF(ctx: Context, value: Float): Float =
        value * ctx.resources.displayMetrics.density

    /**
     * Minimal monochrome outline icon matching Bilibili's comment menu stroke icons (20dp, ~1.55dp stroke).
     * Draws a shield with a ban slash (or check when already blocked).
     */
    private class AiBlockOutlineDrawable(
        color: Int,
        strokePx: Float,
        private val isUnblock: Boolean
    ) : Drawable() {
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.color = color
            style = Paint.Style.STROKE
            strokeWidth = strokePx
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
        }
        private val shieldPath = Path()
        private val innerRect = RectF()

        override fun draw(canvas: Canvas) {
            val b = bounds
            val w = b.width().toFloat()
            val h = b.height().toFloat()
            if (w <= 0f || h <= 0f) return

            val pad = paint.strokeWidth * 0.9f
            val l = b.left + pad
            val t = b.top + pad
            val r = b.right - pad
            val bt = b.bottom - pad
            val cx = (l + r) * 0.5f

            shieldPath.reset()
            shieldPath.moveTo(cx, t)
            shieldPath.lineTo(r - (r - l) * 0.06f, t + (bt - t) * 0.16f)
            shieldPath.lineTo(r - (r - l) * 0.06f, t + (bt - t) * 0.48f)
            shieldPath.cubicTo(
                r - (r - l) * 0.06f, t + (bt - t) * 0.74f,
                cx + (r - l) * 0.16f, t + (bt - t) * 0.90f,
                cx, bt
            )
            shieldPath.cubicTo(
                cx - (r - l) * 0.16f, t + (bt - t) * 0.90f,
                l + (r - l) * 0.06f, t + (bt - t) * 0.74f,
                l + (r - l) * 0.06f, t + (bt - t) * 0.48f
            )
            shieldPath.lineTo(l + (r - l) * 0.06f, t + (bt - t) * 0.16f)
            shieldPath.close()
            canvas.drawPath(shieldPath, paint)

            val cy = t + (bt - t) * 0.48f
            val rad = minOf(r - l, bt - t) * 0.20f
            if (isUnblock) {
                // Simple checkmark inside shield
                canvas.drawLine(cx - rad * 0.8f, cy, cx - rad * 0.15f, cy + rad * 0.7f, paint)
                canvas.drawLine(cx - rad * 0.15f, cy + rad * 0.7f, cx + rad * 0.9f, cy - rad * 0.6f, paint)
            } else {
                // Ban circle + diagonal slash inside shield
                innerRect.set(cx - rad, cy - rad, cx + rad, cy + rad)
                canvas.drawOval(innerRect, paint)
                val d = rad * 0.68f
                canvas.drawLine(cx - d, cy - d, cx + d, cy + d, paint)
            }
        }

        override fun setAlpha(alpha: Int) {
            paint.alpha = alpha
        }

        override fun setColorFilter(colorFilter: ColorFilter?) {
            paint.colorFilter = colorFilter
        }

        @Deprecated("Deprecated in Java")
        override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
    }

    companion object {
        const val LABEL_MARK_AND_BLOCK = "标记为AI并屏蔽此用户"
        const val LABEL_UNBLOCK_USER = "取消AI屏蔽此用户"

        private const val INJECTED_VIEW_TAG = "yubagu_mark_ai_menu_card"
        private const val CLASS_COMMENT3_DIALOG =
            "com.bilibili.app.comment3.ui.widget.menu.CommentMoreMenuDialog"
        private const val CLASS_KNTR_COMMENT_MORE_MENU =
            "kntr.common.comment.page.ui.CommentMoreMenuKt"
        private const val CLASS_KNTR_MENU_STYLE =
            "kntr.common.comment.common.model.CommentMoreMenuStyle"
        private const val PKG_KNTR_MOREMENU =
            "kntr.common.comment.common.ui.moremenu"
    }
}
