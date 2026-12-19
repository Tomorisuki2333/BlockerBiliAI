package io.github.tomorisuki2333.blockerai.ui

import android.content.Intent
import android.content.SharedPreferences
import android.os.Build
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Shield
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material.icons.rounded.Science
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.itos.coui.button.Button as CouiButton
import com.itos.coui.button.CouiButtonStyle
import com.itos.coui.icon.Icon as CouiIcon
import com.itos.coui.icons.CouiIcons
import com.itos.coui.layout.CouiPageDefaults
import com.itos.coui.layout.Divider
import com.itos.coui.layout.Group
import com.itos.coui.layout.Item
import com.itos.coui.layout.Scaffold as CouiScaffold
import com.itos.coui.layout.rememberCouiImeInsets
import com.itos.coui.navigation.CouiNavigationItem
import com.itos.coui.navigation.NavigationBar as CouiNavigationBar
import com.itos.coui.scroll.couiVerticalScroll
import com.itos.coui.segmentbutton.SegmentedControl
import com.itos.coui.slider.Slider as CouiSlider
import com.itos.coui.text.CouiTextKind
import com.itos.coui.text.Text as CouiText
import com.itos.coui.textfield.TextField as CouiTextField
import com.itos.coui.theme.CouiTheme
import com.itos.coui.topappbar.TopAppBar as CouiTopAppBar
import io.github.libxposed.service.XposedService
import io.github.libxposed.service.XposedServiceHelper
import io.github.tomorisuki2333.blockerai.BuildConfig
import io.github.tomorisuki2333.blockerai.R
import io.github.tomorisuki2333.blockerai.ai.ModelStorage
import io.github.tomorisuki2333.blockerai.ai.RemoteAiClient
import io.github.tomorisuki2333.blockerai.cloud.CloudSettings
import io.github.tomorisuki2333.blockerai.config.PrefsStore
import io.github.tomorisuki2333.blockerai.core.AccountRiskScorer
import io.github.tomorisuki2333.blockerai.core.CommentFilterEngine
import io.github.tomorisuki2333.blockerai.core.CommentMeta
import io.github.tomorisuki2333.blockerai.core.DetectionMode
import io.github.tomorisuki2333.blockerai.core.FilterConfig
import io.github.tomorisuki2333.blockerai.core.HeuristicPreset
import io.github.tomorisuki2333.blockerai.core.MatchReason
import io.github.tomorisuki2333.blockerai.core.SubReplyMode
import io.github.tomorisuki2333.blockerai.core.TargetPackages
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlinx.coroutines.launch

private data class FrameworkStatusUi(
    val connected: Boolean = false,
    val title: String = "LSPosed 未激活",
    val subtitle: String = "",
    val canRequestScope: Boolean = false,
)

private enum class SandboxVerdict {
    NONE,
    BLOCKED,
    REVIEWING,
    ALLOWED,
    DEGRADED,
}

private data class SandboxUiState(
    val verdict: SandboxVerdict = SandboxVerdict.NONE,
    val headline: String = "尚未测试",
    val badgeText: String? = null,
    val detailLines: List<String> = emptyList(),
    val aiStatusLine: String? = null,
    val hasRun: Boolean = false,
)

/**
 * Companion settings UI for 「屏蔽鱼八股」using COUI-Kit:
 * - Follows system Dark / Light mode automatically
 * - Crisp, minimal copy with 3 bottom-navigation tabs: 总览 / 规则 / 沙盒
 * - Marked AI users list lives in dedicated secondary screen [MarkedUsersActivity]
 */
class MainActivity : ComponentActivity() {

    private val ioExecutor = Executors.newSingleThreadExecutor()
    private val localAiClient by lazy { RemoteAiClient(applicationContext, isHostProcess = false) }

    private var service: XposedService? = null
    private var remotePrefs: SharedPreferences? = null
    private lateinit var localPrefs: SharedPreferences

    private var configState by mutableStateOf(FilterConfig())
    private var frameworkState by mutableStateOf(FrameworkStatusUi())
    private var modelStatusText by mutableStateOf("检查中...")
    private var modelInstalled by mutableStateOf(false)
    private var markedUserCount by mutableIntStateOf(0)
    private var cloudSettingsState by mutableStateOf(CloudSettings())
    private var sandboxState by mutableStateOf(SandboxUiState())

    private val serviceListener = object : XposedServiceHelper.OnServiceListener {
        override fun onServiceBind(boundService: XposedService) {
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                service = boundService
                remotePrefs = try {
                    boundService.getRemotePreferences(PrefsStore.PREF_GROUP)
                } catch (_: Throwable) {
                    null
                }
                remotePrefs?.let { rp ->
                    val merged = PrefsStore.read(rp)
                    configState = merged
                    PrefsStore.write(localPrefs, merged)
                    runCatching { PrefsStore.write(rp, merged) }
                    val cloud = PrefsStore.readCloud(rp)
                    cloudSettingsState = cloud
                    PrefsStore.writeCloud(localPrefs, cloud)
                    runCatching { PrefsStore.writeCloud(rp, cloud) }
                }
                refreshFrameworkStatus()
            }
        }

        override fun onServiceDied(diedService: XposedService) {
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                if (service === diedService) {
                    service = null
                    remotePrefs = null
                    refreshFrameworkStatus()
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableCouiEdgeToEdge()

        localPrefs = getSharedPreferences(PrefsStore.PREF_GROUP, MODE_PRIVATE)
        val initialConfig = PrefsStore.read(localPrefs)
        configState = initialConfig
        PrefsStore.write(localPrefs, initialConfig)
        cloudSettingsState = PrefsStore.readCloud(localPrefs)
        PrefsStore.writeCloud(localPrefs, cloudSettingsState)
        frameworkState = FrameworkStatusUi(
            connected = false,
            title = "LSPosed 未激活",
            subtitle = "请在管理器中启用模块并勾选哔哩哔哩",
            canRequestScope = false,
        )

        setContent {
            YubaguCouiRoot {
                MainPagerScreen(
                    config = configState,
                    cloudSettings = cloudSettingsState,
                    framework = frameworkState,
                    markedUserCount = markedUserCount,
                    modelStatusText = modelStatusText,
                    modelInstalled = modelInstalled,
                    sandbox = sandboxState,
                    onUpdateConfig = ::updateConfig,
                    onUpdateCloud = ::updateCloudSettings,
                    onRequestScope = ::requestBiliScope,
                    onOpenMarkedUsers = {
                        startActivity(Intent(this@MainActivity, MarkedUsersActivity::class.java))
                    },
                    onRunSandbox = ::runSandboxTest,
                )
            }
        }

        ensureAndRefreshBuiltinModel()
        refreshMarkedUserCount()
        XposedServiceHelper.registerListener(serviceListener)
    }

    override fun onResume() {
        super.onResume()
        refreshMarkedUserCount()
    }

    override fun onDestroy() {
        service = null
        ioExecutor.shutdownNow()
        super.onDestroy()
    }

    private fun updateConfig(transform: FilterConfig.() -> FilterConfig) {
        val next = configState.transform().normalized()
        configState = next
        PrefsStore.write(localPrefs, next)
        remotePrefs?.let { rp ->
            runCatching { PrefsStore.write(rp, next) }
        }
    }

    private fun updateCloudSettings(transform: CloudSettings.() -> CloudSettings) {
        val next = cloudSettingsState.transform().normalized()
        cloudSettingsState = next
        PrefsStore.writeCloud(localPrefs, next)
        remotePrefs?.let { rp ->
            runCatching { PrefsStore.writeCloud(rp, next) }
        }
    }

    private fun refreshFrameworkStatus() {
        val svc = service
        if (svc == null) {
            frameworkState = FrameworkStatusUi(
                connected = false,
                title = "LSPosed 未激活",
                subtitle = "请在管理器中启用模块并勾选哔哩哔哩",
                canRequestScope = false,
            )
            return
        }
        val title = getString(
            R.string.status_connected,
            svc.apiVersion,
            svc.frameworkName,
            svc.frameworkVersion,
        )
        val granted = try {
            svc.scope.filter { it in TargetPackages.ALL }
        } catch (_: Throwable) {
            emptyList()
        }
        frameworkState = if (granted.isEmpty()) {
            FrameworkStatusUi(
                connected = true,
                title = title,
                subtitle = "尚未授予哔哩哔哩作用域",
                canRequestScope = true,
            )
        } else {
            FrameworkStatusUi(
                connected = true,
                title = title,
                subtitle = granted.joinToString(", "),
                canRequestScope = false,
            )
        }
    }

    private fun requestBiliScope() {
        val svc = service ?: return
        try {
            svc.requestScope(
                TargetPackages.ALL.toList(),
                object : XposedService.OnScopeEventListener {
                    override fun onScopeRequestApproved(approved: MutableList<String>) {
                        runOnUiThread {
                            if (isFinishing || isDestroyed) return@runOnUiThread
                            Toast.makeText(this@MainActivity, "作用域授权成功", Toast.LENGTH_SHORT).show()
                            refreshFrameworkStatus()
                        }
                    }

                    override fun onScopeRequestFailed(message: String) {
                        runOnUiThread {
                            if (isFinishing || isDestroyed) return@runOnUiThread
                            Toast.makeText(this@MainActivity, "请手动勾选哔哩哔哩：$message", Toast.LENGTH_LONG).show()
                        }
                    }
                },
            )
        } catch (_: Throwable) {
            Toast.makeText(this, "请手动在 LSPosed 管理器中勾选哔哩哔哩", Toast.LENGTH_LONG).show()
        }
    }

    private fun ensureAndRefreshBuiltinModel() {
        ioExecutor.execute {
            runCatching { ModelStorage.ensureBuiltinInstalled(applicationContext) }
            val st = ModelStorage.status(applicationContext)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                modelInstalled = st.installed
                modelStatusText = ModelStorage.formatCompactStatusText(st)
            }
        }
    }

    private fun refreshMarkedUserCount() {
        ioExecutor.execute {
            val uids = localAiClient.fetchBlockedUids(timeoutMs = 2500L) ?: return@execute
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                markedUserCount = uids.size
            }
        }
    }

    private fun runSandboxTest(author: String, level: Int, message: String) {
        val cfg = configState
        val meta = CommentMeta(authorName = author, message = message, authorLevel = level)
        val compiled = CommentFilterEngine.compile(cfg)
        val eval = compiled.evaluateDetailed(meta)
        val accountRisk = if (cfg.accountRiskEnabled) AccountRiskScorer.evaluate(meta) else null

        val lines = mutableListOf<String>()
        lines += "当前模式：${cfg.detectionMode.title}"
        lines += String.format(
            Locale.US,
            "加权打分：%.1f / 阈值 %.1f%s",
            eval.heuristicScore,
            cfg.heuristicThreshold,
            when {
                cfg.detectionMode == DetectionMode.AI_ONLY -> "（纯 AI 模式不按打分拦截）"
                eval.inAiGrayZone -> if (accountRisk?.isPriorityReview == true) "（强制 AI 复核）" else "（进入 AI 复核）"
                else -> ""
            },
        )
        if (eval.scoreHits.isNotEmpty()) {
            lines += "命中细项：" + eval.scoreHits.joinToString("，") { h ->
                val sign = if (h.delta >= 0f) "+" else ""
                "${h.label}($sign${String.format(Locale.US, "%.1f", h.delta)})"
            }
        }
        if (accountRisk != null && accountRisk.hits.isNotEmpty()) {
            lines += "账号联合特征：" + accountRisk.hits.joinToString("，") { h ->
                val sign = if (h.delta >= 0f) "+" else ""
                "${h.label}($sign${String.format(Locale.US, "%.2f", h.delta)})"
            }
        }

        val initialState = when {
            eval.blocked -> SandboxUiState(
                verdict = SandboxVerdict.BLOCKED,
                headline = "拦截 · ${eval.reason.label}",
                badgeText = "已拦截",
                detailLines = lines,
                hasRun = true,
            )
            cfg.aiEnabled && eval.inAiGrayZone -> SandboxUiState(
                verdict = SandboxVerdict.REVIEWING,
                headline = "本地 AI 复核中...",
                badgeText = "复核中",
                detailLines = lines,
                aiStatusLine = "调用 :ai_engine 推理中...",
                hasRun = true,
            )
            else -> SandboxUiState(
                verdict = SandboxVerdict.ALLOWED,
                headline = "放行",
                badgeText = "已放行",
                detailLines = lines,
                hasRun = true,
            )
        }
        sandboxState = initialState

        val aiInput = CommentFilterEngine.formatAiInput(meta)
        if (aiInput.isBlank()) return

        ioExecutor.execute {
            runCatching { ModelStorage.ensureBuiltinInstalled(applicationContext) }
            val aiRes = localAiClient.callScoreBatch(listOf(aiInput), timeoutMs = 6000L)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                val textProb = aiRes?.probs?.firstOrNull()
                if (aiRes != null && aiRes.ready && textProb != null) {
                    val finalProb = if (accountRisk != null) {
                        AccountRiskScorer.fuseWithAiProbability(textProb, accountRisk)
                    } else {
                        textProb
                    }
                    val aiWouldBlock = finalProb >= cfg.aiThreshold
                    val aiLine = if (accountRisk != null && accountRisk.logOddsDelta != 0f) {
                        String.format(
                            Locale.US,
                            "正文 AI：%.1f%% → 融合后：%.1f%%（阈值 %.0f%%，%d ms）→ %s",
                            textProb * 100f,
                            finalProb * 100f,
                            cfg.aiThreshold * 100f,
                            aiRes.elapsedMs,
                            if (aiWouldBlock) "拦截" else "放行",
                        )
                    } else {
                        String.format(
                            Locale.US,
                            "AI 概率：%.1f%%（阈值 %.0f%%，%d ms）→ %s",
                            textProb * 100f,
                            cfg.aiThreshold * 100f,
                            aiRes.elapsedMs,
                            if (aiWouldBlock) "拦截" else "放行",
                        )
                    }
                    sandboxState = if (!eval.blocked && cfg.aiEnabled && eval.inAiGrayZone) {
                        if (aiWouldBlock) {
                            initialState.copy(
                                verdict = SandboxVerdict.BLOCKED,
                                headline = "拦截 · ${MatchReason.LOCAL_AI_MODEL.label}",
                                badgeText = "AI 拦截",
                                aiStatusLine = aiLine,
                            )
                        } else {
                            initialState.copy(
                                verdict = SandboxVerdict.ALLOWED,
                                headline = "放行",
                                badgeText = "AI 放行",
                                aiStatusLine = aiLine,
                            )
                        }
                    } else {
                        initialState.copy(aiStatusLine = aiLine)
                    }
                } else {
                    sandboxState = if (!eval.blocked && cfg.aiEnabled && eval.inAiGrayZone) {
                        initialState.copy(
                            verdict = SandboxVerdict.DEGRADED,
                            headline = "放行（AI 未就绪）",
                            badgeText = "已降级",
                            aiStatusLine = "本地 ONNX 未就绪或超时",
                        )
                    } else {
                        initialState.copy(aiStatusLine = "本地 ONNX 未就绪或超时")
                    }
                }
            }
        }
    }
}

@Composable
private fun MainPagerScreen(
    config: FilterConfig,
    cloudSettings: CloudSettings,
    framework: FrameworkStatusUi,
    markedUserCount: Int,
    modelStatusText: String,
    modelInstalled: Boolean,
    sandbox: SandboxUiState,
    onUpdateConfig: (FilterConfig.() -> FilterConfig) -> Unit,
    onUpdateCloud: (CloudSettings.() -> CloudSettings) -> Unit,
    onRequestScope: () -> Unit,
    onOpenMarkedUsers: () -> Unit,
    onRunSandbox: (String, Int, String) -> Unit,
) {
    val navItems = listOf(
        CouiNavigationItem("总览", Icons.Outlined.Shield, Icons.Rounded.Shield),
        CouiNavigationItem("规则", Icons.Outlined.Tune, Icons.Rounded.Tune),
        CouiNavigationItem("沙盒", Icons.Outlined.Science, Icons.Rounded.Science),
    )
    val pagerState = rememberPagerState(initialPage = 0, pageCount = { navItems.size })
    val scope = rememberCoroutineScope()
    val topTitles = listOf(stringResource(R.string.app_name), "规则与模型", "实测沙盒")
    val isDark = CouiTheme.isDark

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(YubaguPalette.pageBg)
            .windowInsetsPadding(rememberCouiImeInsets()),
    ) {
        CouiScaffold(
            topBar = {
                CouiTopAppBar(
                    title = {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            if (pagerState.currentPage == 0) {
                                Image(
                                    painter = painterResource(R.drawable.app_brand_icon),
                                    contentDescription = null,
                                    modifier = Modifier
                                        .size(28.dp)
                                        .clip(RoundedCornerShape(8.dp)),
                                )
                                Spacer(Modifier.width(10.dp))
                            }
                            CouiText(
                                text = topTitles[pagerState.currentPage],
                                kind = CouiTextKind.TopBar,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    },
                    actions = {
                        if (pagerState.currentPage == 0) {
                            CouiStatusPill(
                                text = "v${BuildConfig.VERSION_NAME}",
                                contentColor = YubaguPalette.accentBlue,
                                containerColor = YubaguPalette.softBlueBg,
                                modifier = Modifier.padding(end = 12.dp),
                            )
                        }
                    },
                )
            },
            bottomBar = {
                if (Build.VERSION.SDK_INT >= 34) {
                    CouiNavigationBar(
                        items = navItems,
                        selectedIndex = pagerState.targetPage,
                        dark = isDark,
                        selectedColor = YubaguPalette.accentBlue,
                        unselectedColor = YubaguPalette.textSecondary,
                        onSelection = { index: Int ->
                            scope.launch { pagerState.animateScrollToPage(index) }
                        },
                    )
                } else {
                    CouiFallbackNavigationBar(
                        items = navItems,
                        selectedIndex = pagerState.currentPage,
                        onSelection = { index ->
                            scope.launch { pagerState.animateScrollToPage(index) }
                        },
                    )
                }
            },
            containerColor = YubaguPalette.pageBg,
        ) { padding ->
            HorizontalPager(
                state = pagerState,
                modifier = Modifier.fillMaxSize(),
            ) { page ->
                when (page) {
                    0 -> OverviewTab(
                        padding = padding,
                        config = config,
                        cloudSettings = cloudSettings,
                        framework = framework,
                        markedUserCount = markedUserCount,
                        onUpdateConfig = onUpdateConfig,
                        onUpdateCloud = onUpdateCloud,
                        onRequestScope = onRequestScope,
                        onOpenMarkedUsers = onOpenMarkedUsers,
                        onJumpToRules = { scope.launch { pagerState.animateScrollToPage(1) } },
                    )
                    1 -> RulesTab(
                        padding = padding,
                        config = config,
                        modelStatusText = modelStatusText,
                        modelInstalled = modelInstalled,
                        onUpdateConfig = onUpdateConfig,
                    )
                    2 -> SandboxTab(
                        padding = padding,
                        config = config,
                        sandbox = sandbox,
                        onRunSandbox = onRunSandbox,
                    )
                }
            }
        }
    }
}

@Composable
private fun OverviewTab(
    padding: PaddingValues,
    config: FilterConfig,
    cloudSettings: CloudSettings,
    framework: FrameworkStatusUi,
    markedUserCount: Int,
    onUpdateConfig: (FilterConfig.() -> FilterConfig) -> Unit,
    onUpdateCloud: (CloudSettings.() -> CloudSettings) -> Unit,
    onRequestScope: () -> Unit,
    onOpenMarkedUsers: () -> Unit,
    onJumpToRules: () -> Unit,
) {
    val scroll = rememberScrollState()
    val colors = CouiPageDefaults.themeColors()
    val modeLabels = listOf("双引擎", "加权打分", "纯本地AI")
    val modeEntries = listOf(DetectionMode.HYBRID, DetectionMode.HEURISTIC_ONLY, DetectionMode.AI_ONLY)
    val selectedModeIndex = modeEntries.indexOf(config.detectionMode).coerceAtLeast(0)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .couiVerticalScroll(scroll)
            .padding(padding)
            .consumeWindowInsets(padding),
    ) {
        // Compact brand banner
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 10.dp)
                .clip(RoundedCornerShape(20.dp))
                .background(YubaguPalette.cardBg)
                .padding(16.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Image(
                    painter = painterResource(R.drawable.app_brand_icon),
                    contentDescription = null,
                    modifier = Modifier
                        .size(52.dp)
                        .clip(RoundedCornerShape(14.dp)),
                )
                Spacer(Modifier.width(14.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CouiStyledText(
                            text = stringResource(R.string.app_name),
                            fontSize = 18.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = YubaguPalette.textPrimary,
                        )
                        Spacer(Modifier.width(8.dp))
                        CouiStatusPill(
                            text = if (framework.connected) "已激活" else "未激活",
                            contentColor = if (framework.connected) YubaguPalette.success else YubaguPalette.danger,
                            containerColor = if (framework.connected) YubaguPalette.successBg else YubaguPalette.dangerBg,
                        )
                    }
                    Spacer(Modifier.height(3.dp))
                    CouiStyledText(
                        text = "v${BuildConfig.VERSION_NAME} · Xposed API 102",
                        fontSize = 12.5.sp,
                        color = YubaguPalette.textSecondary,
                    )
                }
            }
        }

        // Framework & scope
        Group(title = "运行环境") {
            Item(
                icon = {
                    CouiIcon(
                        modifier = Modifier.size(22.dp),
                        imageVector = CouiIcons.Filled.ShieldCheck,
                        contentDescription = null,
                        tint = if (framework.connected) YubaguPalette.success else YubaguPalette.danger,
                    )
                },
                summary = if (framework.subtitle.isNotBlank()) {
                    {
                        CouiText(
                            text = framework.subtitle,
                            kind = CouiTextKind.ItemSummary,
                            color = colors.summary,
                        )
                    }
                } else null,
            ) {
                CouiText(
                    text = framework.title,
                    kind = CouiTextKind.ItemTitle,
                    color = if (framework.connected) YubaguPalette.success else YubaguPalette.danger,
                )
            }
            if (framework.canRequestScope) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 16.dp, end = 16.dp, bottom = 14.dp),
                ) {
                    CouiButton(
                        modifier = Modifier.fillMaxWidth(),
                        onClick = onRequestScope,
                        style = CouiButtonStyle.Primary,
                    ) {
                        CouiText(
                            text = stringResource(R.string.btn_request_scope),
                            kind = CouiTextKind.Button,
                            maxLines = 1,
                        )
                    }
                }
            }
        }

        // Core controls
        Group(title = "核心控制") {
            CouiSwitchRow(
                title = "启用屏蔽鱼八股",
                checked = config.enabled,
                onCheckedChange = { checked -> onUpdateConfig { copy(enabled = checked) } },
            )
            Divider()
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
            ) {
                CouiText(
                    text = "识别引擎模式",
                    kind = CouiTextKind.ItemTitle,
                    color = colors.title,
                )
                Spacer(Modifier.height(10.dp))
                SegmentedControl(
                    modifier = Modifier.fillMaxWidth(),
                    labels = modeLabels,
                    selectedIndex = selectedModeIndex,
                    onSelected = { idx ->
                        val picked = modeEntries.getOrElse(idx) { DetectionMode.HYBRID }
                        onUpdateConfig { copy(detectionMode = picked) }
                    },
                )
            }
        }

        // Clean navigation rows (subtitles removed per screenshot 1 feedback!)
        Group(title = "名单与规则") {
            Item(
                icon = {
                    CouiIcon(
                        modifier = Modifier.size(22.dp),
                        imageVector = CouiIcons.Filled.ShieldUser,
                        contentDescription = null,
                        tint = YubaguPalette.accentBlue,
                    )
                },
                trailing = {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CouiText(
                            text = "共 $markedUserCount 人",
                            kind = CouiTextKind.ItemValue,
                            color = colors.summary,
                        )
                        Spacer(Modifier.width(4.dp))
                        CouiIcon(
                            modifier = Modifier.size(16.dp),
                            imageVector = CouiIcons.Filled.Next,
                            contentDescription = null,
                            tint = YubaguPalette.textSecondary,
                        )
                    }
                },
                onClick = onOpenMarkedUsers,
            ) {
                CouiText(
                    text = "已标记的 AI 用户",
                    kind = CouiTextKind.ItemTitle,
                    color = colors.title,
                )
            }
            Divider(startIndent = 56.dp)
            Item(
                icon = {
                    CouiIcon(
                        modifier = Modifier.size(22.dp),
                        imageVector = CouiIcons.Filled.SettingDetail,
                        contentDescription = null,
                        tint = YubaguPalette.accentBlue,
                    )
                },
                trailing = {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CouiText(
                            text = "用户名 ${config.customUsernames.size} · 词 ${config.customWords.size}",
                            kind = CouiTextKind.ItemValue,
                            color = colors.summary,
                        )
                        Spacer(Modifier.width(4.dp))
                        CouiIcon(
                            modifier = Modifier.size(16.dp),
                            imageVector = CouiIcons.Filled.Next,
                            contentDescription = null,
                            tint = YubaguPalette.textSecondary,
                        )
                    }
                },
                onClick = onJumpToRules,
            ) {
                CouiText(
                    text = "自定义屏蔽规则",
                    kind = CouiTextKind.ItemTitle,
                    color = colors.title,
                )
            }
        }

        Group(title = "共享名单") {
            CouiSwitchRow(
                title = "同步共享屏蔽名单",
                icon = CouiIcons.Filled.ShieldUser,
                checked = cloudSettings.syncEnabled,
                onCheckedChange = { checked -> onUpdateCloud { copy(syncEnabled = checked) } },
            )
            Divider(startIndent = 56.dp)
            CouiSwitchRow(
                title = "上报我标记的用户",
                icon = CouiIcons.Filled.Lab,
                checked = cloudSettings.uploadEnabled,
                onCheckedChange = { checked -> onUpdateCloud { copy(uploadEnabled = checked) } },
            )
            Divider(startIndent = 56.dp)
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 10.dp),
            ) {
                CouiTextField(
                    modifier = Modifier.fillMaxWidth(),
                    value = cloudSettings.publicListUrl,
                    onValueChange = { next -> onUpdateCloud { copy(publicListUrl = next) } },
                    placeholder = "公开 uids.txt 的 HTTPS 地址",
                )
                Spacer(Modifier.height(8.dp))
                CouiTextField(
                    modifier = Modifier.fillMaxWidth(),
                    value = cloudSettings.intakeUrl,
                    onValueChange = { next -> onUpdateCloud { copy(intakeUrl = next) } },
                    placeholder = "只写上报入口的 HTTPS 地址",
                )
            }
        }

        // Protection & diagnostics (clean, no filler subtitles or footer)
        Group(title = "保护与诊断") {
            CouiSwitchRow(
                title = "始终保留置顶评论",
                icon = CouiIcons.Filled.Lock,
                checked = config.protectPinned,
                onCheckedChange = { checked -> onUpdateConfig { copy(protectPinned = checked) } },
            )
            Divider(startIndent = 56.dp)
            CouiSwitchRow(
                title = "输出调试日志",
                icon = CouiIcons.Filled.Lab,
                checked = config.debugLog,
                onCheckedChange = { checked -> onUpdateConfig { copy(debugLog = checked) } },
            )
        }

        Spacer(Modifier.height(20.dp))
    }
}

@Composable
private fun RulesTab(
    padding: PaddingValues,
    config: FilterConfig,
    modelStatusText: String,
    modelInstalled: Boolean,
    onUpdateConfig: (FilterConfig.() -> FilterConfig) -> Unit,
) {
    val scroll = rememberScrollState()
    val colors = CouiPageDefaults.themeColors()
    val keyboard = LocalSoftwareKeyboardController.current
    val isDark = CouiTheme.isDark

    var heuristicDraft by remember(config.heuristicThreshold) {
        mutableFloatStateOf(
            ((config.heuristicThreshold * 2f).roundToInt() / 2f).coerceIn(1.5f, 7.5f),
        )
    }
    var aiDraft by remember(config.aiThreshold) {
        mutableFloatStateOf(
            (((config.aiThreshold * 100f) / 5f).roundToInt() * 5f).coerceIn(50f, 95f),
        )
    }
    var newUsername by remember { mutableStateOf("") }
    var newWord by remember { mutableStateOf("") }
    var newMentionKeyword by remember { mutableStateOf("") }

    val presets = HeuristicPreset.entries
    // Always reflect the closest preset rather than falling back to "均衡 3.0"
    val selectedPresetIndex = presets.indices.minByOrNull { idx ->
        abs(presets[idx].threshold - heuristicDraft)
    } ?: 1

    val subModes = SubReplyMode.entries
    val selectedSubModeIndex = subModes.indexOf(config.subReplyMode).coerceAtLeast(0)

    val isHeuristicActive = config.detectionMode != DetectionMode.AI_ONLY
    val isAiActive = config.detectionMode != DetectionMode.HEURISTIC_ONLY

    Column(
        modifier = Modifier
            .fillMaxSize()
            .couiVerticalScroll(scroll)
            .padding(padding)
            .consumeWindowInsets(padding),
    ) {
        // Method 1: Heuristic scorer (circled footer & filler summary removed!)
        Group(title = "方式一：多维加权打分引擎") {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    CouiText(
                        text = "拦截敏感度预设",
                        kind = CouiTextKind.ItemTitle,
                        color = if (isHeuristicActive) colors.title else colors.disabled,
                    )
                    CouiStatusPill(
                        text = if (isHeuristicActive) "生效中" else "未启用",
                        contentColor = if (isHeuristicActive) YubaguPalette.success else YubaguPalette.textSecondary,
                        containerColor = if (isHeuristicActive) YubaguPalette.successBg else YubaguPalette.subtleSurface,
                    )
                }
                Spacer(Modifier.height(10.dp))
                SegmentedControl(
                    modifier = Modifier.fillMaxWidth(),
                    labels = presets.map {
                        it.title.substringBefore("（") + " " + String.format(Locale.US, "%.1f", it.threshold)
                    },
                    selectedIndex = selectedPresetIndex,
                    enabled = isHeuristicActive,
                    onSelected = { idx ->
                        val next = presets[idx].threshold
                        heuristicDraft = next
                        onUpdateConfig { copy(heuristicThreshold = next) }
                    },
                )
                Spacer(Modifier.height(14.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    CouiStyledText(
                        text = "拦截分数阈值（越低越严格）",
                        fontSize = 13.5.sp,
                        color = if (isHeuristicActive) YubaguPalette.textPrimary else colors.disabled,
                    )
                    CouiStyledText(
                        text = String.format(Locale.US, "%.1f 分", heuristicDraft),
                        fontSize = 13.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = if (isHeuristicActive) YubaguPalette.accentBlue else colors.disabled,
                    )
                }
                CouiSlider(
                    modifier = Modifier
                        .fillMaxWidth()
                        .semantics { contentDescription = "拦截分数阈值" },
                    value = heuristicDraft,
                    onValueChange = { heuristicDraft = (it * 2f).roundToInt() / 2f },
                    valueRange = 1.5f..7.5f,
                    steps = 11,
                    enabled = isHeuristicActive,
                    dark = isDark,
                    onValueChangeFinished = {
                        onUpdateConfig { copy(heuristicThreshold = heuristicDraft) }
                    },
                )
            }
            Divider()
            CouiSwitchRow(
                title = "高赞热评保护（≥ 200 赞）",
                checked = config.highLikeProtect > 0,
                enabled = isHeuristicActive,
                onCheckedChange = { checked ->
                    onUpdateConfig { copy(highLikeProtect = if (checked) 200 else 0) }
                },
            )
        }

        // Method 2: Built-in local ONNX AI (clean compact status, no custom import, no filler footer)
        Group(title = "方式二：本地 ONNX AI 模型") {
            Item(
                icon = {
                    CouiIcon(
                        modifier = Modifier.size(22.dp),
                        imageVector = CouiIcons.Filled.AI,
                        contentDescription = null,
                        tint = if (modelInstalled && isAiActive) YubaguPalette.accentBlue else YubaguPalette.textSecondary,
                    )
                },
                summary = {
                    CouiText(
                        text = modelStatusText,
                        kind = CouiTextKind.ItemSummary,
                        color = if (modelInstalled) YubaguPalette.success else colors.summary,
                    )
                },
                trailing = {
                    Spacer(Modifier.width(8.dp))
                    CouiStatusPill(
                        text = if (isAiActive) "生效中" else "休眠中",
                        contentColor = if (isAiActive) YubaguPalette.success else YubaguPalette.textSecondary,
                        containerColor = if (isAiActive) YubaguPalette.successBg else YubaguPalette.subtleSurface,
                    )
                },
            ) {
                CouiText(
                    text = "内置语义模型",
                    kind = CouiTextKind.ItemTitle,
                    color = colors.title,
                )
            }
            Divider()
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    CouiStyledText(
                        text = "AI 拦截概率阈值",
                        fontSize = 13.5.sp,
                        color = if (isAiActive) YubaguPalette.textPrimary else colors.disabled,
                    )
                    CouiStyledText(
                        text = String.format(Locale.US, "%.0f%%", aiDraft),
                        fontSize = 13.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = if (isAiActive) YubaguPalette.accentBlue else colors.disabled,
                    )
                }
                CouiSlider(
                    modifier = Modifier
                        .fillMaxWidth()
                        .semantics { contentDescription = "AI 拦截概率阈值" },
                    value = aiDraft,
                    onValueChange = { aiDraft = ((it / 5f).roundToInt() * 5f).coerceIn(50f, 95f) },
                    valueRange = 50f..95f,
                    steps = 8,
                    enabled = isAiActive,
                    dark = isDark,
                    onValueChangeFinished = {
                        onUpdateConfig { copy(aiThreshold = aiDraft / 100f) }
                    },
                )
                if (config.detectionMode == DetectionMode.HYBRID) {
                    Spacer(Modifier.height(10.dp))
                    CouiStyledText(
                        text = "AI 复核范围",
                        fontSize = 13.sp,
                        color = YubaguPalette.textSecondary,
                    )
                    Spacer(Modifier.height(8.dp))
                    SegmentedControl(
                        modifier = Modifier.fillMaxWidth(),
                        labels = listOf("灰区精判", "广覆盖复核"),
                        selectedIndex = if (config.aiGrayMinScore <= -2.5f) 1 else 0,
                        onSelected = { idx ->
                            onUpdateConfig { copy(aiGrayMinScore = if (idx == 1) -4.0f else -1.8f) }
                        },
                    )
                }
            }
            Divider()
            CouiSwitchRow(
                title = "联合审核用户名与等级",
                checked = config.accountRiskEnabled,
                enabled = isAiActive,
                onCheckedChange = { checked -> onUpdateConfig { copy(accountRiskEnabled = checked) } },
            )
        }

        // Sub-reply strategy
        Group(title = "楼中楼处理方式") {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
            ) {
                SegmentedControl(
                    modifier = Modifier.fillMaxWidth(),
                    labels = subModes.map { it.title },
                    selectedIndex = selectedSubModeIndex,
                    onSelected = { idx ->
                        onUpdateConfig { copy(subReplyMode = subModes[idx]) }
                    },
                )
            }
        }

        // @mention filtering rules
        Group(title = "@ 提及拦截") {
            CouiSwitchRow(
                title = "智能 @ 拦截",
                summary = "仅 @ 人或被 @ 用户名命中关键词时屏蔽",
                checked = config.blockMentionSmart,
                onCheckedChange = { checked -> onUpdateConfig { copy(blockMentionSmart = checked) } },
            )
            Divider()
            CouiSwitchRow(
                title = "激进模式：含 @ 直接拦截",
                summary = "自动忽略楼中楼「回复 @某人 :」前缀",
                checked = config.blockAllMentions,
                onCheckedChange = { checked -> onUpdateConfig { copy(blockAllMentions = checked) } },
            )
            Divider()
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 4.dp, end = 12.dp, top = 4.dp, bottom = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CouiTextField(
                    modifier = Modifier.weight(1f),
                    value = newMentionKeyword,
                    onValueChange = { if (it.length <= FilterConfig.MAX_ENTRY_LEN) newMentionKeyword = it },
                    placeholder = "输入 @ 用户名关键词",
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(
                        onDone = {
                            val word = newMentionKeyword.trim().removePrefix("@")
                            if (word.isNotEmpty()) {
                                keyboard?.hide()
                                onUpdateConfig { copy(mentionKeywords = mentionKeywords + word) }
                                newMentionKeyword = ""
                            }
                        },
                    ),
                )
                Spacer(Modifier.width(8.dp))
                CouiButton(
                    modifier = Modifier.widthIn(min = 72.dp),
                    onClick = {
                        val word = newMentionKeyword.trim().removePrefix("@")
                        if (word.isNotEmpty()) {
                            keyboard?.hide()
                            onUpdateConfig { copy(mentionKeywords = mentionKeywords + word) }
                            newMentionKeyword = ""
                        }
                    },
                    enabled = newMentionKeyword.trim().removePrefix("@").isNotEmpty(),
                    style = CouiButtonStyle.Primary,
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                ) {
                    CouiStyledText(text = "添加", fontSize = 14.sp, fontWeight = FontWeight.Medium, maxLines = 1)
                }
            }
            Divider()
            CouiRemovableChipFlow(
                items = config.mentionKeywords,
                emptyText = "未单独添加（同步复用自定义屏蔽用户名）",
                onRemove = { target ->
                    onUpdateConfig { copy(mentionKeywords = mentionKeywords.filterNot { it == target }) }
                },
            )
        }

        // Custom usernames
        Group(title = "自定义屏蔽用户名（${config.customUsernames.size} / ${FilterConfig.MAX_ENTRIES}）") {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 4.dp, end = 12.dp, top = 4.dp, bottom = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CouiTextField(
                    modifier = Modifier.weight(1f),
                    value = newUsername,
                    onValueChange = { if (it.length <= FilterConfig.MAX_ENTRY_LEN) newUsername = it },
                    placeholder = "输入用户名关键词",
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(
                        onDone = {
                            val word = newUsername.trim()
                            if (word.isNotEmpty()) {
                                keyboard?.hide()
                                onUpdateConfig { copy(customUsernames = customUsernames + word) }
                                newUsername = ""
                            }
                        },
                    ),
                )
                Spacer(Modifier.width(8.dp))
                CouiButton(
                    modifier = Modifier.widthIn(min = 72.dp),
                    onClick = {
                        val word = newUsername.trim()
                        if (word.isNotEmpty()) {
                            keyboard?.hide()
                            onUpdateConfig { copy(customUsernames = customUsernames + word) }
                            newUsername = ""
                        }
                    },
                    enabled = newUsername.isNotBlank(),
                    style = CouiButtonStyle.Primary,
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                ) {
                    CouiStyledText(text = "添加", fontSize = 14.sp, fontWeight = FontWeight.Medium, maxLines = 1)
                }
            }
            Divider()
            CouiRemovableChipFlow(
                items = config.customUsernames,
                emptyText = "暂无",
                onRemove = { target ->
                    onUpdateConfig { copy(customUsernames = customUsernames.filterNot { it == target }) }
                },
            )
        }

        // Custom keywords
        Group(title = "自定义屏蔽词（${config.customWords.size} / ${FilterConfig.MAX_ENTRIES}）") {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 4.dp, end = 12.dp, top = 4.dp, bottom = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CouiTextField(
                    modifier = Modifier.weight(1f),
                    value = newWord,
                    onValueChange = { if (it.length <= FilterConfig.MAX_ENTRY_LEN) newWord = it },
                    placeholder = "输入屏蔽词",
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(
                        onDone = {
                            val word = newWord.trim()
                            if (word.isNotEmpty()) {
                                keyboard?.hide()
                                onUpdateConfig { copy(customWords = customWords + word) }
                                newWord = ""
                            }
                        },
                    ),
                )
                Spacer(Modifier.width(8.dp))
                CouiButton(
                    modifier = Modifier.widthIn(min = 72.dp),
                    onClick = {
                        val word = newWord.trim()
                        if (word.isNotEmpty()) {
                            keyboard?.hide()
                            onUpdateConfig { copy(customWords = customWords + word) }
                            newWord = ""
                        }
                    },
                    enabled = newWord.isNotBlank(),
                    style = CouiButtonStyle.Primary,
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                ) {
                    CouiStyledText(text = "添加", fontSize = 14.sp, fontWeight = FontWeight.Medium, maxLines = 1)
                }
            }
            Divider()
            CouiRemovableChipFlow(
                items = config.customWords,
                emptyText = "暂无",
                onRemove = { target ->
                    onUpdateConfig { copy(customWords = customWords.filterNot { it == target }) }
                },
            )
        }

        Spacer(Modifier.height(20.dp))
    }
}

@Composable
private fun SandboxTab(
    padding: PaddingValues,
    config: FilterConfig,
    sandbox: SandboxUiState,
    onRunSandbox: (String, Int, String) -> Unit,
) {
    val scroll = rememberScrollState()
    val keyboard = LocalSoftwareKeyboardController.current

    var author by remember { mutableStateOf("") }
    var selectedLevel by remember { mutableIntStateOf(-1) }
    var message by remember { mutableStateOf("") }
    val levels = listOf(-1 to "未知", 1 to "Lv1", 2 to "Lv2", 3 to "Lv3", 4 to "Lv4", 5 to "Lv5", 6 to "Lv6")

    val headlineColor = when (sandbox.verdict) {
        SandboxVerdict.BLOCKED -> YubaguPalette.danger
        SandboxVerdict.REVIEWING -> YubaguPalette.warning
        SandboxVerdict.ALLOWED -> YubaguPalette.success
        SandboxVerdict.DEGRADED, SandboxVerdict.NONE -> YubaguPalette.textSecondary
    }
    val badgeBg = when (sandbox.verdict) {
        SandboxVerdict.BLOCKED -> YubaguPalette.dangerBg
        SandboxVerdict.REVIEWING -> YubaguPalette.warningBg
        SandboxVerdict.ALLOWED -> YubaguPalette.successBg
        SandboxVerdict.DEGRADED, SandboxVerdict.NONE -> YubaguPalette.subtleSurface
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .couiVerticalScroll(scroll)
            .padding(padding)
            .consumeWindowInsets(padding),
    ) {
        Group(title = "模拟评论输入") {
            CouiTextField(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 2.dp),
                value = author,
                onValueChange = { author = it },
                title = "账号昵称",
                placeholder = "例如：阿彬家的大肥鱼",
            )
            Divider()
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
            ) {
                CouiStyledText(
                    text = "账号等级",
                    fontSize = 13.sp,
                    color = YubaguPalette.textSecondary,
                )
                Spacer(Modifier.height(8.dp))
                @OptIn(ExperimentalLayoutApi::class)
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    for ((lv, label) in levels) {
                        val active = lv == selectedLevel
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(50))
                                .background(if (active) YubaguPalette.accentBlue else YubaguPalette.subtleSurface)
                                .border(
                                    width = 0.5.dp,
                                    color = if (active) YubaguPalette.accentBlue else YubaguPalette.subtleBorder,
                                    shape = RoundedCornerShape(50),
                                )
                                .clickable { selectedLevel = lv }
                                .padding(horizontal = 12.dp, vertical = 6.dp),
                        ) {
                            CouiStyledText(
                                text = label,
                                color = if (active) Color.White else YubaguPalette.textPrimary,
                                fontSize = 13.sp,
                                fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                                maxLines = 1,
                            )
                        }
                    }
                }
            }
            Divider()
            CouiTextField(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 2.dp),
                value = message,
                onValueChange = { message = it },
                title = "评论正文",
                placeholder = "粘贴评论正文...",
                minLines = 3,
                maxLines = 6,
            )
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 14.dp),
        ) {
            CouiButton(
                modifier = Modifier.fillMaxWidth(),
                onClick = {
                    keyboard?.hide()
                    onRunSandbox(author, selectedLevel, message)
                },
                enabled = message.isNotBlank() || author.isNotBlank(),
                style = CouiButtonStyle.Primary,
                contentPadding = PaddingValues(vertical = 12.dp),
            ) {
                CouiText(
                    text = "开始测试",
                    kind = CouiTextKind.Button,
                    maxLines = 1,
                )
            }
        }

        Group(title = "判定结果") {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    CouiStyledText(
                        text = sandbox.headline,
                        color = headlineColor,
                        fontSize = 15.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.weight(1f),
                    )
                    sandbox.badgeText?.let { badge ->
                        Spacer(Modifier.width(8.dp))
                        CouiStatusPill(
                            text = badge,
                            contentColor = headlineColor,
                            containerColor = badgeBg,
                        )
                    }
                }

                if (sandbox.detailLines.isNotEmpty()) {
                    Spacer(Modifier.height(10.dp))
                    sandbox.detailLines.forEachIndexed { idx, line ->
                        if (idx > 0) Spacer(Modifier.height(4.dp))
                        CouiStyledText(
                            text = line,
                            fontSize = 12.5.sp,
                            color = YubaguPalette.textSecondary,
                            lineHeight = 18.sp,
                        )
                    }
                }

                sandbox.aiStatusLine?.let { aiLine ->
                    Spacer(Modifier.height(10.dp))
                    CouiNoteBox(text = aiLine)
                }
            }
        }

        Spacer(Modifier.height(20.dp))
    }
}
