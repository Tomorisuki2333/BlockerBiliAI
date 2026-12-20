package io.github.tomorisuki2333.blockerai.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.itos.coui.button.Button as CouiButton
import com.itos.coui.button.CouiButtonDefaults
import com.itos.coui.button.CouiButtonStyle
import com.itos.coui.dialog.CouiDialogAction
import com.itos.coui.dialog.CouiDialogActionStyle
import com.itos.coui.dialog.CouiDialogDefaults
import com.itos.coui.dialog.Dialog as CouiDialog
import com.itos.coui.icon.Icon as CouiIcon
import com.itos.coui.icons.CouiIcons
import com.itos.coui.layout.CouiPageDefaults
import com.itos.coui.layout.Divider
import com.itos.coui.layout.Group
import com.itos.coui.layout.Item
import com.itos.coui.layout.Scaffold as CouiScaffold
import com.itos.coui.layout.rememberCouiImeInsets
import com.itos.coui.menu.rememberCouiWindowBackdrop
import com.itos.coui.text.CouiTextKind
import com.itos.coui.text.Text as CouiText
import com.itos.coui.textfield.TextField as CouiTextField
import com.itos.coui.theme.CouiTheme
import com.itos.coui.topappbar.TopAppBar as CouiTopAppBar
import io.github.tomorisuki2333.blockerai.ai.CloudBlockSnapshot
import io.github.tomorisuki2333.blockerai.ai.MarkedAiUser
import io.github.tomorisuki2333.blockerai.ai.MarkedAiUserStore
import io.github.tomorisuki2333.blockerai.ai.RemoteAiClient
import io.github.tomorisuki2333.blockerai.cloud.CloudSyncStatus
import java.util.concurrent.Executors

/**
 * Dedicated secondary COUI-Kit page for viewing and managing locally marked AI users.
 * Follows system Light / Dark mode automatically.
 */
class MarkedUsersActivity : ComponentActivity() {

    private val ioExecutor = Executors.newSingleThreadExecutor()
    private val localAiClient by lazy { RemoteAiClient(applicationContext, isHostProcess = false) }

    private var usersState by mutableStateOf<List<MarkedAiUser>>(emptyList())
    private var sharedOnlyState by mutableStateOf<List<Long>>(emptyList())
    private var uploadStatusState by mutableStateOf<Map<Long, String>>(emptyMap())
    private var loadingState by mutableStateOf(true)
    private var busyState by mutableStateOf(false)
    private var syncingState by mutableStateOf(false)
    private var hasShownAutoSyncToast = false
    private val mainHandler = Handler(Looper.getMainLooper())
    private val autoSyncRefreshRunnable = Runnable { refreshUsers() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableCouiEdgeToEdge()

        setContent {
            YubaguCouiRoot {
                MarkedUsersScreen(
                    users = usersState,
                    sharedOnly = sharedOnlyState,
                    uploadStatus = uploadStatusState,
                    isLoading = loadingState,
                    isBusy = busyState,
                    isSyncing = syncingState,
                    onBack = { finish() },
                    onManualSync = { manualSync() },
                    onAddUid = { raw -> markUserByUid(raw) },
                    onUnmark = { user -> unmarkUser(user) },
                    onOptOutShared = { mid -> optOutShared(mid) },
                    onCopySamples = { copySamplesToClipboard() },
                    onClearAll = { clearAllUsers() },
                )
            }
        }

        refreshUsers()
    }

    override fun onResume() {
        super.onResume()
        refreshUsers()
    }

    override fun onDestroy() {
        mainHandler.removeCallbacks(autoSyncRefreshRunnable)
        ioExecutor.shutdownNow()
        super.onDestroy()
    }

    private data class PreparedSnapshot(
        val localUsers: List<MarkedAiUser>,
        val sharedOnly: List<Long>,
        val uploadStatus: Map<Long, String>,
        val isSyncing: Boolean
    )

    private fun prepareSnapshot(snapshot: CloudBlockSnapshot): PreparedSnapshot {
        val localIds = snapshot.localUsers.mapTo(HashSet(snapshot.localUsers.size * 2)) { it.mid }
        val optOut = snapshot.optOutUids.toHashSet()
        val sharedOnly = if (snapshot.syncEnabled) {
            snapshot.sharedUids.filter { it !in localIds && it !in optOut }
        } else {
            emptyList()
        }
        return PreparedSnapshot(
            localUsers = snapshot.localUsers,
            sharedOnly = sharedOnly,
            uploadStatus = parseStatusMap(snapshot.uploadStatusJson),
            isSyncing = snapshot.isSyncing
        )
    }

    private fun applyPrepared(prepared: PreparedSnapshot) {
        usersState = prepared.localUsers
        sharedOnlyState = prepared.sharedOnly
        uploadStatusState = prepared.uploadStatus
    }

    private fun refreshUsers() {
        ioExecutor.execute {
            val snapshot = localAiClient.fetchCloudSnapshot(timeoutMs = 3000L)
            val prepared = snapshot?.let(::prepareSnapshot)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                loadingState = false
                if (prepared != null) {
                    applyPrepared(prepared)
                    if (prepared.isSyncing && !syncingState) {
                        if (!hasShownAutoSyncToast) {
                            hasShownAutoSyncToast = true
                            Toast.makeText(this, "正在拉取云端名单...", Toast.LENGTH_SHORT).show()
                        }
                        mainHandler.removeCallbacks(autoSyncRefreshRunnable)
                        mainHandler.postDelayed(autoSyncRefreshRunnable, 2500L)
                    }
                }
            }
        }
    }

    private fun manualSync() {
        if (syncingState || busyState) return
        syncingState = true
        mainHandler.removeCallbacks(autoSyncRefreshRunnable)
        Toast.makeText(this, "正在拉取云端名单...", Toast.LENGTH_SHORT).show()
        ioExecutor.execute {
            val result = localAiClient.syncCloudBlocklist(timeoutMs = 15_000L)
            val prepared = result?.snapshot?.let(::prepareSnapshot)
            runOnUiThread {
                syncingState = false
                if (isFinishing || isDestroyed) return@runOnUiThread
                loadingState = false
                if (result == null || prepared == null) {
                    Toast.makeText(this, "同步失败，请重试", Toast.LENGTH_SHORT).show()
                    return@runOnUiThread
                }
                applyPrepared(prepared)
                val msg = when (result.status) {
                    CloudSyncStatus.UPDATED -> "同步成功，云端共 ${result.sharedCount} 人"
                    CloudSyncStatus.NOT_MODIFIED -> "云端名单已是最新，共 ${result.sharedCount} 人"
                    CloudSyncStatus.DISABLED -> "未开启共享名单同步"
                    CloudSyncStatus.FAILED -> "同步失败，请检查网络"
                }
                Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun markUserByUid(raw: String) {
        val mid = raw.trim().toLongOrNull()
        if (mid == null || mid <= 0L) {
            Toast.makeText(this, "请输入有效的数字 UID", Toast.LENGTH_SHORT).show()
            return
        }
        busyState = true
        ioExecutor.execute {
            val ok = localAiClient.markAiUser(mid, "UID:$mid", "") != null
            runOnUiThread {
                busyState = false
                if (isFinishing || isDestroyed) return@runOnUiThread
                if (ok) {
                    Toast.makeText(this, "已屏蔽 UID:$mid", Toast.LENGTH_SHORT).show()
                    refreshUsers()
                } else {
                    Toast.makeText(this, "保存失败，请重试", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    private fun unmarkUser(user: MarkedAiUser) {
        busyState = true
        ioExecutor.execute {
            localAiClient.unmarkAiUser(user.mid)
            runOnUiThread {
                busyState = false
                if (isFinishing || isDestroyed) return@runOnUiThread
                Toast.makeText(this, "已取消本机标记「${user.authorName}」", Toast.LENGTH_SHORT).show()
                refreshUsers()
            }
        }
    }

    private fun optOutShared(mid: Long) {
        busyState = true
        ioExecutor.execute {
            localAiClient.optOutSharedUser(mid)
            runOnUiThread {
                busyState = false
                if (isFinishing || isDestroyed) return@runOnUiThread
                Toast.makeText(this, "已在本机排除 UID:$mid", Toast.LENGTH_SHORT).show()
                refreshUsers()
            }
        }
    }

    private fun parseStatusMap(raw: String): Map<Long, String> {
        if (raw.isBlank()) return emptyMap()
        val out = LinkedHashMap<Long, String>()
        val regex = Regex("\"(\\d+)\":\"([^\"]+)\"")
        for (match in regex.findAll(raw)) {
            val mid = match.groupValues[1].toLongOrNull() ?: continue
            out[mid] = match.groupValues[2]
        }
        return out
    }

    private fun clearAllUsers() {
        busyState = true
        ioExecutor.execute {
            localAiClient.clearMarkedAiUsers()
            runOnUiThread {
                busyState = false
                if (isFinishing || isDestroyed) return@runOnUiThread
                Toast.makeText(this, "已清空本机标记", Toast.LENGTH_SHORT).show()
                refreshUsers()
            }
        }
    }

    private fun copySamplesToClipboard() {
        val jsonl = MarkedAiUserStore.exportAsTrainingJsonl(usersState)
        if (jsonl.isBlank()) {
            Toast.makeText(this, "暂无可导出的评论样本", Toast.LENGTH_SHORT).show()
            return
        }
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("yubagu_marked_ai_samples", jsonl))
        val lineCount = jsonl.lines().count { it.isNotBlank() }
        Toast.makeText(this, "已复制 $lineCount 条样本（JSONL）", Toast.LENGTH_SHORT).show()
    }
}

@Composable
private fun MarkedUsersScreen(
    users: List<MarkedAiUser>,
    sharedOnly: List<Long>,
    uploadStatus: Map<Long, String>,
    isLoading: Boolean,
    isBusy: Boolean,
    isSyncing: Boolean,
    onBack: () -> Unit,
    onManualSync: () -> Unit,
    onAddUid: (String) -> Unit,
    onUnmark: (MarkedAiUser) -> Unit,
    onOptOutShared: (Long) -> Unit,
    onCopySamples: () -> Unit,
    onClearAll: () -> Unit,
) {
    val keyboard = LocalSoftwareKeyboardController.current
    var uidText by remember { mutableStateOf("") }
    var showClearDialog by remember { mutableStateOf(false) }
    val hasUsers = users.isNotEmpty() || sharedOnly.isNotEmpty()
    val hasSamples = users.any { it.sampleMessage.isNotBlank() }
    val colors = CouiPageDefaults.themeColors()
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
                        CouiText(
                            text = "已标记的 AI 用户",
                            kind = CouiTextKind.TopBar,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    },
                    navigationIcon = { CouiTopBackButton(onClick = onBack) },
                )
            },
            containerColor = YubaguPalette.pageBg,
        ) { padding ->
            LazyColumn(
                modifier = Modifier
                    .fillMaxSize()
                    .consumeWindowInsets(padding),
                contentPadding = PaddingValues(
                    top = padding.calculateTopPadding() + 4.dp,
                    bottom = padding.calculateBottomPadding() + 28.dp,
                ),
            ) {
                item(key = "add_uid") {
                    Group(title = "手动添加屏蔽") {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(start = 4.dp, end = 12.dp, top = 4.dp, bottom = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            CouiTextField(
                                modifier = Modifier.weight(1f),
                                value = uidText,
                                onValueChange = { next ->
                                    if (next.all { it.isDigit() } && next.length <= 20) {
                                        uidText = next
                                    }
                                },
                                enabled = !isBusy,
                                placeholder = "输入数字 UID",
                                keyboardOptions = KeyboardOptions(
                                    keyboardType = KeyboardType.Number,
                                    imeAction = ImeAction.Done,
                                ),
                                keyboardActions = KeyboardActions(
                                    onDone = {
                                        if (uidText.isNotBlank()) {
                                            keyboard?.hide()
                                            onAddUid(uidText)
                                            uidText = ""
                                        }
                                    },
                                ),
                            )
                            Spacer(Modifier.width(8.dp))
                            CouiButton(
                                modifier = Modifier.widthIn(min = 76.dp),
                                onClick = {
                                    keyboard?.hide()
                                    onAddUid(uidText)
                                    uidText = ""
                                },
                                enabled = uidText.isNotBlank() && !isBusy,
                                style = CouiButtonStyle.Primary,
                                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                            ) {
                                CouiStyledText(
                                    text = "屏蔽",
                                    fontSize = 14.sp,
                                    fontWeight = FontWeight.Medium,
                                    maxLines = 1,
                                )
                            }
                        }
                    }
                }

                item(key = "actions") {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 14.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        CouiButton(
                            modifier = Modifier.weight(0.88f),
                            onClick = onManualSync,
                            enabled = !isBusy && !isSyncing,
                            dark = isDark,
                            style = CouiButtonStyle.Secondary,
                            colors = CouiButtonDefaults.secondaryColors(dark = isDark).copy(
                                content = YubaguPalette.accentBlue,
                                disabledContent = YubaguPalette.accentBlue.copy(alpha = 0.35f),
                            ),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
                        ) {
                            CouiStyledText(
                                text = if (isSyncing) "同步中..." else "手动同步",
                                fontSize = 13.5.sp,
                                fontWeight = FontWeight.Medium,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        CouiButton(
                            modifier = Modifier.weight(1.1f),
                            onClick = onCopySamples,
                            enabled = hasSamples && !isBusy,
                            style = CouiButtonStyle.Secondary,
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
                        ) {
                            CouiStyledText(
                                text = "复制样本(JSONL)",
                                fontSize = 13.5.sp,
                                fontWeight = FontWeight.Medium,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        CouiDangerOutlineButton(
                            modifier = Modifier.weight(0.82f),
                            text = "清空全部",
                            enabled = hasUsers && !isBusy,
                            onClick = { showClearDialog = true },
                        )
                    }
                }

                if (isLoading) {
                    item(key = "loading") {
                        Group(title = "屏蔽名单") {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(vertical = 36.dp),
                                contentAlignment = Alignment.Center,
                            ) {
                                CouiText(
                                    text = "读取中...",
                                    kind = CouiTextKind.ItemSummary,
                                    color = YubaguPalette.textSecondary,
                                )
                            }
                        }
                    }
                } else if (!hasUsers) {
                    item(key = "empty") {
                        Group(title = "屏蔽名单 · 0 人") {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 24.dp, vertical = 40.dp),
                                horizontalAlignment = Alignment.CenterHorizontally,
                            ) {
                                Box(
                                    modifier = Modifier
                                        .size(56.dp)
                                        .clip(CircleShape)
                                        .background(YubaguPalette.softBlueBg),
                                    contentAlignment = Alignment.Center,
                                ) {
                                    CouiIcon(
                                        modifier = Modifier.size(28.dp),
                                        imageVector = CouiIcons.Filled.ShieldUser,
                                        contentDescription = null,
                                        tint = YubaguPalette.accentBlue,
                                    )
                                }
                                Spacer(Modifier.height(14.dp))
                                CouiText(
                                    text = "暂无已标记的 AI 用户",
                                    kind = CouiTextKind.ItemTitle,
                                    color = YubaguPalette.textPrimary,
                                )
                            }
                        }
                    }
                } else {
                    val totalCount = users.size + sharedOnly.size
                    item(key = "list_header") {
                        CouiText(
                            modifier = Modifier.padding(start = 28.dp, end = 28.dp, top = 8.dp, bottom = 8.dp),
                            text = "屏蔽名单 · 共 $totalCount 人",
                            kind = CouiTextKind.ItemSummary,
                            color = colors.summary,
                        )
                    }
                    itemsIndexed(
                        items = users,
                        key = { _, user -> "local_${user.mid}" },
                    ) { index, user ->
                        MarkedUserCardRow(globalIndex = index, totalCount = totalCount) {
                            Item(
                                summary = {
                                    Column {
                                        CouiText(
                                            text = "UID: ${user.mid}",
                                            kind = CouiTextKind.ItemSummary,
                                            color = YubaguPalette.accentBlue,
                                        )
                                        if (user.sampleMessage.isNotBlank()) {
                                            Spacer(Modifier.height(2.dp))
                                            CouiText(
                                                text = user.sampleMessage.replace('\n', ' '),
                                                kind = CouiTextKind.ItemSummary,
                                                color = colors.summary,
                                                maxLines = 2,
                                                overflow = TextOverflow.Ellipsis,
                                            )
                                        }
                                        val status = uploadStatus[user.mid]
                                        if (!status.isNullOrBlank()) {
                                            Spacer(Modifier.height(2.dp))
                                            CouiText(
                                                text = status,
                                                kind = CouiTextKind.ItemSummary,
                                                color = YubaguPalette.textSecondary,
                                                maxLines = 1,
                                            )
                                        }
                                    }
                                },
                                trailing = {
                                    Spacer(Modifier.width(8.dp))
                                    CouiButton(
                                        onClick = { onUnmark(user) },
                                        enabled = !isBusy,
                                        dark = isDark,
                                        style = CouiButtonStyle.Secondary,
                                        colors = CouiButtonDefaults.secondaryColors(dark = isDark).copy(
                                            content = YubaguPalette.accentBlue,
                                            disabledContent = YubaguPalette.accentBlue.copy(alpha = 0.35f),
                                        ),
                                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                                    ) {
                                        CouiStyledText(
                                            text = "解除",
                                            fontSize = 13.sp,
                                            fontWeight = FontWeight.Medium,
                                            maxLines = 1,
                                        )
                                    }
                                },
                            ) {
                                CouiText(
                                    text = user.authorName.ifBlank { "UID:${user.mid}" },
                                    kind = CouiTextKind.ItemTitle,
                                    color = colors.title,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                    itemsIndexed(
                        items = sharedOnly,
                        key = { _, mid -> "shared_$mid" },
                    ) { index, mid ->
                        MarkedUserCardRow(globalIndex = users.size + index, totalCount = totalCount) {
                            Item(
                                summary = {
                                    CouiText(
                                        text = "来自共享名单",
                                        kind = CouiTextKind.ItemSummary,
                                        color = YubaguPalette.textSecondary,
                                    )
                                },
                                trailing = {
                                    Spacer(Modifier.width(8.dp))
                                    CouiButton(
                                        onClick = { onOptOutShared(mid) },
                                        enabled = !isBusy,
                                        dark = isDark,
                                        style = CouiButtonStyle.Secondary,
                                        colors = CouiButtonDefaults.secondaryColors(dark = isDark).copy(
                                            content = YubaguPalette.accentBlue,
                                            disabledContent = YubaguPalette.accentBlue.copy(alpha = 0.35f),
                                        ),
                                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                                    ) {
                                        CouiStyledText(
                                            text = "本机排除",
                                            fontSize = 13.sp,
                                            fontWeight = FontWeight.Medium,
                                            maxLines = 1,
                                        )
                                    }
                                },
                            ) {
                                CouiText(
                                    text = "UID:$mid",
                                    kind = CouiTextKind.ItemTitle,
                                    color = colors.title,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    val backdrop = rememberCouiWindowBackdrop()
    val dialogMaterial = if (CouiDialogDefaults.isMaterialSupported() && backdrop != null) {
        CouiDialogDefaults.material(dark = isDark)
    } else {
        null
    }
    CouiDialog(
        visible = showClearDialog,
        onDismissRequest = { showClearDialog = false },
        title = "清空已标记 AI 用户？",
        message = "只清空本机标记，不会关闭共享名单同步。",
        dark = isDark,
        confirmAction = CouiDialogAction(
            text = "清空",
            onClick = {
                showClearDialog = false
                onClearAll()
            },
            style = CouiDialogActionStyle.Primary,
            colors = CouiDialogDefaults.primaryActionColors(YubaguPalette.danger),
        ),
        dismissAction = CouiDialogAction(
            text = "取消",
            onClick = { showClearDialog = false },
        ),
        material = dialogMaterial,
        backdrop = backdrop,
    )
}

@Composable
private fun MarkedUserCardRow(
    globalIndex: Int,
    totalCount: Int,
    content: @Composable () -> Unit,
) {
    val shape = when {
        totalCount <= 1 -> RoundedCornerShape(20.dp)
        globalIndex == 0 -> RoundedCornerShape(topStart = 20.dp, topEnd = 20.dp)
        globalIndex == totalCount - 1 -> RoundedCornerShape(bottomStart = 20.dp, bottomEnd = 20.dp)
        else -> RectangleShape
    }
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp)
            .clip(shape)
            .background(YubaguPalette.cardBg),
    ) {
        if (globalIndex > 0) {
            Divider()
        }
        content()
    }
}
