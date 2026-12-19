package io.github.tomorisuki2333.blockerai.ui

import android.graphics.Color as AndroidColor
import android.os.Build
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.itos.coui.button.Button as CouiButton
import com.itos.coui.button.CouiButtonDefaults
import com.itos.coui.button.CouiButtonStyle
import com.itos.coui.effect.couiButtonFeedback
import com.itos.coui.icon.Icon as CouiIcon
import com.itos.coui.icons.CouiIcons
import com.itos.coui.input.CouiHapticFeedback
import com.itos.coui.input.performCouiHapticFeedback
import com.itos.coui.layout.CouiPageDefaults
import com.itos.coui.layout.Item
import com.itos.coui.menu.ProvideCouiMenuBackdrop
import com.itos.coui.navigation.CouiNavigationItem
import com.itos.coui.switch.Switch as CouiSwitch
import com.itos.coui.text.CouiTextKind
import com.itos.coui.text.Text as CouiText
import com.itos.coui.theme.CouiColor
import com.itos.coui.theme.CouiPresets
import com.itos.coui.theme.CouiTheme
import com.itos.coui.topappbar.TopAppBarButton

internal object YubaguPalette {
    val accentBlue: Color
        @Composable get() = if (CouiTheme.isDark) CouiColor.Night.BLUE else CouiColor.Day.BLUE

    val softBlueBg: Color
        @Composable get() = if (CouiTheme.isDark) Color(0xFF142A47) else Color(0xFFEAF4FF)

    val pageBg: Color
        @Composable get() = CouiTheme.colorScheme.background

    val cardBg: Color
        @Composable get() = CouiTheme.colorScheme.card

    val subtleSurface: Color
        @Composable get() = if (CouiTheme.isDark) Color(0xFF262629) else Color(0xFFF5F6F8)

    val subtleBorder: Color
        @Composable get() = if (CouiTheme.isDark) Color(0x28FFFFFF) else Color(0x1F000000)

    val textPrimary: Color
        @Composable get() = CouiTheme.colorScheme.onSurface

    val textSecondary: Color
        @Composable get() = CouiTheme.colorScheme.onSurfaceVariant

    val success: Color
        @Composable get() = if (CouiTheme.isDark) Color(0xFF34D058) else Color(0xFF16A34A)

    val successBg: Color
        @Composable get() = if (CouiTheme.isDark) Color(0xFF102A1A) else Color(0xFFE8F8EE)

    val warning: Color
        @Composable get() = if (CouiTheme.isDark) Color(0xFFF5A623) else Color(0xFFD97706)

    val warningBg: Color
        @Composable get() = if (CouiTheme.isDark) Color(0xFF2F2310) else Color(0xFFFFF4E5)

    val danger: Color
        @Composable get() = if (CouiTheme.isDark) Color(0xFFFF5C52) else Color(0xFFDC2626)

    val dangerBg: Color
        @Composable get() = if (CouiTheme.isDark) Color(0xFF321616) else Color(0xFFFEECEC)
}

internal fun ComponentActivity.enableCouiEdgeToEdge() {
    enableEdgeToEdge(
        statusBarStyle = SystemBarStyle.auto(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT),
        navigationBarStyle = SystemBarStyle.auto(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT),
    )
}

/**
 * Follows the system Dark / Light theme using official COUI-Kit Light & Dark presets
 * and provides a window-level backdrop source for blurred Dialogs and Menus.
 */
@Composable
internal fun YubaguCouiRoot(content: @Composable () -> Unit) {
    val isDark = isSystemInDarkTheme()
    val scheme = if (isDark) CouiPresets.Dark else CouiPresets.Light
    CouiTheme(darkTheme = isDark, colorScheme = scheme) {
        ProvideCouiMenuBackdrop {
            Box(modifier = Modifier.background(scheme.background)) {
                content()
            }
        }
    }
}

@Composable
internal fun CouiSwitchRow(
    title: String,
    summary: String? = null,
    checked: Boolean,
    enabled: Boolean = true,
    icon: ImageVector? = null,
    iconTint: Color = YubaguPalette.accentBlue,
    onCheckedChange: (Boolean) -> Unit,
) {
    val isDark = CouiTheme.isDark
    val colors = CouiPageDefaults.themeColors()
    val view = LocalView.current
    val source = remember { MutableInteractionSource() }
    Item(
        modifier = Modifier
            .couiButtonFeedback(dark = isDark, interactionSource = source, enabled = enabled, list = true)
            .toggleable(
                value = checked,
                interactionSource = source,
                indication = null,
                enabled = enabled,
                role = Role.Switch,
            ) { target ->
                view.performCouiHapticFeedback(CouiHapticFeedback.Switch)
                onCheckedChange(target)
            },
        icon = icon?.let {
            {
                CouiIcon(
                    modifier = Modifier.size(22.dp),
                    imageVector = it,
                    contentDescription = null,
                    tint = if (enabled) iconTint else colors.disabled,
                )
            }
        },
        summary = summary?.takeIf { it.isNotBlank() }?.let {
            {
                CouiText(
                    text = it,
                    kind = CouiTextKind.ItemSummary,
                    color = if (enabled) colors.summary else colors.disabled,
                )
            }
        },
        trailing = {
            CouiSwitch(
                checked = checked,
                onCheckedChange = null,
                onDragCheckedChange = onCheckedChange,
                interactionSource = source,
                enabled = enabled,
                dark = isDark,
            )
        },
        enabled = enabled,
        dark = isDark,
    ) {
        CouiText(
            text = title,
            kind = CouiTextKind.ItemTitle,
            color = if (enabled) colors.title else colors.disabled,
        )
    }
}

@Composable
internal fun CouiStyledText(
    text: String,
    modifier: Modifier = Modifier,
    color: Color = Color.Unspecified,
    fontSize: TextUnit = 14.sp,
    fontWeight: FontWeight = FontWeight.Normal,
    lineHeight: TextUnit = TextUnit.Unspecified,
    maxLines: Int = Int.MAX_VALUE,
    overflow: TextOverflow = TextOverflow.Clip,
) {
    val resolvedColor = if (color == Color.Unspecified) CouiTheme.contentColor else color
    BasicText(
        text = text,
        modifier = modifier,
        style = TextStyle(
            color = resolvedColor,
            fontSize = fontSize,
            fontWeight = fontWeight,
            lineHeight = lineHeight,
        ),
        maxLines = maxLines,
        overflow = overflow,
    )
}

@Composable
internal fun CouiStatusPill(
    text: String,
    contentColor: Color,
    containerColor: Color,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(50))
            .background(containerColor)
            .padding(horizontal = 10.dp, vertical = 4.dp),
        contentAlignment = Alignment.Center,
    ) {
        CouiStyledText(
            text = text,
            color = contentColor,
            fontSize = 11.5.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
        )
    }
}

@Composable
internal fun CouiNoteBox(
    text: String,
    tint: Color = YubaguPalette.accentBlue,
    background: Color = YubaguPalette.softBlueBg,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(background)
            .padding(horizontal = 12.dp, vertical = 10.dp),
    ) {
        CouiStyledText(
            text = text,
            color = tint,
            fontSize = 12.5.sp,
            lineHeight = 18.sp,
        )
    }
}

@Composable
internal fun CouiTopBackButton(onClick: () -> Unit) {
    val iconTint = YubaguPalette.textPrimary
    if (Build.VERSION.SDK_INT >= 34) {
        TopAppBarButton(onClick = onClick) {
            CouiIcon(
                modifier = Modifier.size(22.dp),
                imageVector = CouiIcons.Filled.Back,
                contentDescription = "返回",
            )
        }
    } else {
        Box(
            modifier = Modifier
                .size(44.dp)
                .clip(CircleShape)
                .clickable(onClick = onClick),
            contentAlignment = Alignment.Center,
        ) {
            CouiIcon(
                modifier = Modifier.size(22.dp),
                imageVector = CouiIcons.Filled.Back,
                contentDescription = "返回",
                tint = iconTint,
            )
        }
    }
}

@Composable
internal fun CouiRemovableChipFlow(
    items: List<String>,
    emptyText: String,
    onRemove: (String) -> Unit,
) {
    if (items.isEmpty()) {
        CouiText(
            text = emptyText,
            kind = CouiTextKind.ItemSummary,
            color = YubaguPalette.textSecondary,
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
        )
        return
    }
    val accent = YubaguPalette.accentBlue
    val chipBg = YubaguPalette.softBlueBg
    @OptIn(ExperimentalLayoutApi::class)
    FlowRow(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 12.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        for (word in items) {
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(50))
                    .background(chipBg)
                    .border(0.5.dp, accent.copy(alpha = 0.28f), RoundedCornerShape(50))
                    .clickable { onRemove(word) }
                    .padding(start = 12.dp, end = 8.dp, top = 6.dp, bottom = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CouiStyledText(
                    text = word,
                    color = accent,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Spacer(Modifier.width(4.dp))
                CouiIcon(
                    modifier = Modifier.size(14.dp),
                    imageVector = CouiIcons.Filled.Close,
                    contentDescription = "移除 $word",
                    tint = accent.copy(alpha = 0.78f),
                )
            }
        }
    }
}

@Composable
internal fun CouiFallbackNavigationBar(
    items: List<CouiNavigationItem>,
    selectedIndex: Int,
    onSelection: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val isDark = CouiTheme.isDark
    val barBg = if (isDark) Color(0xF01C1C1E) else Color.White.copy(alpha = 0.96f)
    val barBorder = if (isDark) Color(0x28FFFFFF) else Color(0x14000000)
    val activeBg = YubaguPalette.softBlueBg
    val activeFg = YubaguPalette.accentBlue
    val idleFg = YubaguPalette.textSecondary
    Box(
        modifier = modifier
            .fillMaxWidth()
            .navigationBarsPadding()
            .padding(horizontal = 24.dp, vertical = 12.dp),
        contentAlignment = Alignment.Center,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .shadow(12.dp, RoundedCornerShape(32.dp), spotColor = Color(0x1F000000))
                .clip(RoundedCornerShape(32.dp))
                .background(barBg)
                .border(0.5.dp, barBorder, RoundedCornerShape(32.dp))
                .padding(horizontal = 6.dp, vertical = 6.dp),
            horizontalArrangement = Arrangement.SpaceEvenly,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            items.forEachIndexed { index, item ->
                val selected = index == selectedIndex
                val fg = if (selected) activeFg else idleFg
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(24.dp))
                        .background(if (selected) activeBg else Color.Transparent)
                        .clickable { onSelection(index) }
                        .padding(vertical = 8.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    CouiIcon(
                        modifier = Modifier.size(22.dp),
                        imageVector = if (selected) item.selectedIcon else item.icon,
                        contentDescription = item.title,
                        tint = fg,
                    )
                    Spacer(Modifier.height(2.dp))
                    CouiStyledText(
                        text = item.title,
                        color = fg,
                        fontSize = 11.sp,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                        maxLines = 1,
                    )
                }
            }
        }
    }
}

@Composable
internal fun CouiDangerOutlineButton(
    text: String,
    enabled: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val isDark = CouiTheme.isDark
    val danger = YubaguPalette.danger
    CouiButton(
        modifier = modifier,
        onClick = onClick,
        enabled = enabled,
        dark = isDark,
        style = CouiButtonStyle.Secondary,
        colors = CouiButtonDefaults.secondaryColors(dark = isDark).copy(
            content = danger,
            disabledContent = danger.copy(alpha = 0.35f),
        ),
        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
    ) {
        CouiStyledText(
            text = text,
            fontSize = 13.5.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
