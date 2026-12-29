package io.xogin.xmrig.android.ui.screens

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material.icons.rounded.VerticalAlignBottom
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.xogin.xmrig.android.R
import io.xogin.xmrig.android.data.config.AnsiLogParser
import io.xogin.xmrig.android.ui.MainUiState
import io.xogin.xmrig.android.ui.theme.XmrigPalette

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun LogsScreen(
    state: MainUiState,
    onPrintHashrate: () -> Unit,
    onClearLogs: () -> Unit,
    onShowMessage: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val clipboard = LocalClipboardManager.current
    val listState = rememberLazyListState()

    var searchQuery by remember { mutableStateOf("") }
    // -1 = ALL, 3 = ERR or worse, 4 = WARN, 5 = NOTICE, 6 = INFO, 7 = DEBUG
    var maxLevelFilter by remember { mutableIntStateOf(-1) }
    var autoScroll by remember { mutableStateOf(true) }

    val filteredLogs = remember(state.logs, searchQuery, maxLevelFilter) {
        state.logs.filter { entry ->
            val levelOk = maxLevelFilter == -1 || entry.level <= maxLevelFilter
            val queryOk = searchQuery.isBlank() || entry.plainLine.contains(searchQuery, ignoreCase = true)
            levelOk && queryOk
        }
    }

    val exportLogLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("text/plain")
    ) { uri ->
        if (uri != null) {
            val content = filteredLogs.joinToString("\n") { it.plainLine }
            runCatching {
                context.contentResolver.openOutputStream(uri)?.use { it.write(content.toByteArray(Charsets.UTF_8)) }
            }.onSuccess {
                onShowMessage("Exported logs")
            }.onFailure {
                onShowMessage("Export failed: ${it.message}")
            }
        }
    }

    LaunchedEffect(filteredLogs.size, autoScroll) {
        if (autoScroll && filteredLogs.isNotEmpty()) {
            listState.scrollToItem(filteredLogs.lastIndex)
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = "${stringResource(R.string.logs_title)} (${filteredLogs.size})",
                style = MaterialTheme.typography.titleLarge
            )
            Row {
                IconButton(onClick = onPrintHashrate) {
                    Icon(Icons.Rounded.Speed, contentDescription = "Print hashrate", modifier = Modifier.size(20.dp))
                }
                IconButton(onClick = { autoScroll = !autoScroll }) {
                    Icon(
                        Icons.Rounded.VerticalAlignBottom,
                        contentDescription = stringResource(R.string.logs_auto_scroll),
                        tint = if (autoScroll) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.size(20.dp)
                    )
                }
                IconButton(onClick = {
                    val text = filteredLogs.joinToString("\n") { it.plainLine }
                    clipboard.setText(AnnotatedString(text))
                    onShowMessage(context.getString(R.string.logs_copied))
                }) {
                    Icon(Icons.Rounded.ContentCopy, contentDescription = stringResource(R.string.action_copy), modifier = Modifier.size(20.dp))
                }
                IconButton(onClick = { exportLogLauncher.launch("xmrig_android.log") }) {
                    Icon(Icons.Rounded.Download, contentDescription = stringResource(R.string.action_export), modifier = Modifier.size(20.dp))
                }
                IconButton(onClick = onClearLogs) {
                    Icon(Icons.Rounded.DeleteSweep, contentDescription = stringResource(R.string.action_clear), modifier = Modifier.size(20.dp))
                }
            }
        }

        OutlinedTextField(
            value = searchQuery,
            onValueChange = { searchQuery = it },
            placeholder = { Text(stringResource(R.string.logs_search_hint)) },
            leadingIcon = { Icon(Icons.Rounded.Search, contentDescription = null) },
            singleLine = true,
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        )

        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf(
                -1 to "ALL",
                3 to "ERR",
                4 to "WARN",
                5 to "NOTICE",
                6 to "INFO"
            ).forEach { (lvl, label) ->
                FilterChip(
                    selected = maxLevelFilter == lvl,
                    onClick = { maxLevelFilter = lvl },
                    label = { Text(label, fontSize = 11.sp) }
                )
            }
        }

        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(XmrigPalette.TerminalBg)
                .padding(10.dp)
        ) {
            if (filteredLogs.isEmpty()) {
                Text(
                    text = stringResource(R.string.logs_empty),
                    color = XmrigPalette.DarkTextSecondary,
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.align(Alignment.Center)
                )
            } else {
                LazyColumn(
                    state = listState,
                    modifier = Modifier.fillMaxSize(),
                    verticalArrangement = Arrangement.spacedBy(2.dp)
                ) {
                    items(filteredLogs, key = { it.id }) { entry ->
                        val styled = remember(entry.ansiLine) { ansiToAnnotatedString(entry.ansiLine) }
                        Text(
                            text = styled,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.5.sp,
                            lineHeight = 16.sp,
                            color = Color(0xFFDDE5EE)
                        )
                    }
                }
            }
        }
    }
}

private fun ansiToAnnotatedString(ansiLine: String): AnnotatedString {
    val spans = AnsiLogParser.parse(ansiLine)
    return buildAnnotatedString {
        for (span in spans) {
            // Render XMRig's BLACK_BOLD (SGR 1;30) as readable slate gray on dark terminal background
            val resolvedColor = when {
                span.fgColorHex == null -> Color.Unspecified
                span.fgColorHex == 0x000000L -> Color(0xFF8B99A8L)
                else -> Color(span.fgColorHex or 0xFF000000L)
            }
            withStyle(
                SpanStyle(
                    color = resolvedColor,
                    fontWeight = if (span.bold) FontWeight.Bold else FontWeight.Normal
                )
            ) {
                append(span.text)
            }
        }
    }
}
