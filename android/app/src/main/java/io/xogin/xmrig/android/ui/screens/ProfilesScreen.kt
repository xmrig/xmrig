package io.xogin.xmrig.android.ui.screens

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Code
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.ContentPaste
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.FileUpload
import androidx.compose.material3.Button
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.MenuAnchorType
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.xogin.xmrig.android.R
import io.xogin.xmrig.android.data.config.ConfigGenerator
import io.xogin.xmrig.android.data.model.BuiltInPoolTemplates
import io.xogin.xmrig.android.data.model.CpuPreset
import io.xogin.xmrig.android.data.model.MiningProfile
import io.xogin.xmrig.android.data.model.PoolConfig
import io.xogin.xmrig.android.data.model.RandomXMode
import io.xogin.xmrig.android.hardware.CoreCluster
import io.xogin.xmrig.android.hardware.selectCoreIdsForPreset
import io.xogin.xmrig.android.ui.MainUiState
import io.xogin.xmrig.android.ui.theme.XmrigPalette

private val SUPPORTED_ALGOS = listOf(
    "rx/0",
    "rx/wow",
    "rx/arq",
    "rx/sfx",
    "cn/r",
    "cn-heavy/xhv",
    "cn-pico",
    "argon2/chukwav2",
    "gr"
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ProfilesScreen(
    state: MainUiState,
    onSelectProfile: (Long) -> Unit,
    onSaveProfile: (MiningProfile) -> Unit,
    onDuplicateProfile: (MiningProfile) -> Unit,
    onDeleteProfile: (Long) -> Unit,
    onExportConfigJson: (MiningProfile) -> String,
    onImportRawJson: (String, String) -> Result<Unit>,
    onShowMessage: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    var editingProfile by remember { mutableStateOf<MiningProfile?>(null) }
    var pendingExportJson by remember { mutableStateOf<String?>(null) }

    val importLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            val content = runCatching {
                context.contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() }
            }.getOrNull()
            if (content.isNullOrBlank()) {
                onShowMessage("Unable to read JSON file")
            } else {
                val res = onImportRawJson("Imported config.json", content)
                if (res.isSuccess) {
                    onShowMessage("Imported config.json profile")
                } else {
                    onShowMessage("Invalid JSON: ${res.exceptionOrNull()?.message}")
                }
            }
        }
    }

    val exportLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/json")
    ) { uri: Uri? ->
        val payload = pendingExportJson
        pendingExportJson = null
        if (uri != null && payload != null) {
            runCatching {
                context.contentResolver.openOutputStream(uri)?.use { out ->
                    out.write(payload.toByteArray(Charsets.UTF_8))
                }
            }.onSuccess {
                onShowMessage("Exported config.json")
            }.onFailure {
                onShowMessage("Export failed: ${it.message}")
            }
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // Header + actions
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = stringResource(R.string.profiles_title),
                style = MaterialTheme.typography.titleLarge
            )
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                IconButton(onClick = { importLauncher.launch(arrayOf("application/json", "text/plain", "*/*")) }) {
                    Icon(Icons.Rounded.FileUpload, contentDescription = stringResource(R.string.action_import))
                }
                IconButton(
                    onClick = {
                        editingProfile = MiningProfile(
                            name = "Custom Raw JSON",
                            isRawMode = true,
                            rawConfigJson = "{\n  \"donate-level\": 0,\n  \"pools\": [\n    {\n      \"url\": \"pool.supportxmr.com:443\",\n      \"user\": \"YOUR_WALLET_ADDRESS\",\n      \"pass\": \"x\",\n      \"tls\": true\n    }\n  ]\n}",
                            primaryPool = PoolConfig(url = "", user = "")
                        )
                    }
                ) {
                    Icon(Icons.Rounded.Code, contentDescription = stringResource(R.string.profiles_new_raw))
                }
                Button(
                    onClick = {
                        val tpl = BuiltInPoolTemplates.first()
                        editingProfile = MiningProfile(
                            name = "New Profile",
                            primaryPool = PoolConfig(
                                url = tpl.url,
                                user = "",
                                pass = "x",
                                rigId = "android",
                                algo = tpl.algo,
                                coin = tpl.coin,
                                tls = tpl.tls
                            )
                        )
                    },
                    shape = RoundedCornerShape(12.dp),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp)
                ) {
                    Icon(Icons.Rounded.Add, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text(stringResource(R.string.profiles_new), maxLines = 1)
                }
            }
        }

        LazyColumn(
            modifier = Modifier.weight(1f),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            items(state.profiles, key = { it.id }) { profile ->
                val isActive = profile.id == state.activeProfile?.id
                ProfileCard(
                    profile = profile,
                    isActive = isActive,
                    onClick = { onSelectProfile(profile.id) },
                    onEdit = { editingProfile = profile },
                    onDuplicate = { onDuplicateProfile(profile) },
                    onExport = {
                        pendingExportJson = onExportConfigJson(profile)
                        exportLauncher.launch("xmrig_${profile.name.replace(" ", "_").lowercase()}.json")
                    },
                    onDelete = { onDeleteProfile(profile.id) }
                )
            }
        }
    }

    editingProfile?.let { current ->
        ModalBottomSheet(
            onDismissRequest = { editingProfile = null },
            sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        ) {
            ProfileEditorContent(
                initial = current,
                state = state,
                onExportConfigJson = onExportConfigJson,
                onSave = { updated ->
                    onSaveProfile(updated)
                    editingProfile = null
                },
                onCancel = { editingProfile = null },
                onShowMessage = onShowMessage
            )
        }
    }
}

@Composable
private fun ProfileCard(
    profile: MiningProfile,
    isActive: Boolean,
    onClick: () -> Unit,
    onEdit: () -> Unit,
    onDuplicate: () -> Unit,
    onExport: () -> Unit,
    onDelete: () -> Unit
) {
    OutlinedCard(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(14.dp),
        colors = CardDefaults.outlinedCardColors(
            containerColor = if (isActive) {
                MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.22f)
            } else {
                MaterialTheme.colorScheme.surface
            }
        ),
        border = BorderStroke(
            width = if (isActive) 1.5.dp else 1.dp,
            color = if (isActive) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outline.copy(alpha = 0.55f)
        )
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    if (isActive) {
                        Icon(
                            imageVector = Icons.Rounded.CheckCircle,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(18.dp)
                        )
                    }
                    Text(
                        text = profile.name,
                        style = MaterialTheme.typography.titleMedium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    if (profile.isRawMode) {
                        Surface(
                            color = MaterialTheme.colorScheme.secondaryContainer,
                            shape = RoundedCornerShape(6.dp)
                        ) {
                            Text(
                                text = stringResource(R.string.profiles_raw_badge),
                                style = MaterialTheme.typography.labelMedium.copy(fontSize = 10.sp),
                                color = MaterialTheme.colorScheme.onSecondaryContainer,
                                modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                            )
                        }
                    }
                    if (isActive) {
                        Surface(
                            color = MaterialTheme.colorScheme.primary,
                            shape = RoundedCornerShape(6.dp)
                        ) {
                            Text(
                                text = stringResource(R.string.profiles_active_badge),
                                style = MaterialTheme.typography.labelMedium.copy(fontSize = 10.sp),
                                color = MaterialTheme.colorScheme.onPrimary,
                                modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                            )
                        }
                    }
                }
            }

            if (profile.isRawMode) {
                Text(
                    text = "Custom config.json (${profile.rawConfigJson.length} chars)",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                Text(
                    text = "${profile.primaryPool.url} • ${profile.primaryPool.algo} • ${profile.cpuPreset.name} • RX:${profile.randomXMode.name}",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                val walletPreview = if (profile.primaryPool.user.isBlank()) {
                    "⚠ Wallet not set"
                } else {
                    val w = profile.primaryPool.user
                    if (w.length > 22) "${w.take(10)}…${w.takeLast(8)}" else w
                }
                Text(
                    text = walletPreview,
                    style = MaterialTheme.typography.labelMedium,
                    color = if (profile.primaryPool.user.isBlank()) XmrigPalette.GoldPaused else MaterialTheme.colorScheme.secondary
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.End
            ) {
                IconButton(onClick = onEdit) {
                    Icon(Icons.Rounded.Edit, contentDescription = stringResource(R.string.action_edit), modifier = Modifier.size(20.dp))
                }
                IconButton(onClick = onDuplicate) {
                    Icon(Icons.Rounded.ContentCopy, contentDescription = stringResource(R.string.action_duplicate), modifier = Modifier.size(20.dp))
                }
                IconButton(onClick = onExport) {
                    Icon(Icons.Rounded.Download, contentDescription = stringResource(R.string.action_export), modifier = Modifier.size(20.dp))
                }
                IconButton(onClick = onDelete) {
                    Icon(Icons.Rounded.Delete, contentDescription = stringResource(R.string.action_delete), tint = XmrigPalette.CrimsonAlert, modifier = Modifier.size(20.dp))
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
private fun ProfileEditorContent(
    initial: MiningProfile,
    state: MainUiState,
    onExportConfigJson: (MiningProfile) -> String,
    onSave: (MiningProfile) -> Unit,
    onCancel: () -> Unit,
    onShowMessage: (String) -> Unit
) {
    val clipboard = LocalClipboardManager.current
    var name by remember { mutableStateOf(initial.name) }
    var isRawMode by remember { mutableStateOf(initial.isRawMode) }
    var rawJson by remember { mutableStateOf(initial.rawConfigJson) }

    var poolUrl by remember { mutableStateOf(initial.primaryPool.url) }
    var wallet by remember { mutableStateOf(initial.primaryPool.user) }
    var pass by remember { mutableStateOf(initial.primaryPool.pass) }
    var rigId by remember { mutableStateOf(initial.primaryPool.rigId) }
    var algo by remember { mutableStateOf(initial.primaryPool.algo) }
    var coin by remember { mutableStateOf(initial.primaryPool.coin) }
    var tls by remember { mutableStateOf(initial.primaryPool.tls) }
    var keepalive by remember { mutableStateOf(initial.primaryPool.keepalive) }
    var failovers by remember { mutableStateOf(initial.failoverPools) }

    var rxMode by remember { mutableStateOf(initial.randomXMode) }
    var cpuPreset by remember { mutableStateOf(initial.cpuPreset) }
    var customCores by remember {
        mutableStateOf(
            if (initial.customCoreIds.isNotEmpty()) initial.customCoreIds
            else selectCoreIdsForPreset(state.topology, initial.cpuPreset, emptyList())
        )
    }

    var templateMenuExpanded by remember { mutableStateOf(false) }
    var algoMenuExpanded by remember { mutableStateOf(false) }

    fun buildCurrentDraft(): MiningProfile = initial.copy(
        name = name.ifBlank { "Unnamed Profile" },
        isRawMode = isRawMode,
        rawConfigJson = rawJson,
        primaryPool = initial.primaryPool.copy(
            url = poolUrl.trim(),
            user = wallet.trim(),
            pass = pass.ifBlank { "x" },
            rigId = rigId.trim(),
            algo = algo.trim(),
            coin = coin.trim(),
            tls = tls,
            keepalive = keepalive
        ),
        failoverPools = failovers,
        randomXMode = rxMode,
        cpuPreset = cpuPreset,
        customCoreIds = customCores.distinct().sorted()
    )

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text(
            text = if (initial.id == 0L) stringResource(R.string.profiles_new) else stringResource(R.string.action_edit),
            style = MaterialTheme.typography.titleLarge
        )

        OutlinedTextField(
            value = name,
            onValueChange = { name = it },
            label = { Text(stringResource(R.string.profile_name)) },
            singleLine = true,
            modifier = Modifier.fillMaxWidth()
        )

        // Form vs Raw JSON segmented switcher
        SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
            SegmentedButton(
                selected = !isRawMode,
                onClick = { isRawMode = false },
                shape = SegmentedButtonDefaults.itemShape(0, 2)
            ) {
                Text(stringResource(R.string.profile_mode_form))
            }
            SegmentedButton(
                selected = isRawMode,
                onClick = {
                    if (rawJson.isBlank()) {
                        rawJson = onExportConfigJson(buildCurrentDraft().copy(isRawMode = false))
                    }
                    isRawMode = true
                },
                shape = SegmentedButtonDefaults.itemShape(1, 2)
            ) {
                Text(stringResource(R.string.profile_mode_json))
            }
        }

        if (!isRawMode) {
            // Pool template dropdown
            ExposedDropdownMenuBox(
                expanded = templateMenuExpanded,
                onExpandedChange = { templateMenuExpanded = it }
            ) {
                OutlinedTextField(
                    value = stringResource(R.string.profile_template),
                    onValueChange = {},
                    readOnly = true,
                    trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = templateMenuExpanded) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .menuAnchor(MenuAnchorType.PrimaryNotEditable)
                )
                ExposedDropdownMenu(
                    expanded = templateMenuExpanded,
                    onDismissRequest = { templateMenuExpanded = false }
                ) {
                    BuiltInPoolTemplates.forEach { tpl ->
                        DropdownMenuItem(
                            text = {
                                Column {
                                    Text(tpl.displayName, fontWeight = FontWeight.Medium)
                                    Text("${tpl.url} (${tpl.algo})", style = MaterialTheme.typography.labelMedium)
                                }
                            },
                            onClick = {
                                poolUrl = tpl.url
                                algo = tpl.algo
                                coin = tpl.coin
                                tls = tpl.tls
                                if (name == "New Profile" || name.isBlank()) name = tpl.displayName
                                templateMenuExpanded = false
                            }
                        )
                    }
                }
            }

            OutlinedTextField(
                value = poolUrl,
                onValueChange = { poolUrl = it },
                label = { Text(stringResource(R.string.profile_pool_url)) },
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )

            OutlinedTextField(
                value = wallet,
                onValueChange = { wallet = it },
                label = { Text(stringResource(R.string.profile_wallet)) },
                trailingIcon = {
                    IconButton(onClick = {
                        val pasted = clipboard.getText()?.text?.trim()
                        if (!pasted.isNullOrBlank()) {
                            wallet = pasted
                        }
                    }) {
                        Icon(Icons.Rounded.ContentPaste, contentDescription = stringResource(R.string.action_paste))
                    }
                },
                modifier = Modifier.fillMaxWidth()
            )

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                OutlinedTextField(
                    value = rigId,
                    onValueChange = { rigId = it },
                    label = { Text(stringResource(R.string.profile_rig_id)) },
                    singleLine = true,
                    modifier = Modifier.weight(1f)
                )
                OutlinedTextField(
                    value = pass,
                    onValueChange = { pass = it },
                    label = { Text(stringResource(R.string.profile_password)) },
                    singleLine = true,
                    modifier = Modifier.weight(1f)
                )
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                ExposedDropdownMenuBox(
                    expanded = algoMenuExpanded,
                    onExpandedChange = { algoMenuExpanded = it },
                    modifier = Modifier.weight(1f)
                ) {
                    OutlinedTextField(
                        value = algo,
                        onValueChange = { algo = it },
                        label = { Text(stringResource(R.string.profile_algorithm)) },
                        trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = algoMenuExpanded) },
                        singleLine = true,
                        modifier = Modifier
                            .fillMaxWidth()
                            .menuAnchor(MenuAnchorType.PrimaryEditable)
                    )
                    ExposedDropdownMenu(
                        expanded = algoMenuExpanded,
                        onDismissRequest = { algoMenuExpanded = false }
                    ) {
                        SUPPORTED_ALGOS.forEach { a ->
                            DropdownMenuItem(
                                text = { Text(a) },
                                onClick = {
                                    algo = a
                                    algoMenuExpanded = false
                                }
                            )
                        }
                    }
                }
                OutlinedTextField(
                    value = coin,
                    onValueChange = { coin = it },
                    label = { Text(stringResource(R.string.profile_coin)) },
                    singleLine = true,
                    modifier = Modifier.weight(1f)
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(stringResource(R.string.profile_tls))
                Switch(checked = tls, onCheckedChange = { tls = it })
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(stringResource(R.string.profile_keepalive))
                Switch(checked = keepalive, onCheckedChange = { keepalive = it })
            }

            // Failover pools
            HorizontalDivider()
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(stringResource(R.string.profile_failover_pools), style = MaterialTheme.typography.titleMedium)
                TextButton(onClick = {
                    failovers = failovers + PoolConfig(
                        url = "pool.hashvault.pro:443",
                        user = wallet,
                        pass = pass,
                        rigId = rigId,
                        algo = algo,
                        coin = coin,
                        tls = true
                    )
                }) {
                    Icon(Icons.Rounded.Add, contentDescription = null, modifier = Modifier.size(16.dp))
                    Text(stringResource(R.string.profile_add_failover))
                }
            }
            failovers.forEachIndexed { idx, fp ->
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    OutlinedTextField(
                        value = fp.url,
                        onValueChange = { newUrl ->
                            failovers = failovers.toMutableList().also { list ->
                                list[idx] = fp.copy(url = newUrl, user = wallet, algo = algo, pass = pass, rigId = rigId)
                            }
                        },
                        label = { Text("Failover #${idx + 1}") },
                        singleLine = true,
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(onClick = {
                        failovers = failovers.toMutableList().also { it.removeAt(idx) }
                    }) {
                        Icon(Icons.Rounded.Delete, contentDescription = null, tint = XmrigPalette.CrimsonAlert)
                    }
                }
            }

            // RandomX Memory Mode
            HorizontalDivider()
            Text(stringResource(R.string.profile_rx_mode), style = MaterialTheme.typography.titleMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                RandomXMode.entries.forEach { mode ->
                    FilterChip(
                        selected = rxMode == mode,
                        onClick = { rxMode = mode },
                        label = { Text(mode.name) }
                    )
                }
            }

            // CPU Preset & Visual Core Binding
            Text(stringResource(R.string.profile_cpu_preset), style = MaterialTheme.typography.titleMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                CpuPreset.entries.forEach { preset ->
                    FilterChip(
                        selected = cpuPreset == preset,
                        onClick = {
                            cpuPreset = preset
                            if (preset != CpuPreset.CUSTOM) {
                                customCores = selectCoreIdsForPreset(state.topology, preset, emptyList())
                            }
                        },
                        label = { Text(preset.name) }
                    )
                }
            }

            val activeCores = selectCoreIdsForPreset(state.topology, cpuPreset, customCores).toSet()
            Text(
                text = "${stringResource(R.string.profile_cpu_cores)} (${activeCores.size}/${state.topology.cores.size})",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                state.topology.cores.forEach { core ->
                    val selected = core.coreId in activeCores
                    val tag = when (core.cluster) {
                        CoreCluster.PRIME -> "Prime"
                        CoreCluster.PERFORMANCE -> "Big"
                        CoreCluster.EFFICIENCY -> "Eff"
                        CoreCluster.UNIFORM -> "CPU"
                    }
                    val mhz = if (core.maxFreqKhz > 0) " ${core.maxFreqKhz / 1000}MHz" else ""
                    FilterChip(
                        selected = selected,
                        onClick = {
                            val next = activeCores.toMutableSet()
                            if (selected && next.size > 1) {
                                next.remove(core.coreId)
                            } else {
                                next.add(core.coreId)
                            }
                            cpuPreset = CpuPreset.CUSTOM
                            customCores = next.sorted()
                        },
                        label = { Text("#${core.coreId} $tag$mhz", fontSize = 11.sp) }
                    )
                }
            }
        } else {
            // Raw config.json editor
            val validation = ConfigGenerator.validateRawJson(rawJson)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = if (validation.isSuccess) {
                        stringResource(R.string.profile_json_valid)
                    } else {
                        stringResource(R.string.profile_json_invalid, validation.exceptionOrNull()?.message.orEmpty())
                    },
                    style = MaterialTheme.typography.labelMedium,
                    color = if (validation.isSuccess) XmrigPalette.EmeraldActive else XmrigPalette.CrimsonAlert,
                    modifier = Modifier.weight(1f)
                )
                TextButton(onClick = {
                    clipboard.setText(AnnotatedString(rawJson))
                    onShowMessage("Copied config.json")
                }) {
                    Text(stringResource(R.string.action_copy))
                }
            }

            OutlinedTextField(
                value = rawJson,
                onValueChange = { rawJson = it },
                textStyle = MaterialTheme.typography.bodyMedium.copy(fontFamily = FontFamily.Monospace, fontSize = 12.sp),
                minLines = 12,
                maxLines = 20,
                modifier = Modifier.fillMaxWidth()
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(bottom = 24.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            OutlinedButton(onClick = onCancel, modifier = Modifier.weight(1f)) {
                Text(stringResource(R.string.action_cancel))
            }
            Button(
                onClick = {
                    val draft = buildCurrentDraft()
                    if (draft.isRawMode) {
                        val valid = ConfigGenerator.validateRawJson(draft.rawConfigJson)
                        if (valid.isFailure) {
                            onShowMessage("Invalid JSON: ${valid.exceptionOrNull()?.message}")
                            return@Button
                        }
                    }
                    onSave(draft)
                },
                modifier = Modifier.weight(1f)
            ) {
                Text(stringResource(R.string.action_save))
            }
        }
    }
}
