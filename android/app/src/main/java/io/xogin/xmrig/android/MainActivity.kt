package io.xogin.xmrig.android

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Dashboard
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Terminal
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import io.xogin.xmrig.android.ui.MainViewModel
import io.xogin.xmrig.android.ui.screens.BenchSettingsScreen
import io.xogin.xmrig.android.ui.screens.DashboardScreen
import io.xogin.xmrig.android.ui.screens.LogsScreen
import io.xogin.xmrig.android.ui.screens.ProfilesScreen
import io.xogin.xmrig.android.ui.theme.XmrigAndroidTheme
import kotlinx.coroutines.launch

private enum class NavTab(val route: String, val labelRes: Int, val icon: ImageVector) {
    DASHBOARD("dashboard", R.string.nav_dashboard, Icons.Rounded.Dashboard),
    PROFILES("profiles", R.string.nav_profiles, Icons.Rounded.Tune),
    LOGS("logs", R.string.nav_logs, Icons.Rounded.Terminal),
    SETTINGS("settings", R.string.nav_bench_settings, Icons.Rounded.Settings)
}

class MainActivity : AppCompatActivity() {

    private val viewModel: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val state by viewModel.uiState.collectAsStateWithLifecycle()
            XmrigAndroidTheme(themePreference = state.settings.theme) {
                XmrigAppShell(viewModel = viewModel)
            }
        }
    }
}

@Composable
private fun XmrigAppShell(viewModel: MainViewModel) {
    val context = LocalContext.current
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    val navController = rememberNavController()
    val snackbarHostState = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()

    val notifPermLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { /* Service starts regardless; permission controls notification visibility on API 33+ */ }

    fun ensureNotificationPermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val granted = ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.POST_NOTIFICATIONS
            ) == PackageManager.PERMISSION_GRANTED
            if (!granted) {
                notifPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
    }

    LaunchedEffect(Unit) {
        viewModel.toastMessage.collect { msg ->
            snackbarHostState.showSnackbar(msg)
        }
    }

    val navBackStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = navBackStackEntry?.destination?.route

    fun navigateTo(route: String) {
        navController.navigate(route) {
            popUpTo(navController.graph.findStartDestination().id) { saveState = true }
            launchSingleTop = true
            restoreState = true
        }
    }

    Scaffold(
        snackbarHost = { SnackbarHost(snackbarHostState) },
        bottomBar = {
            NavigationBar {
                NavTab.entries.forEach { tab ->
                    NavigationBarItem(
                        selected = currentRoute == tab.route,
                        onClick = { navigateTo(tab.route) },
                        icon = { Icon(tab.icon, contentDescription = stringResource(tab.labelRes)) },
                        label = { Text(stringResource(tab.labelRes), maxLines = 1) }
                    )
                }
            }
        }
    ) { innerPadding ->
        NavHost(
            navController = navController,
            startDestination = NavTab.DASHBOARD.route,
            modifier = Modifier.padding(innerPadding)
        ) {
            composable(NavTab.DASHBOARD.route) {
                DashboardScreen(
                    state = state,
                    onStartMining = {
                        ensureNotificationPermission()
                        viewModel.startMining()
                    },
                    onPauseMining = { viewModel.pauseMining() },
                    onResumeMining = { viewModel.resumeMining() },
                    onStopMining = { viewModel.stopMining() },
                    onOpenProfiles = { navigateTo(NavTab.PROFILES.route) }
                )
            }
            composable(NavTab.PROFILES.route) {
                ProfilesScreen(
                    state = state,
                    onSelectProfile = { viewModel.selectProfile(it) },
                    onSaveProfile = { viewModel.saveProfile(it) },
                    onDuplicateProfile = { viewModel.duplicateProfile(it) },
                    onDeleteProfile = { viewModel.deleteProfile(it) },
                    onExportConfigJson = { viewModel.exportProfileConfigJson(it) },
                    onImportRawJson = { name, raw -> viewModel.importRawJsonAsProfile(name, raw) },
                    onShowMessage = { msg -> scope.launch { snackbarHostState.showSnackbar(msg) } }
                )
            }
            composable(NavTab.LOGS.route) {
                LogsScreen(
                    state = state,
                    onPrintHashrate = { viewModel.printHashrateLog() },
                    onClearLogs = { viewModel.clearLogs() },
                    onShowMessage = { msg -> scope.launch { snackbarHostState.showSnackbar(msg) } }
                )
            }
            composable(NavTab.SETTINGS.route) {
                BenchSettingsScreen(
                    state = state,
                    onRunBenchmark = { size, preset, rxMode ->
                        ensureNotificationPermission()
                        viewModel.runBenchmark(sizeArg = size, cpuPreset = preset, rxMode = rxMode)
                    },
                    onStopEngine = { viewModel.stopMining() },
                    onDeleteBenchmark = { viewModel.deleteBenchmark(it) },
                    onUpdateGuardrails = { viewModel.updateGuardrails(it) },
                    onUpdateHttpApi = { viewModel.updateHttpApi(it) },
                    onUpdateTheme = { viewModel.updateTheme(it) },
                    onUpdateLanguage = { viewModel.updateLanguage(it) }
                )
            }
        }
    }
}
