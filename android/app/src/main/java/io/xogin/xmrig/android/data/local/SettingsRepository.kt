package io.xogin.xmrig.android.data.local

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import io.xogin.xmrig.android.data.model.AppSettings
import io.xogin.xmrig.android.data.model.GuardrailSettings
import io.xogin.xmrig.android.data.model.HttpApiSettings
import io.xogin.xmrig.android.data.model.LanguagePreference
import io.xogin.xmrig.android.data.model.ThemePreference
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.IOException

private val Context.settingsDataStore: DataStore<Preferences> by preferencesDataStore(
    name = "xmrig_android_settings"
)

class SettingsRepository(private val context: Context) {
    private val appContext = context.applicationContext
    private val dataStore: DataStore<Preferences> = appContext.settingsDataStore

    private val json = Json {
        ignoreUnknownKeys = true
        isLenient = true
        encodeDefaults = true
    }

    private val settingsJsonKey = stringPreferencesKey("app_settings_json")
    private val activeProfileIdKey = longPreferencesKey("active_profile_id")

    val settings: Flow<AppSettings> = dataStore.data
        .catch { exception ->
            if (exception is IOException) {
                emit(emptyPreferences())
            } else {
                throw exception
            }
        }
        .map { prefs -> decodePrefs(prefs) }
        .distinctUntilChanged()

    val settingsFlow: Flow<AppSettings> get() = settings

    suspend fun update(transform: (AppSettings) -> AppSettings): AppSettings {
        var updated = AppSettings()
        updateSettings { current ->
            transform(current).also { updated = it }
        }
        return updated
    }

    suspend fun updateSettings(settings: AppSettings) {
        dataStore.edit { prefs -> writeSettings(prefs, settings) }
    }

    suspend fun updateSettings(transform: (AppSettings) -> AppSettings) {
        dataStore.edit { prefs ->
            val updated = transform(decodePrefs(prefs))
            writeSettings(prefs, updated)
        }
    }

    suspend fun setActiveProfileId(profileId: Long?) {
        dataStore.edit { prefs ->
            val current = decodePrefs(prefs)
            writeSettings(prefs, current.copy(activeProfileId = profileId))
        }
    }

    suspend fun updateGuardrails(guardrails: GuardrailSettings) {
        updateSettings { it.copy(guardrails = guardrails) }
    }

    suspend fun setGuardrails(guardrails: GuardrailSettings) = updateGuardrails(guardrails)

    suspend fun updateHttpApi(httpApi: HttpApiSettings) {
        updateSettings { it.copy(httpApi = httpApi) }
    }

    suspend fun setHttpApi(httpApi: HttpApiSettings) = updateHttpApi(httpApi)

    suspend fun updateTheme(theme: ThemePreference) {
        updateSettings { it.copy(theme = theme) }
    }

    suspend fun setTheme(theme: ThemePreference) = updateTheme(theme)

    suspend fun updateLanguage(language: LanguagePreference) {
        updateSettings { it.copy(language = language) }
    }

    suspend fun setLanguage(language: LanguagePreference) = updateLanguage(language)

    suspend fun getSettingsOnce(): AppSettings = settings.first()

    suspend fun getActiveProfileIdOnce(): Long? = getSettingsOnce().activeProfileId

    private fun decodePrefs(prefs: Preferences): AppSettings {
        val storedJson = prefs[settingsJsonKey]
        val parsed = if (!storedJson.isNullOrBlank()) {
            runCatching { json.decodeFromString<AppSettings>(storedJson) }.getOrNull()
        } else {
            null
        } ?: AppSettings()

        val storedActiveId = prefs[activeProfileIdKey]
        val activeId = when {
            storedActiveId == null -> parsed.activeProfileId
            storedActiveId < 0L -> null
            else -> storedActiveId
        }
        return parsed.copy(activeProfileId = activeId)
    }

    private fun writeSettings(prefs: androidx.datastore.preferences.core.MutablePreferences, value: AppSettings) {
        prefs[settingsJsonKey] = json.encodeToString(value)
        prefs[activeProfileIdKey] = value.activeProfileId ?: ACTIVE_PROFILE_NONE
    }

    companion object {
        private const val ACTIVE_PROFILE_NONE = -1L
    }
}
