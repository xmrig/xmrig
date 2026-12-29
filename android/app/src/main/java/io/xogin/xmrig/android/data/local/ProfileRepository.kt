package io.xogin.xmrig.android.data.local

import android.content.Context
import io.xogin.xmrig.android.data.model.BuiltInPoolTemplates
import io.xogin.xmrig.android.data.model.CpuPreset
import io.xogin.xmrig.android.data.model.MiningProfile
import io.xogin.xmrig.android.data.model.PoolConfig
import io.xogin.xmrig.android.data.model.RandomXMode
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.onStart
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

class ProfileRepository(private val dao: ProfileDao) {
    constructor(context: Context) : this(AppDatabase.getInstance(context).profileDao())

    private val json = Json {
        ignoreUnknownKeys = true
        isLenient = true
        encodeDefaults = true
    }

    private val seedMutex = Mutex()

    val profiles: Flow<List<MiningProfile>> = dao.observeAll()
        .onStart { ensureSeeded() }
        .map { entities -> entities.mapNotNull { entity -> toDomain(entity) } }

    val profilesFlow: Flow<List<MiningProfile>> get() = profiles

    fun observeAll(): Flow<List<MiningProfile>> = profiles

    suspend fun ensureDefaultProfile(): Long {
        ensureSeeded()
        return dao.getAll().firstOrNull()?.id ?: 0L
    }

    suspend fun ensureSeeded() {
        seedMutex.withLock {
            if (dao.count() == 0) {
                val now = System.currentTimeMillis()
                val starter = createDefaultProfile(now)
                dao.upsert(toEntity(starter))
            }
        }
    }

    suspend fun save(profile: MiningProfile): Long {
        val now = System.currentTimeMillis()
        val normalized = profile.copy(
            updatedAtMs = if (profile.updatedAtMs > 0L) profile.updatedAtMs else now
        )
        return dao.upsert(toEntity(normalized))
    }

    suspend fun delete(profile: MiningProfile) {
        if (profile.id != 0L) {
            dao.deleteById(profile.id)
        }
    }

    suspend fun deleteById(id: Long) {
        dao.deleteById(id)
    }

    suspend fun deleteAll() {
        dao.deleteAll()
    }

    suspend fun getById(id: Long): MiningProfile? = dao.getById(id)?.let { toDomain(it) }

    suspend fun saveProfile(profile: MiningProfile): Long = save(profile)

    suspend fun deleteProfile(id: Long) = deleteById(id)

    suspend fun getAllOnce(): List<MiningProfile> = dao.getAll().mapNotNull { toDomain(it) }

    suspend fun duplicate(profileId: Long): Long? {
        val original = getById(profileId) ?: return null
        return duplicate(original)
    }

    suspend fun duplicate(profile: MiningProfile): Long {
        val copy = profile.copy(
            id = 0L,
            name = "${profile.name} (Copy)",
            updatedAtMs = System.currentTimeMillis()
        )
        return save(copy)
    }

    suspend fun duplicateProfile(profile: MiningProfile): Long = duplicate(profile)

    fun createDefaultProfile(nowMs: Long = System.currentTimeMillis()): MiningProfile {
        val template = BuiltInPoolTemplates.firstOrNull { it.id == "moneroocean" }
            ?: BuiltInPoolTemplates.first()
        return MiningProfile(
            name = template.displayName,
            primaryPool = PoolConfig(
                url = template.url,
                user = "",
                pass = "x",
                rigId = "",
                algo = template.algo,
                coin = template.coin,
                tls = template.tls
            ),
            failoverPools = emptyList(),
            randomXMode = RandomXMode.AUTO,
            cpuPreset = CpuPreset.BALANCED,
            updatedAtMs = nowMs
        )
    }

    private fun toEntity(profile: MiningProfile): ProfileEntity {
        return ProfileEntity(
            id = profile.id,
            name = profile.name,
            payloadJson = json.encodeToString(profile),
            isRawMode = profile.isRawMode,
            updatedAtMs = profile.updatedAtMs
        )
    }

    private fun toDomain(entity: ProfileEntity): MiningProfile? {
        val decoded = runCatching {
            json.decodeFromString<MiningProfile>(entity.payloadJson)
        }.getOrNull() ?: return null
        return decoded.copy(
            id = entity.id,
            name = entity.name,
            isRawMode = entity.isRawMode,
            updatedAtMs = entity.updatedAtMs
        )
    }
}
