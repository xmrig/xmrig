package io.xogin.xmrig.android.data.local

import android.content.Context
import io.xogin.xmrig.android.data.model.BenchmarkRecord
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

class BenchmarkRepository(private val dao: BenchmarkDao) {
    constructor(context: Context) : this(AppDatabase.getInstance(context).benchmarkDao())

    val history: Flow<List<BenchmarkRecord>> = dao.observeAll()
        .map { entities -> entities.map { toDomain(it) } }

    val recordsFlow: Flow<List<BenchmarkRecord>> get() = history

    fun observeAll(): Flow<List<BenchmarkRecord>> = history

    suspend fun insert(record: BenchmarkRecord): Long {
        return dao.insert(toEntity(record))
    }

    suspend fun save(record: BenchmarkRecord): Long = insert(record)

    suspend fun delete(record: BenchmarkRecord) {
        if (record.id != 0L) {
            dao.deleteById(record.id)
        }
    }

    suspend fun deleteById(id: Long) {
        dao.deleteById(id)
    }

    suspend fun clear() {
        dao.clear()
    }

    suspend fun addRecord(record: BenchmarkRecord): Long = insert(record)

    suspend fun deleteRecord(id: Long) = deleteById(id)

    suspend fun clearAll() = clear()

    suspend fun getAllOnce(): List<BenchmarkRecord> = dao.getAll().map { toDomain(it) }

    private fun toEntity(record: BenchmarkRecord): BenchmarkEntity {
        return BenchmarkEntity(
            id = record.id,
            timestampMs = record.timestampMs,
            sizeLabel = record.sizeLabel,
            algo = record.algo,
            rxMode = record.rxMode,
            threads = record.threads,
            hashrateHps = record.hashrateHps,
            durationSec = record.durationSec,
            hashSum = record.hashSum,
            cpuBrand = record.cpuBrand,
            verified = record.verified
        )
    }

    private fun toDomain(entity: BenchmarkEntity): BenchmarkRecord {
        return BenchmarkRecord(
            id = entity.id,
            timestampMs = entity.timestampMs,
            sizeLabel = entity.sizeLabel,
            algo = entity.algo,
            rxMode = entity.rxMode,
            threads = entity.threads,
            hashrateHps = entity.hashrateHps,
            durationSec = entity.durationSec,
            hashSum = entity.hashSum,
            cpuBrand = entity.cpuBrand,
            verified = entity.verified
        )
    }
}
