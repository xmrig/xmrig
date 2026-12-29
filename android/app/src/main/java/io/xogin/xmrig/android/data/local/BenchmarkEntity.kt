package io.xogin.xmrig.android.data.local

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "benchmarks")
data class BenchmarkEntity(
    @PrimaryKey(autoGenerate = true)
    val id: Long = 0L,
    val timestampMs: Long,
    val sizeLabel: String,
    val algo: String,
    val rxMode: String,
    val threads: Int,
    val hashrateHps: Double,
    val durationSec: Double,
    val hashSum: String,
    val cpuBrand: String,
    val verified: Boolean
)
