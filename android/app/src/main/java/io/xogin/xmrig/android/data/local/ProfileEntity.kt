package io.xogin.xmrig.android.data.local

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "profiles")
data class ProfileEntity(
    @PrimaryKey(autoGenerate = true)
    val id: Long = 0L,
    val name: String,
    val payloadJson: String,
    val isRawMode: Boolean,
    val updatedAtMs: Long
)
