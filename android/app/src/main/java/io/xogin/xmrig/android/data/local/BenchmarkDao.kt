package io.xogin.xmrig.android.data.local

import androidx.room.Dao
import androidx.room.Delete
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface BenchmarkDao {
    @Query("SELECT * FROM benchmarks ORDER BY timestampMs DESC, id DESC")
    fun observeAll(): Flow<List<BenchmarkEntity>>

    @Query("SELECT * FROM benchmarks ORDER BY timestampMs DESC, id DESC")
    suspend fun getAll(): List<BenchmarkEntity>

    @Query("SELECT * FROM benchmarks WHERE id = :id LIMIT 1")
    suspend fun getById(id: Long): BenchmarkEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(entity: BenchmarkEntity): Long

    @Delete
    suspend fun delete(entity: BenchmarkEntity)

    @Query("DELETE FROM benchmarks WHERE id = :id")
    suspend fun deleteById(id: Long)

    @Query("DELETE FROM benchmarks")
    suspend fun clear()
}
