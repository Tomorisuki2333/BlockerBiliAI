package io.github.tomorisuki2333.blockerai.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SharedUidListTest {
    @Test
    fun parseUidOnlyLines() {
        val parsed = SharedUidList.parse("123\n\n456\n")
        assertEquals(setOf(123L, 456L), parsed)
    }

    @Test
    fun emptyFileIsValidEmptyList() {
        assertEquals(emptySet<Long>(), SharedUidList.parse(""))
        assertEquals(emptySet<Long>(), SharedUidList.parse("\n\n"))
    }

    @Test
    fun invalidLineRejectsWholeFile() {
        assertNull(SharedUidList.parse("123\nnickname"))
        assertNull(SharedUidList.parse("0"))
        assertNull(SharedUidList.parse("-8"))
    }

    @Test
    fun mergeDoesNotDropLocalMarks() {
        val effective = EffectiveBlocklist.compute(
            localMarks = listOf(1L, 2L),
            sharedMarks = listOf(2L, 3L),
            localOptOut = listOf(3L),
            syncEnabled = true
        )
        assertEquals(setOf(1L, 2L), effective)
    }

    @Test
    fun disablingSyncKeepsOnlyLocalMarks() {
        val effective = EffectiveBlocklist.compute(
            localMarks = listOf(1L),
            sharedMarks = listOf(9L),
            localOptOut = emptyList(),
            syncEnabled = false
        )
        assertEquals(setOf(1L), effective)
    }

    @Test
    fun uploadRequiresSwitchAndComment() {
        assertFalse(CloudUploadPolicy.canUpload(false, 12L, "有评论"))
        assertFalse(CloudUploadPolicy.canUpload(true, 12L, "  "))
        assertFalse(CloudUploadPolicy.canUpload(true, 0L, "有评论"))
        assertTrue(CloudUploadPolicy.canUpload(true, 12L, "有评论"))
    }
}
