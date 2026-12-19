package io.github.tomorisuki2333.blockerai.hook

import io.github.tomorisuki2333.blockerai.ai.MarkedAiUser
import io.github.tomorisuki2333.blockerai.ai.MarkedAiUserStore
import io.github.tomorisuki2333.blockerai.core.CommentFilterEngine
import io.github.tomorisuki2333.blockerai.core.DetectionMode
import io.github.tomorisuki2333.blockerai.core.FilterConfig
import io.github.tomorisuki2333.blockerai.core.SubReplyMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.lang.reflect.Proxy

/**
 * Verifies reflective extraction and in-place mutation against host-shaped K*, Java Protobuf,
 * native `comment3` dialog, and KNTR Compose menu stubs.
 */
class BiliCommentHookReflectionTest {

    // Mimics com.bapis.bilibili.main.community.reply.v1.KMemberV2.c (Basic)
    class FakeKBasic(private val name: String, private val mid: Long = 0L) {
        fun getName(): String = name
        fun getMid(): Long = mid
    }

    class FakeKMemberV2(private val basic: FakeKBasic?) {
        fun getBasic(): FakeKBasic? = basic
    }

    class FakeKMember(private val name: String, private val mid: Long = 0L) {
        fun getName(): String = name
        fun getMid(): Long = mid
    }

    class FakeKContent(private val message: String) {
        fun getMessage(): String = message
    }

    // Mimics KReplyInfo field layout (10 long fields ending with count)
    class FakeKReplyInfo(
        @JvmField val a: MutableList<FakeKReplyInfo>,
        @JvmField val b: Long, // id
        @JvmField val c: Long, // oid
        @JvmField val d: Long = 1L, // type
        @JvmField val e: Long = 0L, // mid
        @JvmField val f: Long = 0L, // root
        @JvmField val g: Long = 0L, // parent
        @JvmField val h: Long = 0L, // dialog
        @JvmField val i: Long = 0L, // like
        @JvmField val j: Long = 0L, // ctime
        @JvmField val k: Long = a.size.toLong(), // count
        private val content: FakeKContent,
        private val member: FakeKMember? = null,
        private val memberV2: FakeKMemberV2? = null
    ) {
        fun getReplies(): List<FakeKReplyInfo> = a
        fun getId(): Long = b
        fun getOid(): Long = c
        fun getMid(): Long = e
        fun getCount(): Long = k
        fun getContent(): FakeKContent = content
        fun getMember(): FakeKMember? = member
        fun getMemberV2(): FakeKMemberV2? = memberV2
    }

    // Mimics KNTR Compose's `Lcno1;` (`MoreMenuOverlay`)
    class FakeMoreMenuOverlay(
        private val commentId: Long,
        private val authorMid: Long,
        private val authorName: String,
        private val rawText: String,
        private val currentUserMid: Long
    ) {
        override fun toString(): String =
            "MoreMenuOverlay(cardId=1, commentId=$commentId, rootCommentId=0, parentCommentId=0, " +
                "authorMid=$authorMid, authorName=$authorName, presetReplyText=回复 @$authorName :, " +
                "rawText=$rawText, upMid=100, currentUserMid=$currentUserMid, isTopComment=false)"
    }

    @Test
    fun hostReflectUpdatesKReplyCountAndFindsBackingListField() {
        val sub = FakeKReplyInfo(
            a = mutableListOf(),
            b = 20L,
            c = 100L,
            e = 77777L,
            k = 0L,
            content = FakeKContent("hello"),
            member = FakeKMember("路人", 77777L)
        )
        val root = FakeKReplyInfo(
            a = mutableListOf(sub),
            b = 10L,
            c = 100L,
            e = 88888L,
            k = 5L,
            content = FakeKContent("主楼"),
            memberV2 = FakeKMemberV2(FakeKBasic("普通UP", 88888L))
        )

        val field = HostReflect.findBackingListField(root, root.getReplies())
        assertEquals("a", field?.name)
        assertEquals(88888L, HostReflect.callZeroArg(root, "getMid"))

        HostReflect.updateKReplyCount(root, expectedOldCount = 5L, newCount = 4L)
        assertEquals(4L, root.getCount())

        // Guard: if expectedOldCount does not match, field is untouched
        HostReflect.updateKReplyCount(root, expectedOldCount = 999L, newCount = 1L)
        assertEquals(4L, root.getCount())

        val compiled = CommentFilterEngine.compile(
            FilterConfig(detectionMode = DetectionMode.HEURISTIC_ONLY, subReplyMode = SubReplyMode.ONLY)
        )
        assertEquals(false, compiled.isBlocked("普通UP", "主楼"))
    }

    @Test
    fun extractsTargetCommentFromComment3DialogEvenWhenProxyWrapped() {
        val fakeUser = object {
            @JvmField val a: Long = 354678901L
            @JvmField val b: String = "https://i0.hdslb.com/face.jpg"
            @JvmField val e: String = "阿彬家的大肥鱼"
            override fun toString(): String =
                "User(mid=$a, face=$b, avatar=null, vip=null, name=$e, nameRender=null, handle=)"
        }
        val fakeHeader = object {
            @JvmField val a: Any = fakeUser
            override fun toString(): String = "Header(user=$fakeUser, desc=null)"
        }
        val fakeContentL = object {
            @JvmField val a: String = "他是我家人，这就够了"
        }
        val fakeTranslatable = object {
            @JvmField val a: Any = fakeContentL
            override fun toString(): String = "Translatable(content=$fakeContentL, vote=null)"
        }
        val fakeCommentItem = com.bilibili.app.comment3.data.model.CommentItem(
            a = 299999888L,
            h = fakeHeader,
            i = fakeTranslatable
        )
        val fakeDispatcher = Any()
        val fakeCommentCtx = object {
            fun getDispatcher(): Any = fakeDispatcher
        }
        val fakePageType = com.bilibili.app.comment3.ui.view.d()
        val rawClickFn = object : Function1<Any?, Unit> {
            @JvmField val b: Any = fakeCommentItem
            @JvmField val c: Any = fakeCommentCtx
            @JvmField val d: Any = fakePageType
            @JvmField val h: String = "他是我家人，这就够了"
            override fun invoke(p1: Any?) = Unit
        }
        // Wrap with a dynamic Proxy just like BiliRoaming's CopyCommentHook does
        @Suppress("UNCHECKED_CAST")
        val proxiedFn = Proxy.newProxyInstance(
            Function1::class.java.classLoader,
            arrayOf(Function1::class.java)
        ) { _, method, args ->
            method.invoke(rawClickFn, *(args ?: emptyArray()))
        } as Function1<Any?, Unit>

        val fakeDialog = object {
            @JvmField val M: Function1<Any?, Unit> = proxiedFn
        }

        val info = CommentMenuExtractor.extractFromComment3Dialog(fakeDialog)
        assertNotNull(info)
        assertEquals(354678901L, info!!.mid)
        assertEquals("阿彬家的大肥鱼", info.authorName)
        assertEquals("他是我家人，这就够了", info.message)
        assertEquals(299999888L, info.rpid)
        assertEquals(fakePageType, info.pageType)
        assertEquals(fakeDispatcher, info.dispatcher)
    }

    @Test
    fun extractsTargetCommentFromKntrMoreMenuOverlayAndSkipsSelf() {
        val other = FakeMoreMenuOverlay(
            commentId = 88990011L,
            authorMid = 44556677L,
            authorName = "干饭小鲸鱼",
            rawText = "家里多这么一只，\n热闹不少。",
            currentUserMid = 112233L
        )
        val extracted = CommentMenuExtractor.extractFromKntrOverlay(other)
        assertNotNull(extracted)
        assertEquals(44556677L, extracted!!.mid)
        assertEquals("干饭小鲸鱼", extracted.authorName)
        assertEquals("家里多这么一只，\n热闹不少。", extracted.message)
        assertEquals(88990011L, extracted.rpid)

        val self = FakeMoreMenuOverlay(
            commentId = 88990012L,
            authorMid = 112233L,
            authorName = "我自己",
            rawText = "测试",
            currentUserMid = 112233L
        )
        assertNull(CommentMenuExtractor.extractFromKntrOverlay(self))
    }

    @Test
    fun markedAiUserStoreJsonRoundTripAndJsonlExport() {
        val users = listOf(
            MarkedAiUser(mid = 1001L, authorName = "测试肥鱼", sampleMessage = "这条鱼好肥", markedAtMs = 1700000000000L),
            MarkedAiUser(mid = 1002L, authorName = "纯UID屏蔽", sampleMessage = "", markedAtMs = 1700000001000L)
        )
        val encoded = MarkedAiUserStore.encodeJson(users)
        val decoded = MarkedAiUserStore.decodeJson(encoded)
        assertEquals(2, decoded.size)
        assertEquals(1001L, decoded[0].mid)
        assertEquals("测试肥鱼", decoded[0].authorName)
        assertEquals("这条鱼好肥", decoded[0].sampleMessage)

        val jsonl = MarkedAiUserStore.exportAsTrainingJsonl(decoded)
        assertTrue(jsonl.contains("\"message\":\"这条鱼好肥\""))
        assertTrue(jsonl.contains("\"label\":1"))
        assertEquals(1, jsonl.lines().count { it.isNotBlank() })
    }
}

