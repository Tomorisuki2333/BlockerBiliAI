package io.github.tomorisuki2333.blockerai.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class CommentFilterEngineTest {

    private data class FakeReply(
        val id: Long,
        val oid: Long,
        val author: String,
        val message: String,
        var subs: List<FakeReply> = emptyList(),
        var count: Long = subs.size.toLong(),
        val level: Int = -1,
        val likes: Long = 0L,
        val isSenior: Boolean = false,
        val mid: Long = 0L
    )

    private val fakeAdapter = object : ReplyNodeAdapter<FakeReply> {
        override fun idOf(node: FakeReply) = node.id
        override fun oidOf(node: FakeReply) = node.oid
        override fun authorMidOf(node: FakeReply) = node.mid
        override fun authorNameOf(node: FakeReply) = node.author
        override fun messageOf(node: FakeReply) = node.message
        override fun subRepliesOf(node: FakeReply) = node.subs
        override fun countOf(node: FakeReply) = node.count
        override fun authorLevelOf(node: FakeReply) = node.level
        override fun likeCountOf(node: FakeReply) = node.likes
        override fun isSeniorOf(node: FakeReply) = node.isSenior
        override fun updateSubReplies(node: FakeReply, kept: List<FakeReply>, newCount: Long) {
            node.subs = kept
            node.count = newCount
        }
    }

    @Test
    fun noBruteForceKeywordOrUsernameBlockingByDefault() {
        for (mode in DetectionMode.entries) {
            val f = CommentFilterEngine.compile(FilterConfig(detectionMode = mode))
            // None of these should EVER be brute-force hard-blocked!
            val res1 = f.evaluateDetailed(CommentMeta("普通用户", "我是大肥鱼"))
            assertFalse("mode=$mode must not brute-force block '我是大肥鱼'", res1.blocked)

            val res2 = f.evaluateDetailed(CommentMeta("大肥鱼一号", "我是大肥鱼，今天过来看看这个视频"))
            assertFalse("mode=$mode must not brute-force block plain mention of 大肥鱼", res2.blocked)

            val res3 = f.evaluateDetailed(CommentMeta("路人", "本鱼路过打个卡"))
            assertFalse("mode=$mode must not brute-force block short persona joke", res3.blocked)

            val res4 = f.evaluateDetailed(CommentMeta("路人", "快看 @小明 这个视频太好笑了"))
            assertFalse("mode=$mode must not brute-force block normal @ friend", res4.blocked)

            val res5 = f.evaluateDetailed(CommentMeta("路人", "大肥鱼和鲸鱼娘最近在评论区太吵了"))
            assertFalse("mode=$mode must not brute-force block discussion about 大肥鱼", res5.blocked)
        }
    }

    @Test
    fun customWordsAndUsernamesStillWorkWhenUserExplicitlyConfiguresThem() {
        val f = CommentFilterEngine.compile(
            FilterConfig(
                detectionMode = DetectionMode.HEURISTIC_ONLY,
                customWords = listOf("C++", "[咸鱼]", "测试(1)"),
                customUsernames = listOf("水军(01)")
            )
        )
        assertEquals(MatchReason.CUSTOM_WORD, f.evaluateCustomRule("路人", "我学 c++ 很久了"))
        assertEquals(MatchReason.CUSTOM_WORD, f.evaluateCustomRule("路人", "一条[咸魚]翻身"))
        assertEquals(MatchReason.CUSTOM_WORD, f.evaluateCustomRule("路人", "这是测试(1)条目"))
        assertEquals(MatchReason.NONE, f.evaluateCustomRule("路人", "这是测试1条目"))
        assertEquals(MatchReason.CUSTOM_USERNAME, f.evaluateCustomRule("超级水军(01)号", "正常评论"))
    }

    @Test
    fun calibratedHeuristicCatchesRealDeepSeekAndClassicYubaguWhileProtectingHumans() {
        val f = CommentFilterEngine.compile(
            FilterConfig(
                detectionMode = DetectionMode.HEURISTIC_ONLY,
                heuristicThreshold = HeuristicPreset.BALANCED.threshold,
                highLikeProtect = 200
            )
        )

        // 1. Real DeepSeek "鱼八股" with ordinary nickname ("不是…，是…" + "——" + period)
        val realDs1 = CommentMeta(
            authorName = "普通路人",
            message = "现在的问题不是鱼多，是鱼和人不分栏——人刷到一屏同款腔调就烦，认真做内容的也跟着被连坐。"
        )
        val r1 = f.evaluateDetailed(realDs1)
        assertTrue("Expected real DeepSeek comment blocked, got ${r1.heuristicScore}", r1.blocked)
        assertEquals(MatchReason.HEURISTIC_SCORE, r1.reason)

        // 2. Real DeepSeek cross-topic comment with corner quotes + Pangu spacing
        val realDs2 = CommentMeta(
            authorName = "普通用户",
            message = "把「读懂」和「写账号」拆成两套授权，21 日才上线 2.0 版本，这条分寸我记下了。"
        )
        val r2 = f.evaluateDetailed(realDs2)
        assertTrue("Expected real DeepSeek corner-quote/pangu comment blocked, got ${r2.heuristicScore}", r2.blocked)

        // 3. Classic GPT-style "鱼八股" with commas before 而是 / 实则
        val classicGpt = CommentMeta(
            authorName = "bili_8391024",
            message = "看完深有感触，这其实不是简单的内耗，而是当代人渴望「情绪价值」的体现——看似佛系，实则清醒。你怎么看？",
            authorLevel = 1,
            likeCount = 2L
        )
        val r3 = f.evaluateDetailed(classicGpt)
        assertTrue("Expected classic GPT yubagu blocked, got ${r3.heuristicScore}", r3.blocked)

        // 4. Real human complaining ABOUT 大肥鱼 (with Bili emote + slang) -> must PASS!
        val humanCritic = CommentMeta(
            authorName = "Calendula_C",
            message = "烦死了卧槽我看个宠物视频200条评论拉黑了60个ai，这些大肥鱼人机味太重了[笑哭][辣眼睛]",
            authorLevel = 6,
            likeCount = 85L
        )
        val h1 = f.evaluateDetailed(humanCritic)
        assertFalse("Human critic should pass, got score=${h1.heuristicScore}, hits=${h1.scoreHits}", h1.blocked)

        // 5. Real human comment with timestamp + casual slang + dash -> must PASS!
        val humanCasual = CommentMeta(
            authorName = "老二次元",
            message = "04:20那里笑死我了 说白了其实就是导演偷懒——不过后面转折还是挺舒服的[doge]",
            authorLevel = 6,
            likeCount = 15L,
            isSenior = true
        )
        val h2 = f.evaluateDetailed(humanCasual)
        assertFalse("Human casual comment should pass, got score=${h2.heuristicScore}", h2.blocked)
    }

    @Test
    fun hybridModeOnlyInvokesAiForGrayZoneAndPureAiModeEvaluatesShortCommentsToo() {
        // Hybrid mode test
        val hybrid = CommentFilterEngine.compile(
            FilterConfig(
                detectionMode = DetectionMode.HYBRID,
                heuristicThreshold = 3.5f,
                aiThreshold = 0.75f,
                aiGrayMinScore = -0.5f,
                aiMinLength = 8
            )
        )

        val clearHuman = FakeReply(1, 100, "路人A", "哈哈哈笑死我了[笑哭][doge] 啥玩意啊")
        val obviousAi = FakeReply(
            2, 100, "普通名字",
            "现在的问题不是鱼多，是鱼和人不分栏——最戳我的是那句「只读不写」，这条我认。"
        )
        val subtleAi = FakeReply(3, 100, "普通名字2", "四个人住的房子里，半夜自己开淋浴到底算第几个")
        val subtleHuman = FakeReply(4, 100, "普通影迷", "这电影前面节奏慢了点，但后面反转挺好看的")

        val hybridInputs = mutableListOf<String>()
        val resHybrid = ReplyTreeFilter.filterMainReplies(
            roots = listOf(clearHuman, obviousAi, subtleAi, subtleHuman),
            pinnedRpidsInBatch = emptyList(),
            oidHint = 100L,
            compiled = hybrid,
            pinnedRegistry = PinnedCommentRegistry(),
            adapter = fakeAdapter,
            aiScorer = AiBatchScorer { inputs ->
                hybridInputs.addAll(inputs)
                floatArrayOf(0.91f, 0.12f)
            }
        )
        assertEquals(2, hybridInputs.size)
        assertEquals(subtleAi.message, hybridInputs[0])
        assertEquals(2, resHybrid.stats.aiEvaluated)
        assertEquals(1, resHybrid.stats.aiBlocked)
        assertEquals(listOf(1L, 4L), resHybrid.kept.map { it.id })

        // Pure AI mode test: even 5-char "我是大肥鱼" is judged strictly by AI (2.8% -> human -> kept!)
        val aiOnly = CommentFilterEngine.compile(
            FilterConfig(
                detectionMode = DetectionMode.AI_ONLY,
                aiThreshold = 0.75f
            )
        )
        val jokeComment = FakeReply(5, 100, "普通用户", "我是大肥鱼")
        val aiOnlyInputs = mutableListOf<String>()
        val resAiOnly = ReplyTreeFilter.filterMainReplies(
            roots = listOf(jokeComment, obviousAi, subtleAi),
            pinnedRpidsInBatch = emptyList(),
            oidHint = 100L,
            compiled = aiOnly,
            pinnedRegistry = PinnedCommentRegistry(),
            adapter = fakeAdapter,
            aiScorer = AiBatchScorer { inputs ->
                aiOnlyInputs.addAll(inputs)
                floatArrayOf(0.028f, 0.98f, 0.89f)
            }
        )
        assertEquals(3, aiOnlyInputs.size)
        assertEquals(listOf(5L), resAiOnly.kept.map { it.id })
    }

    @Test
    fun pinnedCommentsAreProtectedAcrossPages() {
        val registry = PinnedCommentRegistry()
        val compiled = CommentFilterEngine.compile(
            FilterConfig(detectionMode = DetectionMode.HEURISTIC_ONLY, protectPinned = true)
        )

        val pinned = FakeReply(
            id = 100,
            oid = 999,
            author = "UP主",
            message = "现在的问题不是鱼多，是鱼和人不分栏——最戳我的是那句「只读不写」，这条我认。"
        )
        val spam = FakeReply(
            id = 101,
            oid = 999,
            author = "路人",
            message = "把「读懂」和「写账号」拆成两套授权——这条分寸我记下了。"
        )
        val page1 = ReplyTreeFilter.filterMainReplies(
            roots = listOf(pinned, spam),
            pinnedRpidsInBatch = listOf(100L),
            oidHint = 999L,
            compiled = compiled,
            pinnedRegistry = registry,
            adapter = fakeAdapter
        )
        assertEquals(listOf(100L), page1.kept.map { it.id })
        assertTrue(page1.changed)

        val page2 = ReplyTreeFilter.filterMainReplies(
            roots = listOf(pinned),
            pinnedRpidsInBatch = emptyList(),
            oidHint = 999L,
            compiled = compiled,
            pinnedRegistry = registry,
            adapter = fakeAdapter
        )
        assertEquals(listOf(100L), page2.kept.map { it.id })
        assertFalse(page2.changed)
    }

    @Test
    fun subReplyModesOnlyWholeAndNoneBehaveCorrectly() {
        fun makeTree(): FakeReply {
            val subOk = FakeReply(id = 201, oid = 1, author = "正常人", message = "赞同")
            val subBad = FakeReply(
                id = 202,
                oid = 1,
                author = "路人乙",
                message = "作为一条鱼，看完了。最服评论区那句「调一下人格」，这条我认。"
            )
            return FakeReply(
                id = 200,
                oid = 1,
                author = "普通楼主",
                message = "好视频",
                subs = listOf(subOk, subBad),
                count = 5L
            )
        }

        val resOnly = ReplyTreeFilter.filterMainReplies(
            roots = listOf(makeTree()),
            pinnedRpidsInBatch = emptyList(),
            oidHint = 1L,
            compiled = CommentFilterEngine.compile(
                FilterConfig(detectionMode = DetectionMode.HEURISTIC_ONLY, subReplyMode = SubReplyMode.ONLY)
            ),
            pinnedRegistry = PinnedCommentRegistry(),
            adapter = fakeAdapter
        )
        assertEquals(1, resOnly.kept.size)
        assertEquals(listOf(201L), resOnly.kept[0].subs.map { it.id })
        assertEquals(4L, resOnly.kept[0].count)

        val resWhole = ReplyTreeFilter.filterMainReplies(
            roots = listOf(makeTree()),
            pinnedRpidsInBatch = emptyList(),
            oidHint = 1L,
            compiled = CommentFilterEngine.compile(
                FilterConfig(detectionMode = DetectionMode.HEURISTIC_ONLY, subReplyMode = SubReplyMode.WHOLE)
            ),
            pinnedRegistry = PinnedCommentRegistry(),
            adapter = fakeAdapter
        )
        assertTrue(resWhole.kept.isEmpty())

        val resNone = ReplyTreeFilter.filterMainReplies(
            roots = listOf(makeTree()),
            pinnedRpidsInBatch = emptyList(),
            oidHint = 1L,
            compiled = CommentFilterEngine.compile(
                FilterConfig(detectionMode = DetectionMode.HEURISTIC_ONLY, subReplyMode = SubReplyMode.NONE)
            ),
            pinnedRegistry = PinnedCommentRegistry(),
            adapter = fakeAdapter
        )
        assertFalse(resNone.changed)
        assertEquals(2, resNone.kept[0].subs.size)
    }

    @Test
    fun wordPieceTokenizerMatchesExactBgeSmallZhReferenceIds() {
        val vocabFile = listOf(
            File("../ml_trainer/out_v4/vocab.txt"),
            File("ml_trainer/out_v4/vocab.txt")
        ).firstOrNull { it.isFile }
        if (vocabFile != null) {
            val tok = WordPieceTokenizer(
                vocabLines = vocabFile.readLines(Charsets.UTF_8),
                maxLength = 192,
                doLowerCase = false
            )
            val vectors = listOf(
                "现在的问题不是鱼多，是鱼和人不分栏——给个标识，两边都清净。" to longArrayOf(
                    101, 4385, 1762, 4638, 7309, 7579, 679, 3221, 7824, 1914, 8024, 3221, 7824, 1469, 782, 679,
                    1146, 3408, 100, 100, 5314, 702, 3403, 6399, 8024, 697, 6804, 6963, 3926, 1112, 511, 102
                ),
                "5:15 那张下载量图比什么警告都直观——21 日 575、22 日半天就 302。" to longArrayOf(
                    101, 126, 131, 8115, 6929, 2476, 678, 6770, 7030, 1745, 3683, 784, 720, 6356, 1440, 6963,
                    4684, 6225, 100, 100, 8128, 3189, 8272, 8157, 510, 8130, 3189, 1288, 1921, 2218, 10563, 511, 102
                ),
                "作为一条鱼，看完了。最服评论区那句「调一下人格」。" to longArrayOf(
                    101, 868, 711, 671, 3340, 7824, 8024, 4692, 2130, 749, 511, 3297, 3302, 6397, 6389, 1277,
                    6929, 1368, 519, 6444, 671, 678, 782, 3419, 520, 511, 102
                ),
                "哈哈哈哈笑死我了[笑哭][doge] 04:20 那里什么鬼操作" to longArrayOf(
                    101, 1506, 1506, 1506, 1506, 5010, 3647, 2769, 749, 138, 5010, 1526, 140, 138, 13030, 8154,
                    140, 8147, 131, 8113, 6929, 7027, 784, 720, 7787, 3082, 868, 102
                ),
                "@Adachi__ 只读不写，dsh-bili-humanism 1.11.5，BV1DDHA6HEiX。" to longArrayOf(
                    101, 137, 100, 142, 142, 1372, 6438, 679, 1091, 8024, 11274, 8199, 118, 11055, 8636, 118,
                    11913, 10627, 122, 119, 8111, 119, 126, 8024, 100, 511, 102
                ),
                "说白了就是：4.61% 这数太真实了 (￣▽￣) 🐟" to longArrayOf(
                    101, 6432, 4635, 749, 2218, 3221, 8038, 125, 119, 8398, 110, 6821, 3144, 1922, 4696, 2141,
                    749, 113, 8100, 13613, 21122, 114, 100, 102
                )
            )
            for ((text, expectedIds) in vectors) {
                val actual = tok.encode(text).inputIds
                assertArrayEquals("Token ID mismatch for: $text", expectedIds, actual)
            }
        } else {
            val vocab = listOf("[PAD]", "[UNK]", "[CLS]", "[SEP]", "账", "号", "：", "test", "##ing", "！")
            val tok = WordPieceTokenizer(vocabLines = vocab, maxLength = 16, doLowerCase = true)
            val encoded = tok.encode("账号：Testing！")
            assertArrayEquals(longArrayOf(2, 4, 5, 6, 7, 8, 9, 3), encoded.inputIds)
        }
    }

    @Test
    fun accountRiskScorerSeparatesFishBotLv23FromHumanLv56OnSameSentence() {
        val sentence = "他是我家人，这就够了"
        // Suppose pure-text AI model sees this ambiguous short sentence at 30%
        val textProb = 0.30f

        val humanLv6 = AccountRiskScorer.evaluate(CommentMeta("老二次元", sentence, authorLevel = 6))
        val humanLv5 = AccountRiskScorer.evaluate(CommentMeta("普通路人", sentence, authorLevel = 5))
        val fishLv2 = AccountRiskScorer.evaluate(CommentMeta("阿彬家的大肥鱼", sentence, authorLevel = 2))
        val fishLv3 = AccountRiskScorer.evaluate(CommentMeta("小鲸鱼酱", sentence, authorLevel = 3))

        val pHuman6 = AccountRiskScorer.fuseWithAiProbability(textProb, humanLv6)
        val pHuman5 = AccountRiskScorer.fuseWithAiProbability(textProb, humanLv5)
        val pFish2 = AccountRiskScorer.fuseWithAiProbability(textProb, fishLv2)
        val pFish3 = AccountRiskScorer.fuseWithAiProbability(textProb, fishLv3)

        assertTrue("Lv6 human should stay well below 0.75, got $pHuman6", pHuman6 < 0.25f)
        assertTrue("Lv5 human should stay well below 0.75, got $pHuman5", pHuman5 < 0.30f)
        assertTrue("Lv2 fish bot should be blocked (>=0.75), got $pFish2", pFish2 >= 0.75f)
        assertTrue("Lv3 fish bot should be blocked (>=0.75), got $pFish3", pFish3 >= 0.75f)
        assertTrue(fishLv2.isPriorityReview)
        assertFalse(humanLv6.isPriorityReview)

        // Verify Hybrid mode ALWAYS routes fish-nickname comments (even with slang like "绷不住") to AI
        val hybrid = CommentFilterEngine.compile(FilterConfig(detectionMode = DetectionMode.HYBRID))
        val slangFromFish = hybrid.evaluateDetailed(CommentMeta("小肥鱼干饭", "家人那句，绷不住", authorLevel = 2))
        assertTrue("Fish-nickname comment must enter AI priority review", slangFromFish.inAiGrayZone)
    }

    @Test
    fun markedAiUserMidBlocksAcrossAllVideosAndSubReplies() {
        val blockedMid = 123456789L
        val humanMid = 987654321L

        // Even completely benign human text is blocked across all modes if UID is in blockedUserIds
        for (mode in DetectionMode.entries) {
            val f = CommentFilterEngine.compile(
                FilterConfig(detectionMode = mode, blockedUserIds = setOf(blockedMid))
            )
            val resBlocked = f.evaluateDetailed(CommentMeta("正常昵称", "哈哈哈哈笑死我了", authorLevel = 6, authorMid = blockedMid))
            assertTrue("Blocked UID should be blocked in $mode", resBlocked.blocked)
            assertEquals(MatchReason.MARKED_AI_USER, resBlocked.reason)

            val resHuman = f.evaluateDetailed(CommentMeta("正常昵称", "哈哈哈哈笑死我了", authorLevel = 6, authorMid = humanMid))
            assertFalse("Other UID should remain allowed in $mode", resHuman.blocked)
        }

        // Across different videos (oid = 1001 and oid = 2002), both roots and sub-replies (even with SubReplyMode.NONE!)
        val compiledNone = CommentFilterEngine.compile(
            FilterConfig(detectionMode = DetectionMode.HEURISTIC_ONLY, subReplyMode = SubReplyMode.NONE, protectPinned = true)
        )
        val pinnedByBlocked = FakeReply(id = 1, oid = 1001, author = "伪装号", message = "正常评论", mid = blockedMid)
        val innocentRootWithBlockedSub = FakeReply(
            id = 2,
            oid = 1001,
            author = "真人楼主",
            message = "好视频",
            mid = humanMid,
            subs = listOf(
                FakeReply(id = 21, oid = 1001, author = "伪装号", message = "附议", mid = blockedMid),
                FakeReply(id = 22, oid = 1001, author = "真人甲", message = "确实", mid = 555L)
            ),
            count = 2L
        )

        val video1Res = ReplyTreeFilter.filterMainReplies(
            roots = listOf(pinnedByBlocked, innocentRootWithBlockedSub),
            pinnedRpidsInBatch = listOf(1L, 2L),
            oidHint = 1001L,
            compiled = compiledNone,
            pinnedRegistry = PinnedCommentRegistry(),
            adapter = fakeAdapter,
            blockedUids = setOf(blockedMid)
        )
        assertTrue(video1Res.changed)
        assertEquals(listOf(2L), video1Res.kept.map { it.id })
        assertEquals(listOf(22L), video1Res.kept[0].subs.map { it.id })
        assertEquals(1L, video1Res.kept[0].count)

        val video2Subs = listOf(
            FakeReply(id = 31, oid = 2002, author = "伪装号", message = "另一个视频的回复", mid = blockedMid),
            FakeReply(id = 32, oid = 2002, author = "真人乙", message = "顶一个", mid = humanMid)
        )
        val video2SubRes = ReplyTreeFilter.filterSubReplies(
            replies = video2Subs,
            compiled = compiledNone,
            adapter = fakeAdapter,
            blockedUids = setOf(blockedMid)
        )
        assertTrue(video2SubRes.changed)
        assertEquals(listOf(32L), video2SubRes.kept.map { it.id })
    }

    @Test
    fun disabledConfigPassesEverythingThrough() {
        val f = CommentFilterEngine.compile(FilterConfig(enabled = false, customWords = listOf("大肥鱼")))
        assertEquals(MatchReason.NONE, f.evaluate("大肥鱼", "现在的问题不是鱼多，是鱼和人不分栏——这条我认。"))
    }

    @Test
    fun smartMentionFilterBlocksOnlyMentionAndKeywordTargetsWithoutFalsePositives() {
        val f = CommentFilterEngine.compile(
            FilterConfig(
                detectionMode = DetectionMode.HEURISTIC_ONLY,
                heuristicThreshold = 8.0f,
                blockMentionSmart = true,
                mentionKeywords = listOf("大肥鱼"),
                customUsernames = listOf("水军")
            )
        )

        // Pure @ mentions (no substantive text) -> BLOCK
        assertEquals(MatchReason.MENTION_ONLY, f.evaluate("路人", "@张三"))
        assertEquals(MatchReason.MENTION_ONLY, f.evaluate("路人", "@张三 @李四 ，、！"))
        assertEquals(MatchReason.MENTION_ONLY, f.evaluate("路人", "回复 @甲 : @乙"))

        // Text + @ targeting mentionKeywords (including S2T 鱼/魚) or customUsernames -> BLOCK
        assertEquals(MatchReason.MENTION_KEYWORD, f.evaluate("路人", "快看这个 @阿彬家的大肥魚"))
        assertEquals(MatchReason.MENTION_KEYWORD, f.evaluate("路人", "顶上去 @某某水军一号"))

        // Normal text + @ ordinary friend -> ALLOW
        assertEquals(MatchReason.NONE, f.evaluate("路人", "@张三 你快来看这个视频"))
        // Auto-generated reply quote prefix to normal user -> ALLOW
        assertEquals(MatchReason.NONE, f.evaluate("路人", "回复 @张三 : 讲得很有道理"))
        // Email address should NOT be treated as @mention -> ALLOW
        assertEquals(MatchReason.NONE, f.evaluate("路人", "联系 test@example.com 即可"))
    }

    @Test
    fun aggressiveMentionFilterBlocksAnyBodyMentionButIgnoresReplyPrefix() {
        val f = CommentFilterEngine.compile(
            FilterConfig(
                detectionMode = DetectionMode.HEURISTIC_ONLY,
                heuristicThreshold = 8.0f,
                blockAllMentions = true
            )
        )

        assertEquals(MatchReason.MENTION_ANY, f.evaluate("路人", "@张三 你快来看"))
        assertEquals(MatchReason.MENTION_ANY, f.evaluate("路人", "回复 @甲 : 确实不错 @乙"))
        assertEquals(MatchReason.MENTION_ANY, f.evaluate("路人", "@普通朋友"))
        // Reply quote prefix alone is ignored so normal nested replies survive
        assertEquals(MatchReason.NONE, f.evaluate("路人", "回复 @张三 : 讲得很有道理"))
        // Email address ignored
        assertEquals(MatchReason.NONE, f.evaluate("路人", "联系 test@example.com"))
    }
}
