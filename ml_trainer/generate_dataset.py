#!/usr/bin/env python3
"""
Generates a diverse, group-split Chinese Bilibili comment dataset (train.jsonl & val.jsonl)
with hard negatives (genuine human long-form technical/film/science comments) and 6 archetypes
of AI "鱼八股" comments.

Also automatically merges any user-collected rows in `custom_samples.jsonl` (JSONL with fields:
{"author": "...", "message": "...", "label": 0|1}).
"""
import json
import os
import random
from pathlib import Path

SEED = 20261218
OUT_DIR = Path(__file__).resolve().parent / "data"
CUSTOM_FILE = Path(__file__).resolve().parent / "custom_samples.jsonl"

# --- Author pools ---
NORMAL_AUTHORS = [
    "咸鱼翻身失败", "午夜吃泡面", "老二次元了", "摸鱼打工人", "清风徐来", "可乐加冰不加糖",
    "代码写不完", "热爱航模的小王", "一只路过的喵", "秋名山老司机", "碳水化合物爱好者",
    "半夜看美食", "星河滚烫", "阿宅今天出门了吗", "橘猫不想减肥", "熬夜冠军", "显卡什么时候降价",
    "普通大学生", "早八人早八魂", "物理课代表", "历史系在读", "吉他手小陈", "咖啡续命",
    "海边散步的狗", "随便起个名字吧", "白开水最好喝", "每天想吃火锅", "数码小白", "二次元浓度超标"
]

SUSPECT_AUTHORS = [
    "bili_48291038", "bili_90318274", "bili_77219043", "bili_19283746", "bili_61029384",
    "深海大肥鱼", "一只小肥魚", "温柔的鲸鱼娘", "星海观察者", "思考的芦苇07", "人间清醒日记",
    "认知觉醒笔记", "情感治愈小站", "夜读随笔", "成长复盘君", "城市观察员_99", "清欢渡",
    "浮生半日谈", "理性看世界", "生活哲思录", "暖心评论员", "静水流深88", "微光同行"
]

# --- Positive (label = 1): AI "鱼八股" components ---
AI_TOPICS = [
    "这段内容", "这个视频", "UP主的观点", "这个现象", "这段故事", "这种变化", "这个细节",
    "这一幕", "这件事", "这个选择", "这种状态", "这段对话", "这个反转", "这种坚持"
]
AI_OPENERS_TRAIN = [
    "看完真的深有感触，", "不得不说，", "刷到这个瞬间沉默了，", "其实仔细想想，",
    "说实话，看到这里突然释怀了，", "这才是真正戳中人心的地方，", "越往后看越有共鸣，",
    "或许很多人都忽略了一点，", "这一段后劲太大了，", "从某种程度上来说，"
]
AI_OPENERS_VAL = [
    "静下心来看完觉得很有启发，", "不可否认的是，", "看完心里五味杂陈，",
    "换个角度去审视的话，", "最打动我的并不是表面那些，"
]

AI_CONTRAST_TRAIN = [
    "{t}从来不是简单的{a}，而是{b}的真实写照。",
    "{t}看似是在讲{a}，实则道出了当代人渴望{b}的底层逻辑。",
    "与其说我们在意的是{a}，不如说我们真正追寻的是{b}。",
    "表面上看这只是一次普通的{a}，但本质上却是关于{b}的深刻隐喻。",
    "{t}不仅精准戳中了现代人的{a}，更把{b}具象化到了极致。",
    "很多时候，让我们动容的并不是{a}本身，而是背后那份难得的{b}。"
]
AI_CONTRAST_VAL = [
    "{t}之所以引发如此强烈的共鸣，不是因为{a}，而是因为它触及了{b}。",
    "外人眼里或许只是{a}，可归根结底，这恰恰体现了人们对{b}的向往。",
    "它没有停留在浅层的{a}，而是用克制的叙事完成了对{b}的解构。"
]

AI_CONCEPTS_A = [
    "情绪宣泄", "自我内耗", "流量博弈", "物质焦虑", "短期爽感", "盲目迎合",
    "焦虑贩卖", "表面热闹", "功利计算", "精致利己", "消费主义陷阱", "浮躁心态",
    "逃避现实", "被动妥协", "信息茧房"
]
AI_CONCEPTS_B = [
    "情绪价值", "松弛感", "双向奔赴", "与自己和解", "边界感", "主体性",
    "精神自洽", "延迟满足", "体面退场", "人间清醒", "同频共振", "正向反馈",
    "内心秩序", "长期主义", "生活底气"
]

AI_MIDDLES_TRAIN = [
    "——在快节奏的当下，能守住这份「{b}」太难得了。",
    "归根结底，成年人的世界从来没有标准答案，能在喧嚣中保持“{b}”本身就是一种降维打击。",
    "换句话说，真正的成熟从来不是强行合群，而是在看清真相后依然选择「{b}」。",
    "说到底，这恰恰说明了为什么越来越多人开始拒绝「{a}」，转而追求更高维度的{b}。",
    "——没有刻意的煽情，却在细水长流中形成了完美的情绪闭环。",
    "某种意义上，这种不疾不徐的克制，反而比大张旗鼓的宣扬更有力量。"
]
AI_MIDDLES_VAL = [
    "——当所有人都陷入「{a}」时，这份清醒就显得格外珍贵。",
    "说白了，人生的破局之道从来不在于外界的评价，而在于重建自己的「{b}」。",
    "不得不承认，这种润物细无声的表达，把「{b}」诠释得淋漓尽致。"
]

AI_CLOSERS_TRAIN = [
    "这或许就是这个作品最迷人的意义吧。",
    "愿每一个正在经历迷茫的人，都能找到属于自己的节奏。",
    "你觉得呢？欢迎评论区聊聊。",
    "对此你怎么看？你有过类似的感受吗？",
    "最好的状态永远是接纳不完美，继续向前走。",
    "值得深思，感谢UP主带来这么有温度的分享。",
    ""
]
AI_CLOSERS_VAL = [
    "大家怎么看这件事呢？",
    "这大概就是生活最本真的魅力所在。",
    "看完确实引人深思，值得反复回味。",
    ""
]

# Archetype 2: Weak-punctuation / subtle AI comments (no dashes/corner quotes!)
AI_SUBTLE_TRAIN = [
    "看完很有触动，其实大家平时压力都挺大的，能在忙碌的生活里看到这样温暖的瞬间，也算是一种难得的治愈吧，希望以后都能越来越好。",
    "我觉得UP主说得特别在理，很多事情换个心态去面对就会完全不一样，毕竟生活是过给自己的，不必太在意别人的眼光，慢慢来就好。",
    "这个视角真的很独特，平时我们总是习惯性地忽略身边的细节，经你这么一分析突然豁然开朗，确实值得好好反思一下。",
    "很有深度的分享，把复杂的问题讲得通俗易懂，既照顾到了普通观众的感受，又留下了足够的思考空间，给用心创作的UP主点赞。",
    "听完这一段感触很深，其实每个人都在用自己的方式努力生活，或许没有绝对的对错，多一份理解与包容，世界就会多一份温柔。",
    "原本只是随便点进来消磨时间，结果不知不觉认真看完了全程，内容扎实又有温度，确实给人带来了不少正能量和启发。",
    "说得太透彻了，现实生活中很多人就是因为想得太多做得太少才陷入焦虑，行动起来往往能化解大部分不必要的担忧。",
    "这种平静而又充满力量的表达方式真的很打动人，让人在浮躁的环境里一下子安静下来，重新审视自己真正想要的是什么。",
    "不管处于人生的哪个阶段，保持独立思考和热爱生活的能力都特别重要，感谢视频带来的这份清醒与力量。",
    "其实人与人之间最珍贵的往往就是这种不言而喻的默契，不需要太多华丽的辞藻，平淡日常里的陪伴才最让人安心。"
]
AI_SUBTLE_VAL = [
    "看完心里暖暖的，在这个什么都追求效率的时代，愿意花时间把一件事认真做好本身就很了不起，祝UP主越做越好。",
    "确实是这样，很多烦恼其实都源于过度比较，学会把注意力拉回到自己身上，才能真正感受到当下的幸福。",
    "这个切入点很巧妙，既回应了大家普遍关心的问题，又给出了切实可行的思路，看完确实收获满满。",
    "有时候慢下来并不是退步，而是为了更好地积蓄力量，希望刷到这条视频的每个人都能被温柔以待。"
]

# Archetype 3: Structured bullet/list AI comments
AI_BULLET_TEMPLATES_TRAIN = [
    "总结一下这个视频的三个核心亮点：\n1. 切入角度非常精准，直击{a}痛点；\n2. 节奏把控克制，把{b}讲得很透彻；\n3. 结尾升华自然，看完引人深思。你怎么看？",
    "看完梳理了两点思考：\n📌 一方面，我们需要警惕{a}带来的隐性消耗；\n📌 另一方面，更要学会建立自己的{b}。\n归根结底，认知差决定了选择的方向。",
    "为什么{t}能火？其实核心在于三点：\n① 精准踩中了大众对{b}的心理需求；\n② 剥离了浮躁的{a}；\n③ 叙事克制且真实。值得点赞！",
    "首先，{t}打破了大家对{a}的刻板印象；其次，它用很细腻的方式呈现了{b}；最后，它留给观众充足的思考余地。总而言之，这是一期含金量极高的作品。"
]
AI_BULLET_TEMPLATES_VAL = [
    "简单提炼下收获：\n1、表面看是{a}，本质上是{b}的缺失；\n2、与其焦虑内耗，不如先从小事做起。\n欢迎大家在评论区交流想法！",
    "💡 看了两遍，觉得最值得记住的是：\n首先不要被{a}裹挟，其次要守住内心的{b}，最后保持长期主义的心态。"
]

# Archetype 4: Persona / Dafeiyu-style & disguised casual AI
AI_PERSONA_TRAIN = [
    "主人别太累啦，本鲸觉得你今天已经做得很棒了，剩下的烦恼交给时间就好呀~",
    "大肥鱼路过摸摸头！与其纠结{a}，不如先好好吃顿饭，保持「{b}」最重要哦！",
    "鯨魚娘覺得這個視頻超級治癒呢，希望主人每天都能收穫滿滿的情緒價值！",
    "哈哈说实话一开始我也没看懂，但冷静下来一想，这不就是典型的「{a}」吗？本质上还是因为缺乏{b}，你觉得呢？",
    "笑死，表面上看大家都在玩梗，实际上每个人心里都渴望一份「{b}」——这大概就是当代年轻人的体面吧。"
]
AI_PERSONA_VAL = [
    "本魚看完只想說，真正的溫柔從來不是討好，而是給彼此留足邊界感，主人要開心呀！",
    "确实有点意思，不过换句话说，这恰恰映射出了现代人对「{b}」的深层焦虑。"
]

# --- Negative (label = 0): Genuine Human Bilibili comments ---
# 1) HARD NEGATIVES: Genuine long-form human comments (technical, film, history, gaming, science)
#    deliberately containing formal punctuation, dashes, colons, numbered points, or "不是…而是…"
HUMAN_HARD_NEG_TRAIN = [
    "稍微科普一下，这里用的并不是传统的单级减速箱，而是行星齿轮配合双离合结构：1. 低速扭矩放大更平滑；2. 换挡顿挫比老款小很多。我去年实测过3000转工况，油温基本稳定在92度左右。",
    "其实原著小说第三卷这段剧情改得挺好的——原版里主角在这里犹豫了整整两章，动画直接删掉心理独白改用雨声和切镜交代，节奏利落多了，就是少了配角那句伏笔台词有点可惜。",
    "作为干了六年注塑模具的来说一句：视频里那个飞边问题大概率不是温度太高，而是合模力不够或者分型面磨损了。之前厂里两台海天250T机台也出过一模一样的毛刺，重新配模研磨以后就好了。",
    "补充一个历史背景：1894年丰岛海战爆发前，北洋水师提督丁汝昌其实多次电报请示先发制人，但李鸿章担心列强调停破裂一直压着没批。所以不是水兵不敢打，而是战略上从一开始就极其被动。",
    "给想入坑这款音游的新手提几个实在建议：1. 流速别一上来就拉到10.5，先从7.5练准度；2. 判定偏移一定用耳机校准，蓝牙延迟太大基本没法打AP；3. 绿条尾判可以早松手。",
    "说一下我用这张卡半年的真实体验——4K高画质玩2077开DLSS质量能稳75帧，满载功耗大概230W，烤机核心68度、热点81度，风扇超过65%转速以后啸叫有点明显，机箱风道不好建议降压超频。",
    "这段和声编配太绝了！副歌进二段的时候贝斯没有直接走根音，而是用了一个半音下行过渡到属七和弦，再加上左声道那把失真吉他的切分扫弦，瞬间把张力顶起来了，混音师加鸡腿。",
    "讲道理，这道红烧肉炒糖色千万别用大火：冰糖下锅小火慢慢化开，看到起密集小泡变成枣红色立刻下肉翻炒，晚五秒就发苦了。我家做这道菜还会放两颗山楂，肉炖四十多分钟就软烂脱骨。",
    "关于内存超频我踩过坑：海力士A-die在AM5平台上跑6400C28比硬冲8000同步分频稳太多，FCLK拉到2133以后AIDA64延迟能压到58ns左右，跑TM5 Extreme三圈零报错才算过关。",
    "纠正一个小错误，视频第6分钟展示的其实不是中华鲟而是达氏鲟，看吻部长度和背骨板数量能分出来。不过剪辑师能找到这么多高清保护区资料已经很用心了，三连支持！",
    "看了原论文补充一下数据：作者实验组样本量是412人，对照组398人，p值0.018，效应量其实偏小（Cohen's d 才0.24）。所以媒体标题写“彻底颠覆认知”太夸张了，顶多算初步相关性。",
    "我去年去川西自驾就是走的这条线——理塘海拔四千多晚上确实睡不好，建议头两天别洗头洗澡，车里备两瓶便携氧气和布洛芬。新都桥十月下旬杨树全黄了，早上七点光线最好拍。",
    "老玩家来说说这版本改动：把一技能CD从6秒加到7.5秒以后，前期对线换血明显亏了，现在出装不能再裸暗影战斧，得先补陨星配抵抗鞋，中期绕后抓射手还是能秒的。",
    "学法律的看这段调解笑出声了：民法典第1198条规定的是安全保障义务人的过错责任，对方自己翻越护栏摔伤，商场只要证明护栏高度达标且有警示牌，根本不用担主责。",
    "提醒一下准备自己换手机电池的朋友：拆后盖加热到80度左右用薄塑料片慢慢划，千万别用金属撬棒捅排线！原装胶带拉断了就滴两滴高纯度无水酒精，等十秒钟电池自己就松了。",
    "清蒸鲈鱼想要不腥记住三件事：鱼鳃和贴骨血一定抠干净，盘底垫姜片葱段架空让蒸汽循环，水开后再上锅蒸8分钟关火焖2分钟，倒掉盘里的腥水再淋热油和蒸鱼豉油。"
]
HUMAN_HARD_NEG_VAL = [
    "做硬件调试的补充一句：示波器抓到这个振铃大概率不是芯片本身坏了，而是探头接地弹簧太长引入了寄生电感。把鳄鱼夹换成最短接地环再测一遍，波形立马干净一半。",
    "其实这部电影前四十分钟的铺垫一点都不拖沓——导演把男主和父亲决裂的细节全藏在餐桌调度里了，二刷的时候看到门口那双旧皮鞋才反应过来后面为什么他没回头。",
    "刚从日本自由行回来分享下交通卡坑：苹果钱包直接开Suica最省事，Visa卡充值偶尔风控就换Mastercard，新干线大件行李超过160cm一定要提前预约特大行李席，不然会被罚款1000日元。",
    "蓝鲸的心脏大概有一辆小汽车那么大，潜到水下的时候心率最低能降到每分钟2次，以前在海洋馆看到等比模型真的被震撼到了，海洋生物太神奇了。"
]

# 2) Normal short/medium Bilibili comments (slang, timestamps, questions, memes, normal @)
HUMAN_CASUAL_TRAIN = [
    "02:35 那里给我笑喷了哈哈哈，什么鬼操作",
    "求一下 04:12 的BGM名字！听起来好耳熟",
    "1分20秒这个转场丝滑得离谱，UP主肝还好吗",
    "哈哈哈哈哈哈笑死我了 谁教你这么剪的",
    "卧槽这也太离谱了吧 刚才差点把水喷屏幕上",
    "好家伙 一看进度条还有二十分钟 放心吃饭了",
    "不是哥们 你真把这玩意手搓出来了啊 nb",
    "雀食 昨天刚遇到一模一样的bug 查了三小时发现少了个分号",
    "有一说一 这画质比我眼睛都清楚[doge]",
    "啊？这就没了？生产队的驴都不敢这么歇 赶紧更新！",
    "前排！刚下晚自习就刷到更新，开心",
    "有没有懂哥说说这配置3500块值不值得冲，主要打瓦和CS2",
    "笑死 我妈刚才路过问我为什么对着屏幕傻笑",
    "完了 听完这个之后脑子里全是这段旋律 彻底洗脑了",
    "这游戏我玩了八百小时才知道还能这么跳 真是白玩了[笑哭]",
    "借楼问一下 画面里那个白色小键盘是什么型号呀 看着好干净",
    "绷不住了 弹幕全在刷这个 我也跟一个666",
    "我家猫才是真正的主人 我每天就是个铲屎的[捂脸]",
    "刚刚在食堂吃饭看这个 差点没忍住笑出声 社死了",
    "感谢UP主 找了一下午的教程终于在你这里解决掉了 已三连",
    "老粉报到 从十万粉追到现在 质量一直在线",
    "别说了 钱包已经空了 双十一根本买不起[藏狐]",
    "这期含金量拉满 直接收藏进吃灰夹（不是）",
    "为什么我按步骤操作到第三步报错找不到文件啊 有大佬救一下吗",
    "草 怎么每次都是到最关键的地方断章啊 急死我了",
    "今天去菜市场买了一条大草鱼 回家做了酸菜鱼 香迷糊了",
    "前面高能预警！戴耳机的兄弟记得调小音量",
    "纯路人 感觉这次配音比第一季自然多了 希望后面别崩",
    "看饿了 凌晨一点刷到这个算不算恶意投毒啊",
    "真的假的 我怎么记得上次评测说这款续航只有六小时来着"
]
HUMAN_CASUAL_VAL = [
    "05:18 这个镜头神了，鸡皮疙瘩起来了",
    "哈哈哈哈太抽象了 这也能接得上",
    "请问一下UP主用的剪辑软件是什么呀 字幕样式好好看",
    "昨天刚买今天就降价两百 血亏 寄了[笑哭]",
    "确实好用 刚照着调完帧率直接涨了三十多帧 感谢分享",
    "我勒个豆 这手速确定是人类能按出来的吗 666",
    "别催了别催了 UP主正在新建文件夹呢[doge]",
    "有没有好心人整理一下片尾曲歌单 谢谢啦",
    "刚吃完烤鱼回来就刷到美食区 又有点饿了",
    "这个系列千万别停更啊 我每期都当电子榨菜看的"
]

# Parameterized human variation components (specific concrete everyday details)
HUMAN_GAMES = ["原神", "星铁", "黑神话", "法环", "CS2", "LOL", "怪猎", "塞尔达", "博德之门3", "空洞骑士", "泰拉瑞亚"]
HUMAN_FOODS = ["烤鱼", "酸菜鱼", "清蒸鲈鱼", "麻辣烫", "螺蛳粉", "烧烤", "拉面", "火锅", "肠粉", "烤鸭"]
HUMAN_TECH = ["4060", "5060", "小米15", "iPhone", "MacBook", "树莓派", "NAS", "Docker", "Linux", "Python", "Rust"]


def build_positive_samples(rng: random.Random, is_val: bool, target_count: int):
    openers = AI_OPENERS_VAL if is_val else AI_OPENERS_TRAIN
    contrasts = AI_CONTRAST_VAL if is_val else AI_CONTRAST_TRAIN
    middles = AI_MIDDLES_VAL if is_val else AI_MIDDLES_TRAIN
    closers = AI_CLOSERS_VAL if is_val else AI_CLOSERS_TRAIN
    subtles = AI_SUBTLE_VAL if is_val else AI_SUBTLE_TRAIN
    bullets = AI_BULLET_TEMPLATES_VAL if is_val else AI_BULLET_TEMPLATES_TRAIN
    personas = AI_PERSONA_VAL if is_val else AI_PERSONA_TRAIN

    rows = []
    seen = set()

    def add_row(author: str, msg: str, subtype: str):
        key = (author, msg)
        if key in seen:
            return
        seen.add(key)
        rows.append({"author": author, "message": msg, "label": 1, "subtype": subtype})

    # Seed subtle & persona templates with varied authors & small perturbations
    for _ in range(target_count // 5):
        base = rng.choice(subtles)
        author = rng.choice(SUSPECT_AUTHORS if rng.random() < 0.65 else NORMAL_AUTHORS)
        if rng.random() < 0.3:
            base = base.rstrip("。") + "，" + rng.choice(["你怎么看？", "挺有感触的。", "共勉。"])
        add_row(author, base, "ai_subtle")

    for _ in range(target_count // 8):
        a = rng.choice(AI_CONCEPTS_A)
        b = rng.choice(AI_CONCEPTS_B)
        t = rng.choice(AI_TOPICS)
        msg = rng.choice(bullets).format(a=a, b=b, t=t)
        author = rng.choice(SUSPECT_AUTHORS if rng.random() < 0.7 else NORMAL_AUTHORS)
        add_row(author, msg, "ai_bullet")

    for _ in range(target_count // 10):
        a = rng.choice(AI_CONCEPTS_A)
        b = rng.choice(AI_CONCEPTS_B)
        msg = rng.choice(personas).format(a=a, b=b)
        author = rng.choice(SUSPECT_AUTHORS)
        add_row(author, msg, "ai_persona")

    # Fill remainder with rich compositional DeepSeek / yubagu patterns (with & without dashes/quotes)
    attempts = 0
    while len(rows) < target_count and attempts < target_count * 10:
        attempts += 1
        t = rng.choice(AI_TOPICS)
        a = rng.choice(AI_CONCEPTS_A)
        b = rng.choice(AI_CONCEPTS_B)
        opener = rng.choice(openers) if rng.random() < 0.85 else ""
        contrast = rng.choice(contrasts).format(t=t, a=a, b=b)
        middle = rng.choice(middles).format(a=a, b=b) if rng.random() < 0.75 else ""
        closer = rng.choice(closers) if rng.random() < 0.7 else ""
        msg = f"{opener}{contrast}{middle}{closer}".strip()
        # Randomly strip corner quotes or dashes on 30% of samples so model learns semantics not just punctuation
        if rng.random() < 0.30:
            msg = msg.replace("「", "").replace("」", "").replace("——", "，")
        author = rng.choice(SUSPECT_AUTHORS if rng.random() < 0.6 else NORMAL_AUTHORS)
        add_row(author, msg, "ai_yubagu")

    return rows


def build_negative_samples(rng: random.Random, is_val: bool, target_count: int):
    hard_negs = HUMAN_HARD_NEG_VAL if is_val else HUMAN_HARD_NEG_TRAIN
    casuals = HUMAN_CASUAL_VAL if is_val else HUMAN_CASUAL_TRAIN

    rows = []
    seen = set()

    def add_row(author: str, msg: str, subtype: str):
        key = (author, msg)
        if key in seen:
            return
        seen.add(key)
        rows.append({"author": author, "message": msg, "label": 0, "subtype": subtype})

    # Include all hard negatives with realistic author variations (including occasional bili_xxxx human users!)
    for msg in hard_negs:
        for _ in range(max(1, target_count // (len(hard_negs) * 3))):
            author = rng.choice(NORMAL_AUTHORS if rng.random() < 0.85 else SUSPECT_AUTHORS[:5])
            add_row(author, msg, "human_hard_long")

    for msg in casuals:
        for _ in range(max(1, target_count // (len(casuals) * 4))):
            author = rng.choice(NORMAL_AUTHORS if rng.random() < 0.88 else SUSPECT_AUTHORS[:5])
            add_row(author, msg, "human_casual")

    # Synthesize diverse concrete everyday human comments (games, hardware, food, timestamps, questions)
    ts_templates = [
        "{m}:{s:02d} {react}",
        "空降 {m}:{s:02d} {react}",
        "{m}分{s:02d}秒那里{react}",
        "看到{m}:{s:02d}直接{react}"
    ]
    ts_reacts = [
        "给我笑喷了", "这个BGM叫啥啊", "配乐绝了", "表情没绷住", "原画师太强了",
        "好像穿帮了哈哈哈", "帅炸了", "这波操作真秀", "差点吓我一跳", "字幕打错字了"
    ]
    game_templates = [
        "玩{g}打了两周终于把隐藏BOSS过了，逃课打法真香，手残党狂喜",
        "请问{g}现在入坑晚吗？之前在steam买了吃灰半年，看你视频又想下载了",
        "{g}这个版本削得太狠了，以前一套连招能秒现在差丝血，只能换流派玩",
        "刚在{g}里试了UP主这套配队，深渊满星时间快了二十秒，牛的[doge]",
        "讲真{g}的美术和音乐没得黑，就是前期引导太烂了，新手不看攻略根本找不到路"
    ]
    tech_templates = [
        "刚换了{tech}，实测待机温度比之前低了十度左右，就是驱动偶尔抽风得退回上个版本",
        "折腾{tech}折腾了一晚上终于跑通了，报错原来是因为环境变量路径里有中文，血的教训",
        "求问大佬，{tech}预算五千以内怎么配比较合理？主要用来剪4K视频偶尔打打游戏",
        "其实{tech}最坑的不是性能，而是售后和配件溢价，我上一台修个屏幕花了八百多",
        "收藏了，周末把家里那台吃灰的{tech}翻出来按你的教程重装一遍系统"
    ]
    food_templates = [
        "大晚上刷到{food}真的顶不住，刚点完外卖还得等四十分钟[笑哭]",
        "周末照着做了一锅{food}，盐稍微放多了一点但配米饭绝了，家里人全光盘",
        "这家{food}我上个月去吃过，味道确实不错就是排队太久了，建议工作日下午去",
        "作为本地人说一句，正宗的{food}根本不放糖，而且汤底一定要现熬才香"
    ]
    short_templates = [
        "三连了，下期想看{tech}的横评！",
        "哈哈哈哈{react}，太真实了",
        "确实，我上回也是这样，搞了半天发现是线没插紧",
        "蹲一个后续，感觉事情没这么简单",
        "求原图！封面这张壁纸太好看了吧",
        "别问，问就是先马后看，收藏夹已经八百个视频了",
        "有一说一这期剪辑节奏比上期舒服多了，继续加油",
        "笑死，刚准备划走结果被最后十秒留住了"
    ]

    attempts = 0
    while len(rows) < target_count and attempts < target_count * 10:
        attempts += 1
        pick = rng.random()
        if pick < 0.25:
            msg = rng.choice(ts_templates).format(
                m=rng.randint(0, 18), s=rng.randint(0, 59), react=rng.choice(ts_reacts)
            )
            sub = "human_ts"
        elif pick < 0.45:
            msg = rng.choice(game_templates).format(g=rng.choice(HUMAN_GAMES))
            sub = "human_game"
        elif pick < 0.65:
            msg = rng.choice(tech_templates).format(tech=rng.choice(HUMAN_TECH))
            sub = "human_tech"
        elif pick < 0.80:
            msg = rng.choice(food_templates).format(food=rng.choice(HUMAN_FOODS))
            sub = "human_food"
        else:
            msg = rng.choice(short_templates).format(
                tech=rng.choice(HUMAN_TECH), react=rng.choice(ts_reacts)
            )
            sub = "human_short"
        author = rng.choice(NORMAL_AUTHORS if rng.random() < 0.90 else SUSPECT_AUTHORS[:5])
        add_row(author, msg, sub)

    return rows


def load_custom_samples():
    if not CUSTOM_FILE.is_file():
        return []
    out = []
    with CUSTOM_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            obj = json.loads(line)
            if "message" in obj and "label" in obj:
                out.append({
                    "author": str(obj.get("author", "")),
                    "message": str(obj["message"]),
                    "label": int(obj["label"]),
                    "subtype": "custom_real"
                })
    return out


def write_jsonl(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    rng = random.Random(SEED)
    train_pos = build_positive_samples(rng, is_val=False, target_count=1200)
    train_neg = build_negative_samples(rng, is_val=False, target_count=1200)
    val_pos = build_positive_samples(rng, is_val=True, target_count=300)
    val_neg = build_negative_samples(rng, is_val=True, target_count=300)

    custom = load_custom_samples()
    if custom:
        rng.shuffle(custom)
        split = max(1, int(len(custom) * 0.8))
        # Oversample real user-collected examples slightly so the model prioritizes them
        train_custom = custom[:split] * 3
        val_custom = custom[split:]
        train_rows = train_pos + train_neg + train_custom
        val_rows = val_pos + val_neg + val_custom
        print(f"Merged {len(custom)} custom samples ({len(train_custom)} train weighted, {len(val_custom)} val)")
    else:
        train_rows = train_pos + train_neg
        val_rows = val_pos + val_neg

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    write_jsonl(OUT_DIR / "train.jsonl", train_rows)
    write_jsonl(OUT_DIR / "val.jsonl", val_rows)
    print(
        f"Dataset written: train={len(train_rows)} (pos={sum(r['label'] for r in train_rows)}), "
        f"val={len(val_rows)} (pos={sum(r['label'] for r in val_rows)})"
    )


if __name__ == "__main__":
    main()
