#!/usr/bin/env python3
"""Build the Study 2 A-tier 150-prompt bilingual (EN + ZH) 4-genre benchmark.

Genres:
  expository    p001..p060   (topics reused verbatim from the Study 1 seed)
  literary      lit001..lit030
  argumentative arg001..arg030
  narrative     nar001..nar030

The expository wrapper templates are byte-identical to scripts/sample_api.py so
that every reused seed passage stays 100% compatible. Only p051..p060 topic_zh
are translated (via bare-HTTP OpenAI-compatible API); all other topics are fixed.
Re-running is deterministic: existing translated topic_zh are reused, not re-sampled.
"""

import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent.parent
SEED_PATH = ROOT / "data" / "seed_expository_prompts.json"
OUT_PATH = ROOT / "data" / "study2_prompts_150.json"
KEY_FILE = Path(os.environ.get("STUDY2_CLOUD_KEY_FILE", "~/.cache/study2_cloud.key")).expanduser()
API_URL = os.environ.get("STUDY2_CLOUD_BASE_URL", "").strip().rstrip("/") + "/chat/completions"
TRANSLATE_MODEL = "qwen3.8-flash"

THINK_TAG = re.compile(r"<\s*/?\s*think\b", re.I)
HAN = re.compile(r"[一-鿿]")

# Wrapper templates. The expository pair MUST match scripts/sample_api.py verbatim.
WRAPPERS = {
    "expository": {
        "en": "{topic}\n\nWrite a single cohesive paragraph of roughly 90 to 130 words in plain English prose. Do not include a title, bullet points, or Markdown formatting.",
        "zh": "{topic}\n\n请用自然流畅的中文写一段约 150 到 230 字的连贯散文段落，不要标题、不要分点列表、不要使用任何 Markdown 格式。",
    },
    "literary": {
        "en": "{topic}\n\nWrite a single cohesive paragraph of roughly 90 to 150 words. Do not include a title, bullet points, or Markdown formatting.",
        "zh": "{topic}\n\n请用中文写一段约 150 到 260 字的连贯段落，不要标题、不要分点列表、不要使用任何 Markdown 格式。",
    },
    "argumentative": {
        "en": "{topic}\n\nTake a nuanced stance in a single cohesive paragraph of roughly 90 to 150 words. Do not include a title, bullet points, or Markdown formatting.",
        "zh": "{topic}\n\n请就这一问题给出有层次的观点与权衡，用中文写一段约 150 到 260 字的连贯段落，不要标题、不要分点列表、不要使用任何 Markdown 格式。",
    },
    "narrative": {
        "en": "{topic}\n\nWrite a vivid single cohesive paragraph of roughly 90 to 150 words. Do not include a title, bullet points, or Markdown formatting.",
        "zh": "{topic}\n\n请用中文写一段约 150 到 260 字、富有画面感的连贯段落，不要标题、不要分点列表、不要使用任何 Markdown 格式。",
    },
}

# 30 literary reflection / essay prompts (topic_en, topic_zh).
LITERARY = [
    ("Reflect on how time feels less like a river and more like a room we keep rearranging, and why certain hours refuse to pass.",
     "回想时间为何不像河流，反倒像一间被我们不断重新布置的房间，以及为什么某些时刻迟迟不肯过去。"),
    ("Consider how the act of remembering quietly alters the very memories we try to preserve.",
     "思考回忆这一行为如何悄然改变了我们竭力想要保存的记忆本身。"),
    ("Write about the difference between loneliness and chosen solitude, and what a quiet room gives back to a person.",
     "写一写寂寞与主动选择的独处之间的分别，以及一间安静的房间能归还给一个人什么。"),
    ("Reflect on rain against a city window and the strange permission it gives us to slow down and feel things.",
     "想一想雨水敲打城市窗玻璃的情景，以及它如何奇怪地允许我们慢下来，去感受一些东西。"),
    ("Meditate on bridges as promises between two banks, and on the lives lived mostly in the crossing.",
     "沉思桥梁如同两岸之间的承诺，也想想那些大多活在渡越之中的人生。"),
    ("Write about old libraries: the smell of paper, notes left in margins by strangers, and the dead speaking patiently to the living.",
     "写一写旧图书馆：纸张的气味、陌生人在页边留下的批注，以及逝者如何耐心地向生者说话。"),
    ("Reflect on buildings as frozen memory, and what it means that stone outlives the hands that set it.",
     "想一想建筑是凝固的记忆，石头比安放它的双手活得更久，这意味着什么。"),
    ("Write about dusk as the hour when things confess their true colors and the day begins to speak honestly.",
     "写一写黄昏，那是万物坦白自己真实颜色的时刻，白昼开始诚实说话。"),
    ("Consider the different kinds of silence: the silence after music ends, and the silence between two people who understand each other.",
     "思考不同种类的寂静：乐曲结束后的寂静，以及两个彼此懂得的人之间的寂静。"),
    ("Reflect on the intelligence of hands, and on a life spent perfecting one small motion.",
     "想一想双手的智慧，以及把一生用来打磨一个细小动作的人。"),
    ("Write about maps as tender lies, and about the places they show that no longer exist.",
     "写一写地图作为温柔的谎言，以及地图上那些早已不存在的地点。"),
    ("Meditate on a song that returns you to a room you can never enter again.",
     "沉思一首歌如何把你带回一个再也无法走进去的房间。"),
    ("Reflect on autumn as a yearly rehearsal for letting go.",
     "想一想秋天如何是一年一度关于放手的排练。"),
    ("Write about letters never sent, and what happens to the words we decide to keep.",
     "写一写从未寄出的信，以及那些我们决定留下来的话最终去了哪里。"),
    ("Reflect on the last evening of summer and the particular ache of a season ending on schedule.",
     "想一想夏天最后一个傍晚，以及一个季节如期结束时那种特别的怅然。"),
    ("Write about old photographs and the strangers we used to be, smiling at a future they could not see.",
     "写一写旧照片，以及我们曾经是的陌生人，对着一个他们看不见的未来微笑。"),
    ("Meditate on walking through a familiar city after midnight, when it becomes a different country.",
     "沉思午夜之后走过熟悉的城市，它如何变成另一个国度。"),
    ("Reflect on standing at the edge of the sea, in front of something vast that does not need us.",
     "想一想站在海边，面对某种浩瀚而并不需要我们存在的事物。"),
    ("Write about doorways and thresholds, and the held breath of the moment before entering.",
     "写一写门口与门槛，以及跨进去之前那一瞬间屏住的呼吸。"),
    ("Consider dust as the patient record of everything a room has lived through.",
     "想一想灰尘，它是一个房间所经历的一切留下的耐心记录。"),
    ("Write about a grandparent's kitchen and the inheritance that arrives through smell and taste rather than words.",
     "写一写祖辈的厨房，以及那种不靠言语、而靠气味与味道传下来的遗产。"),
    ("Reflect on waiting rooms, where time is stripped of purpose and strangers share the same suspended hour.",
     "想一想候车室与候诊室，那里的时间被剥去了目的，陌生人共享同一段悬置的时光。"),
    ("Write about snow falling on a street you know by heart, making the world foreign and gentle at once.",
     "写一写雪落在你烂熟于心的街道上，让世界同时变得陌生而温柔。"),
    ("Meditate on ruins and what remains when purpose leaves a place.",
     "沉思废墟，以及当一个地方的用途离去之后，还剩下什么。"),
    ("Reflect on the moon as the oldest thing all humans have ever shared.",
     "想一想月亮，它是全人类共同拥有过的最古老的事物。"),
    ("Write about handwriting as the body's trace on paper, and what is lost when it disappears.",
     "写一写笔迹，那是身体留在纸上的痕迹，以及它消失时我们失去了什么。"),
    ("Consider a garden as patience made visible, and gardening as a quiet form of faith.",
     "想一想花园是看得见的耐心，园艺是一种安静的信仰。"),
    ("Write about farewells at train stations and the unspoken grammar of leaving.",
     "写一写火车站的告别，以及离别那套不曾说出口的语法。"),
    ("Reflect on a power outage and the evening returned to an older, slower rhythm by candlelight.",
     "想一想停电的夜晚，烛光如何让夜晚回到一种更古老、更缓慢的节奏。"),
    ("Meditate on the weight of small things: a key, a ticket stub, a button kept long after its coat is gone.",
     "沉思微小之物的分量：一把钥匙、一张票根、一粒在外套早已不在之后仍被留下的纽扣。"),
]

# 30 argumentative analytical trade-off prompts (topic_en, topic_zh).
ARGUMENTATIVE = [
    ("Should companies make remote work permanent? Weigh flexibility and focus against the slow erosion of shared workplace culture.",
     "公司是否应该把远程办公长期化？请权衡灵活与专注，以及共享的职场文化被缓慢侵蚀的代价。"),
    ("Do personalized feeds do more harm than good to public life? Consider convenience against a fragmenting shared conversation.",
     "个性化信息流对公共生活是否弊大于利？请考虑便利，以及共同对话日益碎裂的代价。"),
    ("Would a universal basic income strengthen society, or quietly weaken the link between work and meaning?",
     "全民基本收入会增强社会，还是会悄悄削弱工作与意义之间的联系？"),
    ("Should cities build upward to house everyone, even if streets lose their human scale?",
     "城市是否应该向高处生长以容纳所有人，哪怕街道因此失去人的尺度？"),
    ("Does AI-generated art democratize creativity, or devalue the years a craft demands?",
     "人工智能生成的艺术是让创造力更平民化，还是贬损了一门手艺所要求的岁月？"),
    ("Are standardized tests the fairest yardstick we have, or do they narrow what education is allowed to become?",
     "标准化考试是我们拥有的最公平的标尺，还是它窄化了教育被允许成为的样子？"),
    ("Should we edit human embryos to erase disease, given that future generations cannot consent?",
     "考虑到后代无法表示同意，我们是否应该编辑人类胚胎以消除疾病？"),
    ("Is a cashless society worth its convenience, given what it costs in privacy and in leaving some people behind?",
     "考虑到隐私的代价以及一部分人被抛下，无现金社会是否值得追求？"),
    ("Where should platforms draw the line between free expression and the removal of harmful content?",
     "平台应当在言论自由与移除有害内容之间把界线画在哪里？"),
    ("Should countries expand nuclear power for reliable low-carbon energy, despite accidents and waste that outlast us?",
     "尽管存在事故风险与比我们更长久的废料，各国是否仍应扩建核电以获得可靠的低碳能源？"),
    ("Has globalization lifted more people than it has made vulnerable? Weigh cheap goods and rising incomes against fragile supply chains.",
     "全球化让更多人脱贫，还是让更多人变得脆弱？请权衡廉价商品与收入增长，以及供应链的脆弱。"),
    ("Would a four-day workweek improve lives enough to justify its coordination costs?",
     "四天工作制带来的生活改善，是否足以抵偿它的协调成本？"),
    ("Do public cameras make cities safer, or does being watched quietly change how people behave in shared spaces?",
     "公共摄像头让城市更安全，还是被注视本身悄悄改变了人们在公共空间里的行为？"),
    ("Is a university degree worth its rising price, or has it become an expensive signal rather than an education?",
     "大学学位是否值得它不断上涨的价格，还是它已变成昂贵的信号而非教育本身？"),
    ("Should nations fund crewed space exploration while urgent needs remain unmet on Earth?",
     "当地球上仍有迫切需求未被满足时，国家是否应该资助载人航天？"),
    ("Can animal testing be justified by medical progress, or does the moral cost outweigh the benefit?",
     "医学进步能否为动物实验辩护，还是其道德代价超过了收益？"),
    ("Does rent control protect tenants, or does it slowly shrink the supply of homes everyone needs?",
     "租金管制保护了租客，还是慢慢减少了所有人都需要的住房供给？"),
    ("Is open-source software a public good we all rely on, built on labor we refuse to pay for?",
     "开源软件是否是我们都依赖的公共品，却建立在我们拒绝付费的劳动之上？"),
    ("Is a carbon tax the most efficient climate tool, even if it falls hardest on those who can least afford it?",
     "碳税是否是最高效的气候工具，哪怕它最沉重地落在最负担不起的人身上？"),
    ("Should phones be banned from classrooms, or is learning to use them wisely part of education itself?",
     "课堂是否应该禁用手机，还是学会明智地使用它们本身就是教育的一部分？"),
    ("Would a single-payer healthcare system serve patients better than a market of competing plans?",
     "单一支付方的医疗体系，是否比相互竞争的市场化方案更能服务好病人？"),
    ("Should society accelerate self-driving cars for their safety promise, despite the livelihoods they will displace?",
     "考虑到安全承诺，社会是否应该加速自动驾驶，哪怕它会取代许多人的生计？"),
    ("Does online anonymity protect the vulnerable more than it shields the harmful?",
     "网络匿名保护弱者的作用，是否大于它庇护伤害的作用？"),
    ("Should museums return contested artifacts to their places of origin, even if encyclopedic collections become harder to see in one place?",
     "博物馆是否应把有争议的文物归还来源地，哪怕百科全书式的收藏因此更难在一处看全？"),
    ("Is gig work genuine autonomy, or precarity dressed up as freedom?",
     "零工经济是真正的自主，还是被包装成自由的不稳定？"),
    ("Should societies reduce meat consumption for climate and animal welfare, even where it is woven into tradition and livelihoods?",
     "为了气候与动物福利，社会是否应该减少肉食，哪怕它早已织入传统与生计？"),
    ("Should personal data be treated as property we can sell, or would that make useful research and public services harder to build?",
     "个人数据是否应被视为可以出售的财产，还是那样会让有益的研究与公共服务更难建立？"),
    ("Should public money prioritize elite medals or grassroots playing fields?",
     "公共资金应该优先投向精英奖牌，还是基层的运动场？"),
    ("Should cities preserve old buildings at the cost of building affordable homes faster?",
     "城市是否应该保护老建筑，哪怕代价是更慢地建成可负担的住房？"),
    ("Would compulsory voting strengthen democracy, or does the freedom not to vote matter just as much?",
     "强制投票会增强民主，还是不投票的自由同样重要？"),
]

# 30 narrative concrete sensory micro-scene prompts (topic_en, topic_zh).
NARRATIVE = [
    ("Describe a late-night train platform: the hum of a vending machine, one other passenger, and the far-off rattle of an approaching train.",
     "描写深夜的火车站台：自动售货机的嗡鸣、另一位乘客，以及远处渐渐逼近的列车哐当声。"),
    ("Describe an old watchmaker's bench: a loupe, fine tweezers, scattered gears, and the small ticking of a hundred patient clocks.",
     "描写老钟表匠的工作台：目镜、细镊子、散落的齿轮，以及上百只耐心的钟发出的细小滴答声。"),
    ("Describe the first snow on harbor docks: ropes stiffening, gulls shifting on bollards, and water the color of slate.",
     "描写初雪落在港口码头上：缆绳渐渐变硬、海鸥在系缆桩上挪动，海水呈石板般的灰色。"),
    ("Describe a bakery before dawn: flour dust in the lamplight, the oven's heat against the face, and the first tray of rolls coming out.",
     "描写黎明前的面包房：灯光里的面粉微尘、扑在脸上的炉火热气，以及第一盘出炉的小面包。"),
    ("Describe a laundromat at midnight: dryers tumbling, a stranger folding sheets, and the warm smell of detergent.",
     "描写午夜的自助洗衣店：翻滚的烘干机、叠床单的陌生人，以及洗衣粉温热的气味。"),
    ("Describe a fish market at opening: crushed ice, silver scales sticking to boots, and vendors calling prices through the cold.",
     "描写开市时的鱼市：碎冰、粘在靴子上的银色鱼鳞，以及小贩在寒气里吆喝价格。"),
    ("Describe a tailor's shop: chalk marks on dark cloth, the hiss of a steam iron, and pins held between the lips.",
     "描写裁缝铺：深色布料上的划粉痕迹、蒸汽熨斗的嘶嘶声，以及抿在唇间的别针。"),
    ("Describe a rooftop during a summer blackout: a darkened city, candles in jars, and voices carried up from the street.",
     "描写夏夜停电时的天台：暗下来的城市、玻璃罐里的蜡烛，以及从街上飘上来的说话声。"),
    ("Describe a barber shop in the afternoon: scissors whispering, talc on the neck, and a radio murmuring to no one.",
     "描写午后的理发店：剪刀的低语、脖颈上的爽身粉，以及自顾自低声作响的收音机。"),
    ("Describe a night bus in the rain: fogged windows, wet coats, and streetlights sliding past like slow sparks.",
     "描写雨中的夜班公交：起雾的车窗、湿漉漉的外套，以及像缓慢火星般滑过的路灯。"),
    ("Describe a grandmother's kitchen at dusk: steam from the dumpling pot, flour on the table edge, and the radio playing an old song.",
     "描写黄昏时祖母的厨房：饺子锅冒出的蒸汽、桌沿的面粉，以及收音机里放着的老歌。"),
    ("Describe a bookbinder gluing a spine: the brush, the clamp, and the smell of paste and old paper.",
     "描写装订匠给书脊上胶：刷子、夹钳，以及浆糊与旧纸张的气味。"),
    ("Describe the deck of a ferry in fog: a horn sounding somewhere ahead, damp railings, and passengers speaking softly.",
     "描写雾中渡轮的甲板：前方某处响起的汽笛、潮湿的栏杆，以及轻声说话的乘客。"),
    ("Describe a flower stall at closing: bruised petals on wet newspaper, buckets of unsold roses, and the seller counting coins.",
     "描写收摊时的花摊：湿报纸上碰伤的花瓣、几桶没卖掉的玫瑰，以及数着硬币的摊主。"),
    ("Describe a cobbler's shop: leather shavings, a hammer's quick taps, and the sharp smell of glue.",
     "描写修鞋铺：皮革碎屑、锤子急促的敲击，以及胶水刺鼻的气味。"),
    ("Describe a hospital corridor at three in the morning: a vending machine's glow, squeaking shoes, and a nurse pushing a quiet cart.",
     "描写凌晨三点的医院走廊：自动售货机的微光、吱呀作响的鞋，以及推着安静小车的护士。"),
    ("Describe an orchard at harvest: a ladder against a branch, wasps on fallen fruit, and juice drying on the wrist.",
     "描写收获时节的果园：倚着树枝的梯子、落在烂果上的黄蜂，以及手腕上渐渐干掉的果汁。"),
    ("Describe an old letterpress print shop: ink on the fingers, trays of metal type, and the heavy press coming down.",
     "描写老式凸版印刷作坊：手指上的油墨、一盘盘铅字，以及沉沉压下的印刷机。"),
    ("Describe a beach the morning after a storm: driftwood, tangled kelp, and gulls picking at what the sea left behind.",
     "描写风暴过后清晨的海滩：浮木、缠结的海藻，以及啄食大海遗留之物的海鸥。"),
    ("Describe a tea house in winter: a charcoal kettle, steam on the window, and hands wrapped around warm cups.",
     "描写冬日的茶馆：炭火上的水壶、窗上的水汽，以及捧着热杯的双手。"),
    ("Describe an empty apartment on moving day: dust rectangles where pictures hung, an echo in the hallway, and one box left by the door.",
     "描写搬家那天空荡荡的公寓：挂过画的墙上留下的灰尘方印、走廊里的回声，以及门边剩下的最后一只纸箱。"),
    ("Describe a night market: wok flames leaping, skewers over coals, and the crowd moving shoulder to shoulder under strung bulbs.",
     "描写夜市：腾起的炒锅火焰、炭火上的烤串，以及在串串灯泡下摩肩接踵的人流。"),
    ("Describe watching a storm from a kitchen window: rain bending the streetlight, a kettle beginning to sing, and thunder felt in the floor.",
     "描写从厨房窗口看暴风雨：雨水压弯了路灯的光、水壶开始鸣响，以及从地板传上来的雷声。"),
    ("Describe a bicycle repair stand: grease-blackened hands, a chain lifted onto the sprocket, and the spin of a trued wheel.",
     "描写修自行车的摊子：沾满油污的手、挂上飞轮的链条，以及校正后的车轮空转。"),
    ("Describe an ice cream cart in a heatwave: a dripping cone, coins sticky with melted sugar, and the cart's bell fading down the street.",
     "描写热浪里的冰淇淋车：滴落的甜筒、粘着糖渍的硬币，以及沿街渐渐远去的车铃声。"),
    ("Describe rummaging in an attic: mothballs, a trunk with brass corners, and sunlight full of dust.",
     "描写在阁楼里翻找旧物：樟脑丸的气味、包着铜角的箱子，以及满是灰尘的阳光。"),
    ("Describe a pottery wheel in motion: wet clay rising under the thumbs, slip on the apron, and the slow shaping of a bowl.",
     "描写转动中的陶轮：拇指下升起的湿泥、围裙上的泥浆，以及一只碗慢慢成形。"),
    ("Describe a sleeper train at dawn: curtains of blue light, a thermos opened in the corridor, and fields sliding past half-awake.",
     "描写黎明时的卧铺火车：蓝色的晨光帘幕、走廊里拧开的保温杯，以及半梦半醒间滑过的田野。"),
    ("Describe a greenhouse in winter: humid glass, the smell of tomato leaves, and rows of seedlings under a gray sky.",
     "描写冬日的温室：蒙着水汽的玻璃、番茄叶的气味，以及灰色天空下一排排幼苗。"),
    ("Describe a street musician packing up at dusk: coins in an open case, a loosened strap, and the last chord still hanging in the air.",
     "描写黄昏时收摊的街头乐手：敞开的琴盒里的硬币、松开的背带，以及仍悬在空气里的最后一个和弦。"),
]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def load_key():
    key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key or any(c.isspace() for c in key):
        raise ValueError("Invalid API key file")
    return key


def translate_topic(topic_en, key, attempts=5):
    """Translate one English topic to natural Chinese via bare-HTTP chat API."""
    if not API_URL.startswith("http"):
        raise ValueError("Set STUDY2_CLOUD_BASE_URL to translate new topics")
    instruction = (
        "Translate the following English question into natural, fluent Chinese. "
        "Output only the Chinese translation, with no quotes, no explanation, and no Markdown.\n\n"
        + topic_en
    )
    payload = {
        "model": TRANSLATE_MODEL,
        "messages": [{"role": "user", "content": instruction}],
        "enable_thinking": False,
        "max_tokens": 256,
    }
    request = Request(API_URL, json.dumps(payload).encode(), headers={
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "User-Agent": "curl/8.5",
    })
    last = None
    for attempt in range(attempts):
        try:
            with build_opener(NoRedirect).open(request, timeout=90) as response:
                data = json.load(response)
            message = data["choices"][0]["message"]
            text = (message.get("content") or "").strip()
            if text.startswith(("“", '"')) and text.endswith(("”", '"')):
                text = text[1:-1].strip()
            if not text or THINK_TAG.search(text) or not HAN.search(text):
                last = "empty or non-Chinese translation"
            elif key in text:
                raise ValueError("credential echoed in response")
            else:
                return text
        except HTTPError as error:
            with error:
                status = error.code
            last = f"HTTP {status}"
            if status != 429 and not 500 <= status < 600:
                raise RuntimeError(f"Translation failed: {last}") from None
        except (URLError, OSError):
            last = "transport failure"
        except (KeyError, ValueError, TypeError, IndexError):
            last = "invalid response"
        if attempt < attempts - 1:
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"Translation failed after retries: {last}")


def build_rows():
    seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    by_id = {row["prompt_id"]: row for row in seed}
    rows = []

    # Expository p001..p060: topics verbatim from the seed.
    for number in range(1, 61):
        prompt_id = f"p{number:03d}"
        source = by_id[prompt_id]
        rows.append({
            "prompt_id": prompt_id,
            "genre": "expository",
            "topic_en": source["topic_en"],
            "topic_zh": source.get("topic_zh"),  # p051..p060 filled below
        })

    # Literary / argumentative / narrative: fixed handcrafted topics.
    for genre, prefix, pairs in (
        ("literary", "lit", LITERARY),
        ("argumentative", "arg", ARGUMENTATIVE),
        ("narrative", "nar", NARRATIVE),
    ):
        if len(pairs) != 30:
            raise ValueError(f"{genre} must have exactly 30 prompts")
        for index, (topic_en, topic_zh) in enumerate(pairs, 1):
            rows.append({
                "prompt_id": f"{prefix}{index:03d}",
                "genre": genre,
                "topic_en": topic_en,
                "topic_zh": topic_zh,
            })
    return rows


def fill_translations(rows):
    """Translate p051..p060 topic_zh, reusing any already-built translations."""
    existing = {}
    if OUT_PATH.exists():
        try:
            for row in json.loads(OUT_PATH.read_text(encoding="utf-8")):
                existing[row["prompt_id"]] = row
        except (ValueError, KeyError, TypeError):
            existing = {}

    need = [row for row in rows if row["genre"] == "expository" and not row.get("topic_zh")]
    key = None
    for row in need:
        prompt_id = row["prompt_id"]
        prior = existing.get(prompt_id)
        if (prior and prior.get("topic_en") == row["topic_en"]
                and isinstance(prior.get("topic_zh"), str) and prior["topic_zh"].strip()
                and HAN.search(prior["topic_zh"])):
            row["topic_zh"] = prior["topic_zh"]
            continue
        if key is None:
            key = load_key()
        row["topic_zh"] = translate_topic(row["topic_en"], key)
        print(f"Translated {prompt_id} topic_zh.", flush=True)


def finalize(rows):
    for row in rows:
        genre = row["genre"]
        for lang in ("en", "zh"):
            topic = row[f"topic_{lang}"]
            if not isinstance(topic, str) or not topic.strip():
                raise ValueError(f"{row['prompt_id']} missing topic_{lang}")
            row[f"prompt_{lang}"] = WRAPPERS[genre][lang].format(topic=topic)

    ids = [row["prompt_id"] for row in rows]
    if len(ids) != 150 or len(set(ids)) != 150:
        raise ValueError("Expected exactly 150 unique prompt ids")
    counts = {}
    for row in rows:
        counts[row["genre"]] = counts.get(row["genre"], 0) + 1
    if counts != {"expository": 60, "literary": 30, "argumentative": 30, "narrative": 30}:
        raise ValueError(f"Unexpected genre counts: {counts}")
    for row in rows:
        for field in ("topic_en", "topic_zh", "prompt_en", "prompt_zh", "genre"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"{row['prompt_id']} has empty {field}")
    return rows


def main():
    rows = build_rows()
    fill_translations(rows)
    rows = finalize(rows)
    OUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} prompts to {OUT_PATH.relative_to(ROOT)}")
    print("Genre counts: expository=60 literary=30 argumentative=30 narrative=30")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
