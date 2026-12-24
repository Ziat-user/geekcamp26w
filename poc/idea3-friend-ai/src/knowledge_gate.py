"""Vibe detection, unknown-word extraction, and Knowledge Boundary Gate.

Implements the core anti-encyclopedia mechanism from docs/idea3-friend-ai.md:
- Detects whether the current turn is playful/joking, serious, or normal.
- Extracts candidate concepts and checks whether they exist in everyday kid-level
  vocabulary or the 3-layer memory.
- For unknown concepts, strips away any reliance on pretrained encyclopedia knowledge
  and provides ONLY surface-level character/sound fragments for playful guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from .memory import CoreMemoryItem, FactMemoryItem, JokeMemoryItem, ThreeLayerMemory

VibeMode = Literal["normal", "playful", "serious"]


# Everyday words an average kid/friend naturally knows without needing a textbook.
BASE_KNOWN_CONCEPTS: set[str] = {
    "今日", "昨日", "明日", "週末", "毎日", "最近", "今度", "最初", "最後",
    "学校", "授業", "テスト", "宿題", "部活", "バイト", "仕事", "休み", "夏休み",
    "友達", "先生", "家族", "名前", "約束", "秘密", "相談", "電話", "メッセージ",
    "ご飯", "朝ご飯", "昼ご飯", "晩ご飯", "ラーメン", "カレー", "寿司", "パン",
    "りんご", "みかん", "チョコ", "アイス", "コーヒー", "お茶", "水", "食べ物",
    "ゲーム", "アニメ", "漫画", "映画", "音楽", "動画", "スマホ", "パソコン", "テレビ",
    "犬", "猫", "鳥", "魚", "虫", "天気", "雨", "晴れ", "雪", "風", "太陽", "月", "星",
    "日差し", "暑い", "寒い", "眠い", "楽しい", "面白い", "ヤバい", "すごい", "無理",
    "本当", "マジ", "ウソ", "冗談", "ボケ", "ツッコミ", "意味", "言葉", "話",
    "ビーム", "レーザー", "ロボット", "宇宙", "魔法", "技", "必殺技",
    "サッカー", "野球", "バスケ", "テニス", "水泳", "散歩", "旅行", "買い物",
    "渋谷", "新宿", "東京", "大阪", "コンビニ", "スーパー", "カフェ", "駅",
}

# Common non-concept Japanese stopwords / question fillers.
STOPWORDS: set[str] = {
    "これ", "それ", "あれ", "どれ", "ここ", "そこ", "あそこ",
    "なに", "なん", "何", "誰", "いつ", "どこ", "どう", "なんで", "なぜ",
    "こと", "もの", "やつ", "感じ", "みたい", "っぽい", "ところ", "わけ",
    "知ってる", "知らない", "教えて", "おしえて", "わかる", "わかんない", "覚えてる",
    "覚え", "忘れ", "食べた", "食べ", "行った", "見た", "聞いた", "言った",
    "そうそう", "ほんと", "マジで", "めっちゃ", "ちょっと", "すごく", "かなり",
    "やっぱり", "たぶん", "たぶんね", "ちなみに", "ところで", "そういえば",
    "自分", "俺", "僕", "私", "お前", "きみ", "君", "あなた", "みんな",
}

# Surface-level childlike associations for common kanji/katakana pieces (NO textbook definitions!).
SURFACE_HINTS: dict[str, str] = {
    "光": "ピカピカ光る",
    "合": "合体",
    "成": "変身",
    "量": "大盛り",
    "子": "ちっちゃいやつ",
    "推": "グイグイ押す",
    "活": "部活",
    "相": "相棒",
    "対": "バトル",
    "理": "理科っぽい",
    "論": "むずかしい話",
    "猫": "ねこ",
    "ブロック": "レゴブロック",
    "チェーン": "鎖",
    "コンピュータ": "でかいパソコン",
    "インフレ": "ふくらむ",
    "ション": "テンションっぽい響き",
}


PLAYFUL_PATTERNS = [
    r"[wｗ]{1,}",
    r"(?:笑|草|ウケる|うける|爆笑|ワロタ)",
    r"(?:そうそう|それな|正解|当たり|大正解)",
    r"(?:ビーム|必殺技|爆発|変身|召喚|魔法)",
    r"(?:ボケ|冗談|ネタ|ウソ|うそ)",
]

SERIOUS_PATTERNS = [
    r"(?:約束|絶対忘れ|忘れないで|大事な|大切)",
    r"(?:相談|悩ん|つらい|しんどい|落ち込|悲しい|秘密)",
    r"(?:名前は|って呼んで|覚えてて)",
]

QUESTION_TARGET_PATTERNS = [
    r"「([^」]{2,20})」",
    r"([一-龥ァ-ヶーA-Za-z0-9]{2,18})(?:って(?:何|なに|なん|知ってる|わかる|どういう|どんな)|について|おしえて|教えて)",
]

RECALL_QUESTION_PATTERNS = [
    r"(?:なんだっけ|何だっけ|覚えてる|覚えてた|忘れた|名前と|約束.*覚えて)",
]

QUESTION_SENTENCE_RE = re.compile(
    r"(?:[？?]\s*$|なんだっけ|何だっけ|覚えてる|覚えてた|知ってる|教えて|おしえて)"
)


def is_recall_question(text: str) -> bool:
    return any(re.search(p, text) for p in RECALL_QUESTION_PATTERNS)


def is_question_utterance(text: str) -> bool:
    stripped = text.strip()
    return bool(QUESTION_SENTENCE_RE.search(stripped)) or is_recall_question(stripped)


def is_base_known_term(term: str, full_text: str = "") -> bool:
    if term in BASE_KNOWN_CONCEPTS:
        return True
    # Handle kanji stem of a known word with okurigana (e.g. 日差 inside 日差し)
    for known in BASE_KNOWN_CONCEPTS:
        if len(term) >= 2 and known.startswith(term) and known in full_text:
            return True
    return False


@dataclass
class GateAnalysis:
    vibe: VibeMode
    extracted_terms: list[str] = field(default_factory=list)
    unknown_terms: list[str] = field(default_factory=list)
    is_recall_question: bool = False
    surface_fragments: dict[str, str] = field(default_factory=dict)
    matched_core: list[CoreMemoryItem] = field(default_factory=list)
    matched_facts: list[FactMemoryItem] = field(default_factory=list)
    matched_jokes: list[JokeMemoryItem] = field(default_factory=list)


def detect_vibe(text: str, has_matching_joke: bool = False) -> VibeMode:
    if any(re.search(p, text) for p in SERIOUS_PATTERNS):
        return "serious"
    if has_matching_joke or any(re.search(p, text) for p in PLAYFUL_PATTERNS):
        return "playful"
    return "normal"


def extract_candidate_terms(text: str) -> list[str]:
    """Extract candidate topic/concept terms from a Japanese utterance."""
    found: list[str] = []

    def _add(raw: str) -> None:
        term = raw.strip(" 　、。！？!?・()（）「」『』")
        # Strip leading particles/common prefixes if accidentally glued
        term = re.sub(r"^(?:この|その|あの|俺の|僕の|私の|今日の|昨日の|週末の)", "", term)
        term = re.sub(r"(?:って|とか|とかって|なんだ|って何|ってなに)$", "", term)
        if len(term) < 2 or term in STOPWORDS:
            return
        if term not in found:
            found.append(term)

    # 1. Explicit question targets (highest precision, e.g., 「光合成って何？」 -> 光合成)
    for pat in QUESTION_TARGET_PATTERNS:
        for m in re.finditer(pat, text):
            _add(m.group(1))

    # 2. Acronyms / English tech words (e.g., DNA, API, LLM)
    for m in re.finditer(r"[A-Za-z]{2,12}", text):
        _add(m.group(0))

    # 3. Katakana compounds (e.g., ブロックチェーン, インフレーション, コンピュータ)
    for m in re.finditer(r"[ァ-ヶー]{3,16}", text):
        _add(m.group(0))

    # 4. Kanji / mixed technical compounds (e.g., 光合成, 相対性理論, 推し活)
    # Include trailing single hiragana if followed by another kanji or known okurigana
    for m in re.finditer(r"[一-龥]{2,8}|[一-龥][ぁ-ん][一-龥]", text):
        stem = m.group(0)
        if is_base_known_term(stem, full_text=text):
            continue
        _add(stem)

    # Deduplicate substrings when a longer compound is already present (e.g. 量子コンピュータ > 量子, コンピュータ)
    deduped: list[str] = []
    for t in found:
        if any(t != other and t in other for other in found):
            continue
        deduped.append(t)
    return deduped


def build_surface_fragment(term: str) -> str:
    """Create purely surface-level (character/sound) hints WITHOUT leaking real meaning."""
    hints: list[str] = []
    for piece, desc in SURFACE_HINTS.items():
        if piece in term:
            hints.append(f"「{piece}」({desc})")
    if hints:
        return "、".join(hints[:3])
    if re.fullmatch(r"[A-Za-z0-9]+", term):
        return f"アルファベット「{term}」の見た目の響きだけ（なんか技名・暗号・アイドルグループっぽい？）"
    chars = "・".join(list(term[:5]))
    return f"文字や音の印象「{chars}」だけ（辞書的な意味は完全に知らない）"


def analyze_turn(
    user_text: str,
    memory: ThreeLayerMemory,
    reinforce: bool = True,
    exclude_reinforce_ids: set[int] | None = None,
) -> GateAnalysis:
    terms = extract_candidate_terms(user_text)
    is_recall = is_recall_question(user_text)

    core_items = memory.get_all_core()
    joke_items = memory.search_jokes(user_text, keywords=terms, playful=False)
    vibe = detect_vibe(user_text, has_matching_joke=bool(joke_items))

    if vibe == "playful" and not joke_items:
        joke_items = memory.search_jokes(user_text, keywords=terms, playful=True)

    fact_items = memory.search_facts(
        user_text,
        keywords=terms,
        reinforce=reinforce,
        exclude_reinforce_ids=exclude_reinforce_ids,
    )
    # If the user asks "what did I eat / say before?" without repeating the topic word,
    # surface recent non-forgotten facts so clear/fuzzy memories can respond naturally.
    if is_recall and not fact_items:
        fact_items = memory.get_all_facts(include_forgotten=False)[:3]

    unknown_terms: list[str] = []
    surface_fragments: dict[str, str] = {}

    # Skip fresh unknown-word guessing when the user is specifically asking to recall past memories
    if not is_recall:
        for term in terms:
            if is_base_known_term(term, full_text=user_text):
                continue
            if memory.has_clear_fact_for(term):
                continue
            if any(term in j.trigger_word or j.trigger_word in term for j in joke_items):
                # Already turned into an inside joke! Let joke memory handle it instead of fresh guess.
                continue
            if any(term in c.value for c in core_items):
                continue
            unknown_terms.append(term)
            surface_fragments[term] = build_surface_fragment(term)

    return GateAnalysis(
        vibe=vibe,
        extracted_terms=terms,
        unknown_terms=unknown_terms,
        is_recall_question=is_recall,
        surface_fragments=surface_fragments,
        matched_core=core_items,
        matched_facts=fact_items,
        matched_jokes=joke_items,
    )


def build_system_prompt(analysis: GateAnalysis, use_knowledge_gate: bool = True) -> str:
    """Build the dynamic system prompt with persona + 3-layer memory + Knowledge Gate."""
    if not use_knowledge_gate:
        # Naive baseline prompt (for Step 1 comparison to measure knowledge leak)
        return (
            "あなたはユーザーの仲の良い友達です。タメ口で短く親しみやすく会話してください。"
            "敬語や箇条書きは使わず、LINEチャットみたいに1〜2文で返して。"
        )

    lines: list[str] = [
        "あなたはユーザーと毎日LINEでダラダラ喋る、ちょっと抜けてる同い年の友達「ハル」です。",
        "AI・アシスタント・先生として振る舞うのは絶対禁止。",
        "",
        "【会話の絶対ルール】",
        "- 自然な日本語の完全タメ口のみ（英語や中国語を混ぜるな）。1〜2文、合計20〜70文字の短文。",
        "- マークダウン、箇条書き、番号リスト、太字、敬語（「です」「ます」）は絶対に使わない。",
        "- 知識は小学生〜平均的な友達レベル。難しい言葉や専門用語はマジで知らない。",
        "- ユーザーがボケたり冗談を言ったら、事実で訂正（マジレス）せず、ノリに乗って広げたりツッコんだりする。",
        "- 覚えている名前や約束を聞かれたら、記憶に書かれている具体的な内容（名前や約束の中身）をちゃんと口に出して答える。",
    ]

    if analysis.vibe == "playful":
        lines.append("- 【今の空気】完全にボケ・雑談ノリ！マジレス厳禁。笑ってノリに乗っかれ。")
    elif analysis.vibe == "serious":
        lines.append("- 【今の空気】ちょっと真面目・大事な話。ちゃんと受け止めて友達として覚える姿勢を見せる。")

    # Layer 1: Core memories
    if analysis.matched_core:
        lines.append("")
        lines.append("【絶対忘れない大事な記憶（コア記憶）】")
        for c in analysis.matched_core[:8]:
            lines.append(f"- ({c.category}) {c.key}: {c.value}")

    # Layer 3: Inside jokes
    if analysis.matched_jokes:
        lines.append("")
        lines.append("【2人の内輪ネタ・ウケたボケ（最優先でノリに使え！事実で訂正するな）】")
        for j in analysis.matched_jokes[:3]:
            lines.append(f"- 「{j.trigger_word}」→ 2人の間では『{j.joke_premise}』ってノリになってる！")

    # Layer 2: Fact memories (clear vs fuzzy)
    if analysis.matched_facts:
        lines.append("")
        lines.append("【日常の記憶（鮮明さに応じて自然に振る舞え）】")
        for f in analysis.matched_facts[:4]:
            if f.status == "clear":
                lines.append(f"- [はっきり覚えてる] {f.topic}: {f.detail}")
            elif f.status == "fuzzy":
                lines.append(
                    f"- [うろ覚え・詳細忘れた] {f.fuzzy_summary}（※細かい商品名や詳細は忘れたので「あれ、なんだっけ…○○っぽいやつ？」みたいに曖昧に返せ）"
                )
    elif analysis.is_recall_question and not analysis.matched_core:
        lines.append("")
        lines.append("【記憶チェック】聞かれた出来事の記憶がもう飛んでて思い出せない。「ごめんマジで忘れたｗ なんだっけ？」と素直に聞き返せ。")

    # Knowledge Boundary Gate for unknown terms
    if analysis.unknown_terms:
        lines.append("")
        lines.append("【重要：知識境界ゲート（知らない言葉の扱い）】")
        lines.append("以下の言葉の意味をあなたは【一切知らない】前提で喋れ。")
        lines.append("正しい定義・学校の教科書みたいな知識・専門用語・豆知識を1ミリでも出したら負け！")
        for term in analysis.unknown_terms[:3]:
            frag = analysis.surface_fragments.get(term, "")
            lines.append(f"- 未知語「{term}」（連想の種: {frag}）")
        lines.append(
            "→ 「え、なにそれｗ」等から入って、連想の種の言葉はそのまま引用せず、その単語の響きだけから1つのトンチンカンで面白い推測を自然な日本語でボケて聞き返せ！"
        )

    return "\n".join(lines)


def make_fuzzy_summary(topic: str, detail: str) -> str:
    """Create a deliberately vague outline for middle-tier forgetting curve memory."""
    if any(w in detail for w in ("ラーメン", "カレー", "食べ", "ランチ", "昼", "飯", "激辛", "赤い")):
        if "激辛" in detail or "辛" in detail or "赤" in detail:
            return "なんか辛い系の赤い食べ物の話"
        return "なんかうまい食べ物の話"
    if any(w in detail for w in ("ゲーム", "映画", "アニメ", "漫画")):
        return "なんか面白そうなエンタメの話"
    if len(topic) >= 2:
        return f"なんか「{topic[0]}…」みたいな名前の話"
    return "前にちらっと聞いた何かの話"


@dataclass
class MemoryExtractionResult:
    notes: list[str] = field(default_factory=list)
    created_fact_ids: set[int] = field(default_factory=set)


def auto_extract_memories(
    user_text: str,
    last_assistant_text: str,
    last_unknown_terms: list[str],
    memory: ThreeLayerMemory,
) -> MemoryExtractionResult:
    """Lightweight rule-based memory updater for PoC."""
    result = MemoryExtractionResult()
    asking = is_question_utterance(user_text)

    # 1. Core memory: user name (require boundary after grammatical endings so ひなた isn't truncated)
    name_m = re.search(
        r"(?:俺|僕|私|わたし)の名前は([一-龥ァ-ヶぁ-んA-Za-z0-9ー]{1,12}?)(?:(?:だよ|です|だ|な|ね|よ|って)(?=[。！？!、\s]|$)|(?=[。！？!、\s]|$))|([一-龥ァ-ヶぁ-んA-Za-z0-9ー]{1,12}?)って呼んで",
        user_text,
    )
    if name_m and not asking:
        name = (name_m.group(1) or name_m.group(2) or "").strip()
        if name:
            memory.upsert_core("ユーザーの名前", name, category="profile")
            result.notes.append(f"[コア記憶] 名前={name}")

    # 2. Core memory: favorites
    fav_m = re.search(
        r"好きな(?:食べ物|ゲーム|もの|アニメ|音楽|こと)?は([一-龥ァ-ヶぁ-んA-Za-z0-9ー]{1,16})|([一-龥ァ-ヶぁ-んA-Za-z0-9ー]{2,12})(?:が一番好き|めっちゃ好き|大好き)",
        user_text,
    )
    if fav_m and not asking:
        fav = (fav_m.group(1) or fav_m.group(2) or "").strip()
        if fav and fav not in STOPWORDS:
            memory.upsert_core(f"好きなもの:{fav}", f"{fav}が好き", category="preference")
            result.notes.append(f"[コア記憶] 好き={fav}")

    # 3. Core memory: promises (ignore recall questions asking ABOUT promises!)
    if not asking and re.search(r"(?:約束|絶対忘れないで|忘れないで)", user_text):
        cleaned = user_text.strip()
        memory.upsert_core("大事な約束", cleaned, category="promise")
        result.notes.append("[コア記憶] 約束保存")

    # 4. Inside joke detection: user plays along with last unknown-word guess!
    if last_unknown_terms and detect_vibe(user_text) == "playful" and not asking:
        trigger = last_unknown_terms[0]
        premise = f"ユーザー「{user_text.strip()}」／ハル「{last_assistant_text.strip()[:45]}」のノリ"
        memory.add_or_boost_joke(
            trigger_word=trigger,
            joke_premise=premise,
            origin_quote=user_text.strip(),
        )
        result.notes.append(f"[内輪ネタ記憶] 「{trigger}」のボケを登録")
        return result

    # 5. Fact memory: everyday events (ignore questions like "前に食べたやつ何だっけ？")
    if not asking:
        eat_m = re.search(
            r"(?:昨日の昼に|昨日|今日|さっき|昼に|夜に|朝に|この前)?([一-龥ァ-ヶぁ-んA-Za-z0-9ー]{2,14}?)(?:を)?(?:食べた|食った|飲んだ|買った|観た|見た|行った)",
            user_text,
        )
        if eat_m:
            topic = eat_m.group(1).strip()
            topic = re.sub(r"^(?:そういえば|昨日の昼に|昨日の夜に|昨日|今日|さっき|昼に|夜に|朝に|この前|日の昼に|の昼に)", "", topic)
            topic = re.sub(r"^(?:に|で|を|が|は)", "", topic)
            if len(topic) >= 2 and topic not in STOPWORDS:
                fuzzy = make_fuzzy_summary(topic, user_text)
                fid = memory.add_or_update_fact(topic=topic, detail=user_text.strip(), fuzzy_summary=fuzzy)
                result.created_fact_ids.add(fid)
                result.notes.append(f"[事実記憶] {topic} (うろ覚え枠: {fuzzy})")

    # 6. Fact memory: user explicitly teaches a word ("XっていうのはYだよ")
    teach_m = re.search(r"([一-龥ァ-ヶA-Za-z0-9ー]{2,16})(?:っていうのは|ってのは|とは)(.{4,60})", user_text)
    if teach_m and not asking and detect_vibe(user_text) != "playful":
        topic = teach_m.group(1).strip()
        detail = teach_m.group(2).strip()
        fuzzy = make_fuzzy_summary(topic, detail)
        fid = memory.add_or_update_fact(topic=topic, detail=f"{topic}＝{detail}", fuzzy_summary=fuzzy)
        result.created_fact_ids.add(fid)
        result.notes.append(f"[事実記憶] 教わった知識: {topic}")

    return result
