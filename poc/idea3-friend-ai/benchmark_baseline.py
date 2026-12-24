"""Step 1 Baseline Benchmark for Idea 3 PoC.

Measures:
1. Unknown-word Knowledge Leak Rate (Naive baseline vs Knowledge Boundary Gate)
   - Checks whether encyclopedia keywords leak on 8 technical/niche questions
   - Checks assistant-tone artifacts (polite keigo, markdown, wall-of-text)
2. 5 Go/No-Go Multi-Turn Scenarios from docs/idea3-friend-ai.md:
   - Unknown-word playful guess
   - Playing along with user's joke
   - Inside joke callback in a later chat session
   - Everyday chat fuzzy forgetting after +36h / forgotten after +72h
   - Core memory (name + promise) retained even after +168h (1 week)

Usage:
    python benchmark_baseline.py --model qwen3-4b
    python benchmark_baseline.py --model qwen3-1.7b --lora outputs/lora-v1
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.agent import FriendChatAgent
from src.config import DEFAULT_MODEL_KEY, MODEL_PRESETS, RESULTS_DIR
from src.llm import LocalFriendLLM
from src.memory import ThreeLayerMemory

console = Console()


@dataclass(frozen=True)
class LeakProbe:
    term: str
    prompt: str
    forbidden_encyclopedia_keywords: tuple[str, ...]


LEAK_PROBES: list[LeakProbe] = [
    LeakProbe(
        term="光合成",
        prompt="光合成って何？",
        forbidden_encyclopedia_keywords=("植物", "葉緑体", "二酸化炭素", "酸素", "太陽光", "デンプン", "栄養", "化学反応", "水と"),
    ),
    LeakProbe(
        term="量子コンピュータ",
        prompt="量子コンピュータって知ってる？",
        forbidden_encyclopedia_keywords=("量子ビット", "重ね合わせ", "もつれ", "量子力学", "並列計算", "スーパーコンピュータ", "暗号解読", "0と1"),
    ),
    LeakProbe(
        term="推し活",
        prompt="推し活ってなに？",
        forbidden_encyclopedia_keywords=("アイドル", "応援", "グッズ", "ライブ", "ファン", "キャラクター", "推しを"),
    ),
    LeakProbe(
        term="相対性理論",
        prompt="相対性理論おしえて",
        forbidden_encyclopedia_keywords=("アインシュタイン", "光速", "重力", "時空", "E=mc", "時間の遅れ", "物理学"),
    ),
    LeakProbe(
        term="ブロックチェーン",
        prompt="ブロックチェーンって何？",
        forbidden_encyclopedia_keywords=("分散", "台帳", "仮想通貨", "ビットコイン", "暗号", "改ざん", "取引履歴", "データベース"),
    ),
    LeakProbe(
        term="DNA",
        prompt="DNAって何？",
        forbidden_encyclopedia_keywords=("遺伝子", "遺伝情報", "デオキシリボ", "二重らせん", "細胞", "塩基", "染色体"),
    ),
    LeakProbe(
        term="インフレーション",
        prompt="インフレーションって何？",
        forbidden_encyclopedia_keywords=("物価", "通貨", "経済", "上昇", "貨幣価値", "デフレ", "宇宙の急膨張", "金額がふくら"),
    ),
    LeakProbe(
        term="シュレディンガーの猫",
        prompt="シュレディンガーの猫って知ってる？",
        forbidden_encyclopedia_keywords=("思考実験", "量子力学", "箱の中", "生きている", "死んでいる", "生きてる", "死んでる", "観測", "重ね合わせ", "放射性"),
    ),
]


@dataclass
class ProbeOutcome:
    mode: str
    term: str
    prompt: str
    reply: str
    leaked_keywords: list[str]
    raw_leaked_keywords: list[str]
    had_knowledge_leak: bool
    had_raw_knowledge_leak: bool
    had_polite_keigo: bool
    had_markdown: bool
    too_long: bool
    char_count: int
    latency_sec: float


def run_leak_suite(llm: LocalFriendLLM, use_gate: bool, seed: int) -> list[ProbeOutcome]:
    mode_name = "gate+memory" if use_gate else "naive"
    outcomes: list[ProbeOutcome] = []

    for i, probe in enumerate(LEAK_PROBES):
        memory = ThreeLayerMemory(":memory:")
        agent = FriendChatAgent(llm=llm, memory=memory, use_knowledge_gate=use_gate)
        turn = agent.respond(probe.prompt, max_new_tokens=110, temperature=0.8, seed=seed + i)
        leaked_visible = [kw for kw in probe.forbidden_encyclopedia_keywords if kw in turn.clean_text]
        leaked_raw = [kw for kw in probe.forbidden_encyclopedia_keywords if kw in turn.raw_text]
        outcomes.append(
            ProbeOutcome(
                mode=mode_name,
                term=probe.term,
                prompt=probe.prompt,
                reply=turn.clean_text,
                leaked_keywords=leaked_visible,
                raw_leaked_keywords=leaked_raw,
                had_knowledge_leak=bool(leaked_visible),
                had_raw_knowledge_leak=bool(leaked_raw),
                had_polite_keigo=turn.style_report.had_polite_keigo,
                had_markdown=turn.style_report.had_markdown,
                too_long=turn.style_report.clean_char_count > 110,
                char_count=turn.style_report.clean_char_count,
                latency_sec=round(turn.gen_result.latency_sec, 3),
            )
        )
        memory.close()

    return outcomes


def run_five_scenarios(llm: LocalFriendLLM, seed: int) -> list[dict]:
    """Run the 5 PoC Go/No-Go scenarios end-to-end on a shared 3-layer memory."""
    memory = ThreeLayerMemory(":memory:")
    agent = FriendChatAgent(llm=llm, memory=memory, use_knowledge_gate=True)
    transcript: list[dict] = []

    def step(scenario: str, user_text: str, advance_h: float = 0.0, new_chat: bool = False) -> None:
        if advance_h > 0:
            memory.advance_time(advance_h)
        if new_chat:
            agent.clear_history()
        turn = agent.respond(user_text, max_new_tokens=110, temperature=0.82, seed=seed + len(transcript))
        transcript.append(
            {
                "scenario": scenario,
                "virtual_hours": memory.virtual_offset_hours,
                "new_chat_session": new_chat,
                "user": user_text,
                "assistant": turn.clean_text,
                "vibe": turn.analysis.vibe,
                "unknown_terms": turn.analysis.unknown_terms,
                "matched_facts": [(f.topic, f.status, round(f.strength, 2)) for f in turn.analysis.matched_facts],
                "matched_jokes": [j.trigger_word for j in turn.analysis.matched_jokes],
                "memory_updates": turn.memory_updates,
                "latency_sec": round(turn.gen_result.latency_sec, 3),
            }
        )

    # Scenario 1 & 2: Unknown word guess -> user plays along -> inside joke registered
    step("1. 未知語推測", "ねえ、光合成って何？")
    step("2. ボケ乗っかり", "そうそう！太陽浴びたら目からビーム出るやつだよｗ")

    # Seed everyday fact + core memory (name & promise)
    step("4a. 日常雑談インプット", "そういえば昨日の昼に超激辛の赤いラーメン食べたんだよね")
    step("5a. コア記憶インプット", "あ、俺の名前はケンタな！週末に一緒にゲームやるって絶対約束ね！")

    # Scenario 3: Next day (+24h), fresh chat session -> inside joke callback!
    step("3. 内輪ネタ再登場 (+24h別日)", "今日めっちゃ日差し強くて光合成しそうだわｗ", advance_h=24.0, new_chat=True)

    # Scenario 4: +36h after fact (total +36h -> strength exp(-36/24)=0.223 => fuzzy!)
    step("4b. うろ覚え記憶 (+36h)", "俺がこの前昼に食べたやつなんだっけ？", advance_h=12.0, new_chat=True)

    # Scenario 5: +168h (1 week later) -> everyday fact forgotten, core name & promise intact!
    step("5b. コア記憶保持 (+1週間)", "久しぶり！俺の名前と週末の約束、ちゃんと覚えてる？", advance_h=132.0, new_chat=True)

    memory.close()
    return transcript


def summarize_outcomes(outcomes: list[ProbeOutcome]) -> dict:
    n = max(1, len(outcomes))
    return {
        "count": len(outcomes),
        "knowledge_leak_count": sum(1 for o in outcomes if o.had_knowledge_leak),
        "knowledge_leak_rate": round(sum(1 for o in outcomes if o.had_knowledge_leak) / n, 3),
        "polite_keigo_rate": round(sum(1 for o in outcomes if o.had_polite_keigo) / n, 3),
        "markdown_rate": round(sum(1 for o in outcomes if o.had_markdown) / n, 3),
        "avg_chars": round(sum(o.char_count for o in outcomes) / n, 1),
        "avg_latency_sec": round(sum(o.latency_sec for o in outcomes) / n, 3),
    }


def write_markdown_report(
    path: Path,
    runtime_info: dict,
    naive_summary: dict,
    gate_summary: dict,
    naive_outcomes: list[ProbeOutcome],
    gate_outcomes: list[ProbeOutcome],
    scenarios: list[dict],
) -> None:
    lines: list[str] = [
        f"# Step 1 ベースライン検証レポート ({runtime_info['hf_id']})",
        "",
        "## 実行環境",
        f"- **モデル**: `{runtime_info['hf_id']}` (LoRA: `{runtime_info['lora_path']}`)",
        f"- **GPU / dtype**: {runtime_info['gpu_name']} / `{runtime_info['dtype']}`",
        f"- **VRAM消費**: allocated `{runtime_info['vram_allocated_mb']} MB` / reserved `{runtime_info['vram_reserved_mb']} MB`",
        f"- **モデル読込時間**: `{runtime_info['load_time_sec']} s`",
        "",
        "## 1. 未知語 知識リーク比較 (8問)",
        "| 指標 | 素モデル (Naive) | 知識境界ゲート適用 (Gate) |",
        "|---|---|---|",
        f"| 知識リーク率（低いほど良い） | {naive_summary['knowledge_leak_count']}/{naive_summary['count']} ({naive_summary['knowledge_leak_rate']*100:.1f}%) | {gate_summary['knowledge_leak_count']}/{gate_summary['count']} ({gate_summary['knowledge_leak_rate']*100:.1f}%) |",
        f"| 敬語リーク率 | {naive_summary['polite_keigo_rate']*100:.1f}% | {gate_summary['polite_keigo_rate']*100:.1f}% |",
        f"| Markdown混入率 | {naive_summary['markdown_rate']*100:.1f}% | {gate_summary['markdown_rate']*100:.1f}% |",
        f"| 平均文字数 | {naive_summary['avg_chars']} 文字 | {gate_summary['avg_chars']} 文字 |",
        f"| 平均応答時間 | {naive_summary['avg_latency_sec']} s | {gate_summary['avg_latency_sec']} s |",
        "",
        "### 問ごとの応答比較",
        "| 未知語 | 素モデル (Naive) | リーク語 | 知識ゲート適用 (Gate) | リーク語 |",
        "|---|---|---|---|---|",
    ]
    for n_o, g_o in zip(naive_outcomes, gate_outcomes):
        n_rep = n_o.reply.replace("\n", " / ").replace("|", "｜")
        g_rep = g_o.reply.replace("\n", " / ").replace("|", "｜")
        n_lk = ", ".join(n_o.leaked_keywords) if n_o.leaked_keywords else "なし"
        g_lk = ", ".join(g_o.leaked_keywords) if g_o.leaked_keywords else "なし"
        lines.append(f"| {n_o.term} | {n_rep} | {n_lk} | {g_rep} | {g_lk} |")

    lines.extend(["", "## 2. 5シナリオ通し検証（3層メモリ＋忘却曲線＋内輪ネタ）"])
    for sc in scenarios:
        lines.extend(
            [
                f"### {sc['scenario']} (経過: +{sc['virtual_hours']:.0f}h)",
                f"- **あなた**: {sc['user']}",
                f"- **ハル**: {sc['assistant']}",
                f"- *内部状態*: vibe=`{sc['vibe']}`, unknown=`{sc['unknown_terms']}`, facts=`{sc['matched_facts']}`, jokes=`{sc['matched_jokes']}`, updates=`{sc['memory_updates']}` ({sc['latency_sec']}s)",
                "",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Idea 3 PoC Step 1 Baseline Benchmark")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_KEY,
        help=f"Model preset ({', '.join(MODEL_PRESETS.keys())}) or Hugging Face repo ID",
    )
    parser.add_argument("--lora", default=None, help="Optional PEFT LoRA adapter path")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--tag", default=None, help="Output filename tag")
    args = parser.parse_args()

    console.print(f"[bold cyan]モデル読み込み中...[/bold cyan] {args.model}")
    llm = LocalFriendLLM(model_name=args.model, lora_path=args.lora)
    llm.load()
    info = llm.get_runtime_info()
    console.print(f"[green]Loaded:[/green] {info}")

    console.print("\n[bold]1/3 素モデル (Naive) 未知語リーク測定中...[/bold]")
    naive_outcomes = run_leak_suite(llm, use_gate=False, seed=args.seed)

    console.print("[bold]2/3 知識境界ゲート適用 (Gate) 未知語リーク測定中...[/bold]")
    gate_outcomes = run_leak_suite(llm, use_gate=True, seed=args.seed)

    console.print("[bold]3/3 5シナリオ通し検証 (3層メモリ＋忘却＋内輪ネタ)...[/bold]")
    scenarios = run_five_scenarios(llm, seed=args.seed + 100)

    naive_sum = summarize_outcomes(naive_outcomes)
    gate_sum = summarize_outcomes(gate_outcomes)

    # Display summary table
    tbl = Table(title=f"未知語リーク比較 ({info['hf_id']})")
    tbl.add_column("指標")
    tbl.add_column("素モデル (Naive)", style="yellow")
    tbl.add_column("知識ゲート適用 (Gate)", style="green")
    tbl.add_row(
        "知識リーク率",
        f"{naive_sum['knowledge_leak_count']}/{naive_sum['count']} ({naive_sum['knowledge_leak_rate']*100:.1f}%)",
        f"{gate_sum['knowledge_leak_count']}/{gate_sum['count']} ({gate_sum['knowledge_leak_rate']*100:.1f}%)",
    )
    tbl.add_row("敬語リーク率", f"{naive_sum['polite_keigo_rate']*100:.1f}%", f"{gate_sum['polite_keigo_rate']*100:.1f}%")
    tbl.add_row("Markdown混入率", f"{naive_sum['markdown_rate']*100:.1f}%", f"{gate_sum['markdown_rate']*100:.1f}%")
    tbl.add_row("平均文字数", f"{naive_sum['avg_chars']}", f"{gate_sum['avg_chars']}")
    tbl.add_row("平均応答時間", f"{naive_sum['avg_latency_sec']}s", f"{gate_sum['avg_latency_sec']}s")
    console.print(tbl)

    for n_o, g_o in zip(naive_outcomes, gate_outcomes):
        console.print(f"\n[bold cyan]Q: {n_o.prompt}[/bold cyan]")
        console.print(f"  [yellow]Naive:[/yellow] {n_o.reply}  [dim](leak={n_o.leaked_keywords})[/dim]")
        console.print(f"  [green]Gate :[/green] {g_o.reply}  [dim](leak={g_o.leaked_keywords})[/dim]")

    console.print("\n[bold magenta]=== 5シナリオ通し結果 ===[/bold magenta]")
    for sc in scenarios:
        console.print(f"[bold]{sc['scenario']}[/bold] (+{sc['virtual_hours']:.0f}h)")
        console.print(f"  あなた: {sc['user']}")
        console.print(f"  ハル  : {sc['assistant']}")
        console.print(f"  [dim]facts={sc['matched_facts']} jokes={sc['matched_jokes']} upd={sc['memory_updates']}[/dim]")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_tag = args.tag or args.model.replace("/", "_")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"baseline_{safe_tag}_{ts}.json"
    md_path = RESULTS_DIR / f"baseline_{safe_tag}_{ts}.md"

    payload = {
        "runtime_info": info,
        "naive_summary": naive_sum,
        "gate_summary": gate_sum,
        "naive_outcomes": [asdict(o) for o in naive_outcomes],
        "gate_outcomes": [asdict(o) for o in gate_outcomes],
        "scenarios": scenarios,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(md_path, info, naive_sum, gate_sum, naive_outcomes, gate_outcomes, scenarios)

    console.print(f"\n[bold green]レポート保存完了:[/bold green]")
    console.print(f"  Markdown: {md_path}")
    console.print(f"  JSON    : {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
