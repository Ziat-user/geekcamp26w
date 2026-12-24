"""Interactive LINE-style CLI chat for Idea 3 PoC (Friend AI).

Usage:
    python chat_cli.py --model qwen3-4b
    python chat_cli.py --model qwen3-1.7b --no-delay
    python chat_cli.py --model qwen3-4b --lora outputs/lora-v1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.agent import FriendChatAgent
from src.config import DEFAULT_DB_PATH, DEFAULT_MODEL_KEY, MODEL_PRESETS
from src.llm import LocalFriendLLM
from src.memory import ThreeLayerMemory
from src.pacing import estimate_typing_delay_sec

console = Console()


def render_memory_dump(memory: ThreeLayerMemory) -> None:
    core = memory.get_all_core()
    facts = memory.get_all_facts(include_forgotten=True)
    jokes = memory.get_all_jokes()

    console.print(f"[dim]仮想経過時間: +{memory.virtual_offset_hours:.1f} 時間[/dim]")

    t_core = Table(title="1. コア記憶（忘れない）", show_lines=False)
    t_core.add_column("カテゴリ", style="cyan")
    t_core.add_column("キー", style="bold")
    t_core.add_column("内容")
    for c in core:
        t_core.add_row(c.category, c.key, c.value)
    console.print(t_core if core else "[dim]コア記憶はまだ空です[/dim]")

    t_fact = Table(title="2. 事実記憶（忘却曲線）", show_lines=False)
    t_fact.add_column("トピック", style="bold")
    t_fact.add_column("状態")
    t_fact.add_column("強度 S(t)")
    t_fact.add_column("τ(h)")
    t_fact.add_column("見える内容")
    for f in facts:
        color = {"clear": "green", "fuzzy": "yellow", "forgotten": "red"}[f.status]
        visible = f.detail if f.status == "clear" else (f.fuzzy_summary if f.status == "fuzzy" else "(忘却済み)")
        t_fact.add_row(
            f.topic,
            f"[{color}]{f.status}[/{color}]",
            f"{f.strength:.2f}",
            f"{f.tau_hours:.1f}",
            visible,
        )
    console.print(t_fact if facts else "[dim]事実記憶はまだ空です[/dim]")

    t_joke = Table(title="3. 内輪ネタ記憶（ボケ・ジョーク）", show_lines=False)
    t_joke.add_column("トリガー語", style="magenta bold")
    t_joke.add_column("内輪ネタ内容")
    t_joke.add_column("ウケ度")
    for j in jokes:
        t_joke.add_row(j.trigger_word, j.joke_premise, str(j.laugh_score))
    console.print(t_joke if jokes else "[dim]内輪ネタはまだ空です[/dim]")


def print_help() -> None:
    console.print(
        Panel(
            "\n".join(
                [
                    "[bold]/memory[/bold]            3層メモリと忘却状態を表示",
                    "[bold]/decay <時間>[/bold]      仮想時計を進める（例: /decay 48 で2日後を再現）",
                    "[bold]/joke <語> <ネタ>[/bold]  内輪ネタを手動登録（例: /joke 光合成 目からビーム出る技）",
                    "[bold]/gate on|off[/bold]       知識境界ゲートのON/OFF切替（素モデル比較用）",
                    "[bold]/debug on|off[/bold]      未知語検出・レイテンシ等のデバッグ表示切替",
                    "[bold]/newchat[/bold]           直近の会話履歴だけクリア（3層メモリは保持）",
                    "[bold]/reset[/bold]             3層メモリも会話履歴も全消去",
                    "[bold]/stats[/bold]             モデル・VRAM情報を表示",
                    "[bold]/quit[/bold]              終了",
                ]
            ),
            title="コマンド一覧",
            border_style="blue",
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Idea 3 PoC: 波長が合う友達チャットAI CLI")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_KEY,
        help=f"Model preset ({', '.join(MODEL_PRESETS.keys())}) or Hugging Face repo ID",
    )
    parser.add_argument("--lora", default=None, help="Optional PEFT LoRA adapter directory")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite DB path")
    parser.add_argument("--no-gate", action="store_true", help="Disable Knowledge Gate (naive baseline)")
    parser.add_argument("--no-delay", action="store_true", help="Disable LINE-like typing delay")
    parser.add_argument("--debug", action="store_true", help="Show gate analysis & latency each turn")
    parser.add_argument("--temp", type=float, default=0.85, help="Sampling temperature")
    args = parser.parse_args()

    console.print(f"[bold cyan]モデル読み込み中...[/bold cyan] ({args.model})")
    llm = LocalFriendLLM(model_name=args.model, lora_path=args.lora)
    llm.load()
    info = llm.get_runtime_info()
    console.print(
        f"[green]準備完了！[/green] {info['hf_id']} | {info['gpu_name']} ({info['dtype']}) | "
        f"VRAM: {info['vram_allocated_mb']:.0f}MB | 読込: {info['load_time_sec']}s"
    )
    console.print("[dim]話しかけてみて！ /help でコマンド一覧、/quit で終了[/dim]\n")

    memory = ThreeLayerMemory(db_path=Path(args.db))
    agent = FriendChatAgent(llm=llm, memory=memory, use_knowledge_gate=not args.no_gate)
    debug_mode = args.debug

    try:
        while True:
            try:
                user_text = console.input("[bold green]あなた > [/bold green]").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]またね〜！[/dim]")
                break

            if not user_text:
                continue

            if user_text.startswith("/"):
                parts = user_text.split(maxsplit=2)
                cmd = parts[0].lower()
                if cmd in ("/quit", "/exit", "/q"):
                    console.print("[dim]またね〜！[/dim]")
                    break
                elif cmd == "/help":
                    print_help()
                elif cmd == "/memory":
                    render_memory_dump(memory)
                elif cmd == "/decay":
                    try:
                        hours = float(parts[1]) if len(parts) >= 2 else 24.0
                        total = memory.advance_time(hours)
                    except ValueError:
                        console.print("[red]/decay には0以上の数値を指定してください（例: /decay 24）[/red]")
                    else:
                        console.print(f"[yellow]時計を +{hours:.1f}時間進めました（累計 +{total:.1f}時間）[/yellow]")
                elif cmd == "/joke" and len(parts) >= 3:
                    memory.add_or_boost_joke(parts[1], parts[2])
                    console.print(f"[magenta]内輪ネタ登録: 「{parts[1]}」→ {parts[2]}[/magenta]")
                elif cmd == "/gate" and len(parts) >= 2:
                    agent.use_knowledge_gate = parts[1].lower() == "on"
                    state = "ON" if agent.use_knowledge_gate else "OFF (素モデル)"
                    console.print(f"[cyan]知識境界ゲート: {state}[/cyan]")
                elif cmd == "/debug" and len(parts) >= 2:
                    debug_mode = parts[1].lower() == "on"
                    console.print(f"[cyan]デバッグ表示: {'ON' if debug_mode else 'OFF'}[/cyan]")
                elif cmd == "/newchat":
                    agent.clear_history()
                    console.print("[yellow]会話履歴をクリアしました（3層メモリは保持）[/yellow]")
                elif cmd == "/reset":
                    agent.clear_history()
                    memory.reset_all()
                    console.print("[red]3層メモリと会話履歴をすべてリセットしました[/red]")
                elif cmd == "/stats":
                    console.print(llm.get_runtime_info())
                else:
                    console.print("[red]不明なコマンドです。/help を確認してください。[/red]")
                continue

            turn = agent.respond(user_text, temperature=args.temp)

            for idx, bubble in enumerate(turn.bubbles):
                if not args.no_delay:
                    delay = estimate_typing_delay_sec(bubble)
                    if idx == 0:
                        delay = min(delay, 0.5)
                    time.sleep(delay)
                console.print(f"[bold magenta]ハル   > [/bold magenta]{bubble}")

            if debug_mode:
                a = turn.analysis
                g = turn.gen_result
                console.print(
                    f"[dim]  [vibe={a.vibe} | unknown={a.unknown_terms} | "
                    f"facts={[(f.topic, f.status) for f in a.matched_facts]} | "
                    f"jokes={[j.trigger_word for j in a.matched_jokes]} | "
                    f"{g.latency_sec:.2f}s / {g.generated_tokens}tok | "
                    f"mem_upd={turn.memory_updates}][/dim]"
                )
    finally:
        memory.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
