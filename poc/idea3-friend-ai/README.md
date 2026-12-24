# 案3 PoC：知らない前提の「波長が合う友達チャットAI」

設計ドキュメント：[docs/idea3-friend-ai.md](../../docs/idea3-friend-ai.md)

## 構成
- `src/memory.py` — 3層SQLiteメモリ（コア記憶 / 忘却曲線＋うろ覚え圧縮の事実記憶 / 内輪ネタ記憶）
- `src/knowledge_gate.py` — ノリ判定・未知語抽出・事前知識リーク抑制プロンプト（知識境界ゲート）
- `src/llm.py` — ローカル Hugging Face Transformers ＋ PEFT LoRA 推論ラッパー（Qwen3 `enable_thinking=False` 対応）
- `src/pacing.py` — Markdown・思考タグ除去＆LINE風の短文分割・入力ディレイ演出
- `chat_cli.py` — LINE風CLIチャット（`/memory`, `/decay`, `/joke`, `/gate` コマンド付き）
- `benchmark_baseline.py` — Step 1 未知語知識リーク測定（Naive vs Gate）＆5シナリオ通し検証

## セットアップ（Windows / RTX 5080・RTX 4060 Ti）

```powershell
cd poc\idea3-friend-ai
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 実行方法

### 1. 単体テスト（GPU不要・数秒）
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 2. Step 1 ベースライン＆知識リーク検証（Naive vs 知識ゲート＋3層メモリ）
```powershell
# Qwen3-4B（デフォルト・HF認証不要）
.\.venv\Scripts\python.exe benchmark_baseline.py --model qwen3-4b

# Qwen3-1.7B（超軽量エッジサイズ検証）
.\.venv\Scripts\python.exe benchmark_baseline.py --model qwen3-1.7b
```
結果は `results/baseline_*.md` および `.json` に自動保存されます。

### 3. 対話CLIチャット（手触り確認）
```powershell
.\.venv\Scripts\python.exe chat_cli.py --model qwen3-4b --debug
```
チャット内コマンド：
- `/memory` : 3層メモリ（コア / 事実の強度 $S(t)$ / 内輪ネタ）を表示
- `/decay 36` : 仮想時計を36時間進めて「うろ覚え」や「忘却」を即座にテスト
- `/gate off` / `/gate on` : 素モデルと知識境界ゲートありのリアルタイム切替
- `/joke 光合成 目からビーム出る技` : 内輪ネタの手動登録
- `/reset` : メモリと履歴の全リセット
