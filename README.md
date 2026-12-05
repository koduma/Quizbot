<img width="1906" height="944" alt="Quizbot" src="https://github.com/user-attachments/assets/f67b1c6b-22f5-4184-a093-afcac48b94ba" />


# FastQuizBot — クイズ$ミリオネア ショーゲーム版 (`enwiki` 専用)

アップロードされた `FQB_NN_for_Linux_new.py` を改造し、**英語版 Wikipedia (`enwiki`) 専用**の出題エンジン・4択評価パイプライン・ローカル Web ショースタジオを統合したフルパッケージです。

## 収録ファイル

| ファイル名 | 説明 |
| :--- | :--- |
| `FQB_millionaire_show.py` | 改造済みクイズBot本体＋`enwiki`専用15段階ミリオネア出題器＋Webサーバー（単体でも動作、HTML内蔵） |
| `millionaire_frontend.html` | ショー画面＆右側5-Brain分析HUDのフロントエンド（カスタマイズ用） |
| `run_millionaire_linux.sh` | Linux用ワンクリック起動スクリプト（`.venv` 自動検出） |
| `run_millionaire_win.bat` | Windows用ワンクリック起動バッチ（`.venv` 自動検出） |

## 起動方法（本番データ連携）

普段お使いの `FastQuizbot` フォルダ（`metadata2.txt`, `offsets.bin`, `indices.bin`, `w_data.bin`, `train2.txt`, `train_num2.txt`, `NoAns2.txt`, `nn_weights.txt`, `dbpedia_types.txt`, `score_calc.so`/`.dll` があるディレクトリ）に `FQB_millionaire_show.py` を置いて実行してください。

```bash
source .venv/bin/activate
python3 FQB_millionaire_show.py
```

ブラウザが自動で開き `http://127.0.0.1:18090/` でミリオネアのショーが始まります。

## 主な改造ポイント

1. **2つのゲームモードを搭載**
   - **👤 1. Human Player**: 人間が15問連続正解（`$100` → `$1,000` セーフヘイブン → `$32,000` セーフヘイブン → `$1,000,000`）に挑むモード。ファイナルアンサー確認、ドロップアウト、3つのライフライン（`50:50` / `📞 Ask QuizBot` / `📊 5-Brain Poll`）を完備。
   - **🤖 2. QuizBot Auto**: アップロードされたクイズBot自身が自動でミリオネアに挑戦するモード（`▶ Auto-Run Bot` 連続実行 / `Step 1Q ▶` 1問ずつ検証、低確信度での戦略的ライフライン使用、不正解時の `🧠 Reinforce (+4 Weight)` 強化学習更新に対応）。
2. **右側のリアルタイム QuizBot 分析 HUD**
   - A〜D 各選択肢に対する `MinimalStackingNN` 勝率バー＆ `RRF` スコア
   - 5つの脳（`CSR BoW` / `Jaccard` / `SequenceMatcher 語順` / `BM25Okapi` / `CrossEncoder MiniLM-L6`）の正規化特徴量マトリクス
   - `Wilson Lower Bound` 確信度 `sz`、評価ランク `S / A / C / F`、RRF重みモード（`BoW [10, 0.1..]` vs `Flat [1, 1..]`）
   - 4択を見る前の自由連想 `Open-Vocab Free Recall Top-5`、`hint` 語、`Cut_en` フィルタ済みトークン、CSR共起エッジ重み、`en.wikipedia.org` 元記事リンクを表示
3. **4択処理と `enwiki` 専用出題への対応改造**
   - 元の `select` モードの `.capitalize()` により複合語や頭字語（`Albert Einstein`, `DNA` 等）が辞書落ちする問題を `get_train_id_robust`＋複合語トークンフォールバック＋全選択肢 `enwiki` リード文取得で解消。
   - `score_calc.so`/`.dll` が無い環境でも動く純Python CSRフォールバックを追加。
   - `metadata2.txt`（`enwiki` 全記事タイトル）を `NoAns` 出現頻度で15段階に層別化し、`dbpedia_types.txt` の同一エンティティ型から紛らわしい誤答3つを自動生成し、`en.wikipedia.org/w/api.php` の冒頭文のみから穴埋め問題を生成します。



https://github.com/user-attachments/assets/587d5448-987f-4743-8b7d-7af8b83fc642




