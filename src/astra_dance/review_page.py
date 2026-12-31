"""試写ページは比較動画の位置を元の曲に対応させ、担当者が選んだ案と所見を保存します。"""

from __future__ import annotations

from pathlib import Path

from .io import encode, fresh


def write_review(root: Path, manifest: dict, *, score: dict) -> Path:
    """処理は同じフォルダーの比較動画を使うページを作り、既存のファイルを保護します。"""
    path = root / "review.html"
    # ブラウザーが利用者の記入した案名を script 要素の終了タグとして解釈しないようにします。
    data = {k: v for k, v in manifest.items() if k != "decision"}
    payload = encode(data, pretty=True).replace("<", r"\u003c")
    times = encode(score["times"]).replace("<", r"\u003c")
    with fresh(path) as output:
        output.write_text(_PAGE.replace("@@TIMES@@", times).replace("@@RECORD@@", payload), encoding="utf-8")
    return path


_PAGE = r"""<!doctype html>
<html lang="ja">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src file: 'self';
  script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>振り付けの試写 | Astra Dance</title>
<style>
:root {
  color-scheme: dark;
  --line: #304054;
  --muted: #adbed0;
  --mint: #7aded5;
  --panel: #131f2e;
  accent-color: var(--mint);
  font: 15px/1.6 "Yu Gothic UI", "Hiragino Sans", Meiryo, sans-serif;
  font-variant-numeric: tabular-nums;
  background: #0a121d;
  color: #f4f7fb;
}
* {box-sizing: border-box}
body {margin: auto; max-width: 1520px; padding: 0 clamp(14px, 3vw, 46px) 32px}
header, .bar, .numbers, .buttons, .take {display: flex; align-items: center; flex-wrap: wrap; gap: 8px}
header, .bar {justify-content: space-between}
header {padding: 20px 0}
h1, h2, h3, p, fieldset {margin: 0}
h1 {font-size: 1.27rem}
h1 span {font-size: 1rem; color: var(--mint); margin-right: 18px; letter-spacing: .04em}
h2 {font-size: 1.16rem}
p, small, #info {color: var(--muted); font-size: .89rem}
main {display: grid; grid-template-columns: minmax(0, 1fr) clamp(308px, 25vw, 364px);
      gap: clamp(16px, 2vw, 30px); align-items: start}
article, aside, details {border: 1px solid var(--line); border-radius: 14px; background: var(--panel)}
article {overflow: hidden}
video {display: block; width: 100%; max-height: 65vh; background: #050b11}
.bar {padding: 13px 16px}
.bar + .bar, .watch-row {border-top: 1px solid var(--line)}
.numbers {gap: 12px 22px}
.numbers span {display: grid; gap: 1px}
.numbers b {font-size: 1.18rem; line-height: 1.25}
#beat {color: var(--mint)}
#scene {white-space: pre-line; overflow-wrap: anywhere; display: grid; padding: 12px 16px; gap: 4px; border-top: 1px solid var(--line)}
#scene:empty {display: none}
.watch-row p, .take small {overflow-wrap: anywhere}
#checks button {border-color: #b3866c}
#checks .watch-row {gap: 6px}
.take div {display: grid; min-width: 0; gap: 4px}
button, textarea, .take {
  border: 1px solid #42566c; color: inherit; border-radius: 8px;
  background: #1a2a3b; font: inherit; overflow-wrap: anywhere;
}
button, .take {cursor: pointer; padding: 6px 12px; font-size: .92rem; min-height: 36px}
button:enabled:hover, .take:hover, textarea:focus {border-color: var(--mint)}
:focus-visible {outline: 2px solid var(--mint); outline-offset: 3px}
button[aria-pressed=true], button[aria-current=true], .take:has(:checked) {
  color: #a5f4ec; background: #163937; border-color: var(--mint);
}
button:disabled {opacity: .52; cursor: default}
details, #error {margin-top: 14px; padding: 12px 16px}
summary {cursor: pointer; font-weight: 600}
details p, #message {margin-top: 7px}
.watch-row {margin-top: 12px; padding-top: 12px; display: grid; gap: 8px}
.watch-row h3, .take span {border-left: 4px solid var(--mint); padding-left: 9px;
                           font-size: 1rem; overflow-wrap: anywhere; min-width: 0}
.watch-row:nth-child(2) h3, .take:nth-child(2) span {border-color: #ffae89}
.watch-row:nth-child(3) h3, .take:nth-child(3) span {border-color: #a2c6ff}
#warnings {color: #ffcbad; overflow-wrap: anywhere}
#warnings p, #error {color: #ffcbad}
aside {padding: 19px}
aside > p {margin-top: 6px}
fieldset {padding: 0; margin-top: 14px; border: 0; min-width: 0}
legend, .note {display: block; padding: 0; font-weight: 600}
.note {margin-top: 14px}
#choices {display: grid; gap: 7px; margin-top: 6px}
.take {flex-wrap: nowrap; gap: 12px; padding: 7px 10px}
input {margin: 0; width: 16px; height: 16px; flex: none}
textarea {display: block; width: 100%; padding: 8px 10px; margin-top: 5px; resize: vertical;
          font-weight: 400; background: #0d1825}
#save {margin-top: 18px; width: 100%; padding: 10px; font-size: 1rem; font-weight: 700;
       background: var(--mint); border-color: transparent; color: #092123}
#save:enabled:hover {background: #a5f4ec}
@media (max-width: 960px) {
  main {grid-template-columns: minmax(0, 1fr)}
  video {max-height: 70vh}
  #choices {grid-template-columns: repeat(auto-fit, minmax(min(150px, 100%), 1fr))}
}
@media (max-width: 540px) {
  header {padding: 14px 0}
  .bar, aside {padding: 12px}
  .numbers {width: 100%; justify-content: space-between; gap: 6px}
  button {padding: 6px 9px}
}
</style>
<header>
  <h1><span>Astra Dance</span>振り付けの試写</h1>
  <div id="info"></div>
</header>
<noscript>担当者はブラウザーで JavaScript を有効にすると、拍を確認して採用案を保存できます。</noscript>
<main>
  <section aria-label="比較動画">
    <article>
      <video id="movie" controls playsinline preload="auto" src="comparison.mp4"
             aria-label="振り付けの比較動画"></video>
      <p id="error" role="alert" hidden>ブラウザーが動画を再生できません。担当者は comparison.mp4 がこのページと同じフォルダーにあるか、
        ブラウザーが動画の形式に対応しているかを確認してください。</p>
      <div class="bar">
        <div class="numbers">
          <span><small>曲の拍</small><b id="beat"></b></span>
          <span><small>元のフレーム</small><b id="frame"></b></span>
          <span><small>曲の時刻</small><b id="seconds"></b></span>
        </div>
        <div class="buttons" role="group" aria-label="再生速度" id="rates">
          <button value="1" aria-pressed="true">等速</button>
          <button value="0.75" aria-pressed="false">0.75 倍</button>
          <button value="0.5" aria-pressed="false">半速</button>
        </div>
      </div>
      <div class="bar">
        <div class="buttons" id="ranges" role="group" aria-label="試写区間の先頭へ"></div>
        <div class="buttons">
          <button id="prev">1 枚戻る</button>
          <button id="next">1 枚進む</button>
        </div>
      </div>
      <div id="scene"></div>
    </article>
    <details id="warnings" hidden><summary>試写の注意点と全曲で適用できなかった指示</summary></details>
    <details>
      <summary>案ごとに動作の位置へ移動する</summary>
      <p>担当者が動作を選ぶと、動画は指定した拍に最も近い画像で一時停止します。映像の拍は計画の拍とわずかに異なる場合があります。</p>
      <div id="watch"></div>
    </details>
    <details id="checks" hidden>
      <summary>試写で体重の移り方や姿勢を確認する</summary>
      <p>評価器が示す全曲の判定は試写の目安です。担当者はボタンで区間内の該当箇所に移動できます。画面外にある指摘は各案の report.json に記録します。</p>
    </details>
  </section>
  <aside>
    <h2>試写の記録</h2>
    <p>担当者は最初に等速で映像を見て、印象に残った姿勢と拍を記録してください。</p>
    <fieldset>
      <legend>採用する案</legend>
      <div id="choices"></div>
    </fieldset>
    <label class="note">残す動き<textarea id="keep" rows="2" spellcheck="false"></textarea></label>
    <label class="note">変える動き<textarea id="change" rows="2" spellcheck="false"></textarea></label>
    <label class="note">判断理由<textarea id="reason" rows="3" spellcheck="false"></textarea></label>
    <button id="save" disabled>decision.json を保存</button>
    <p id="message" role="status">担当者が案を選ぶと、ブラウザーで試写の記録を保存できます。</p>
  </aside>
</main>
<script type="application/json" id="times">@@TIMES@@</script>
<script type="application/json" id="record">@@RECORD@@</script>
<script>
"use strict";
const el = id => document.getElementById(id);
const movie = el("movie");
const times = JSON.parse(el("times").textContent);
const source = el("record").textContent;
const {takes, windows, fps, audio, warnings} = JSON.parse(source);
el("info").textContent = [takes.length + " 案", windows.length + " 区間",
  "毎秒 " + fps + " フレーム", audio ? "音声あり" : "音声なし"].join("　");

function add(parent, tag, text = "", cls = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = cls;
  parent.append(node);
  return node;
}

// 試写は各区間の両端を含みます。処理は区間の秒数を丸めず、画像の枚数で境界を求めます。
let total = 0;
const starts = windows.map(({frames: [first, last]}, i) => {
  const index = total;
  total += last - first + 1;
  const label = "第 " + (i + 1) + " 区間　" + windows[i].beats.join("–") + " 拍";
  const button = add(el("ranges"), "button", label);
  button.title = "この区間の先頭へ移動します。終了拍は含みません。";
  button.onclick = () => seek(index, false);
  return index;
});

// 拍時刻表に沿って、テンポが変わる箇所でも前後の拍から元の画像の拍を求めます。
function beatAt(seconds) {
  let a = 0, b = times.length - 1;
  if (seconds <= times[a]) return a;
  if (seconds >= times[b]) return b;
  while (b - a > 1) {
    const mid = Math.floor((a + b) / 2);
    if (times[mid] <= seconds) a = mid;
    else b = mid;
  }
  return a + (seconds - times[a]) / (times[b] - times[a]);
}

let index = -1, section = -1;
function display(seconds) {
  const next = Math.max(0, Math.min(total - 1, Math.floor(seconds * fps + 0.0001)));
  if (index === next) return;
  index = next;
  let i = Math.max(section, 0);
  while (starts[i] > index) i--;
  while (starts[i + 1] <= index) i++;
  if (section !== i) {
    const buttons = el("ranges").children;
    if (section >= 0) buttons[section].removeAttribute("aria-current");
    buttons[i].setAttribute("aria-current", "true");
    section = i;
  }
  const frame = windows[i].frames[0] + index - starts[i];
  const time = (frame - 1) / fps;
  const beat = beatAt(time);
  el("beat").textContent = beat.toFixed(2);
  const notes = takes.map(take => {
    const scene = (take.scenes || []).find(s => s.beats[0] <= beat && beat < s.beats[1]);
    return scene && scene.purpose ? take.name + " ・ " + scene.purpose : "";
  }).filter(Boolean).join("\n");
  if (el("scene").textContent !== notes) el("scene").textContent = notes;
  el("frame").textContent = frame;
  el("seconds").textContent = time.toFixed(3) + " 秒";
  el("prev").disabled = index === 0;
  el("next").disabled = index === total - 1;
}

function seek(target, pause = true) {
  if (pause) movie.pause();
  // ブラウザーが境界で直前の画像を選ばないように、目的の画像の表示期間内を指定します。
  movie.currentTime = target === 0 ? 0 : (target + 0.25) / fps;
  display(movie.currentTime);
}
el("prev").onclick = () => seek(index - 1);
el("next").onclick = () => seek(index + 1);
for (const button of el("rates").children) {
  button.onclick = () => { movie.playbackRate = Number(button.value); };
}
movie.onratechange = () => {
  for (const button of el("rates").children) {
    button.setAttribute("aria-pressed", Number(button.value) === movie.playbackRate);
  }
};

// 処理は再生中だけ表示を更新し、再生操作を繰り返した場合も更新の予約を一つに保ちます。
let animation;
function refresh() {
  cancelAnimationFrame(animation);
  display(movie.currentTime);
  if (!movie.paused && !movie.ended) animation = requestAnimationFrame(refresh);
}
movie.onplaying = movie.onpause = movie.onseeked = movie.onended = refresh;
movie.onerror = () => { el("error").hidden = false; };
if (movie.error) movie.onerror();
window.addEventListener("pagehide", () => { movie.pause(); cancelAnimationFrame(animation); });
window.addEventListener("pageshow", refresh);
refresh();

function warn(text) {
  el("warnings").hidden = false;
  add(el("warnings"), "p", text);
}
for (const warning of warnings || []) warn(warning);
const kinds = {
  cue: "手の合図", hit: "決め姿勢", theme: "主題の姿勢", jump: "跳躍", spin: "旋回",
  wave: "腕のウェーブ", shoulder: "肩", chest: "胸", knees: "膝の曲げ伸ばし",
  nod: "うなずき", knee: "膝上げ", heel: "かかと上げ", sweep: "脚の振り出し"
};
for (const take of takes) {
  const label = add(el("choices"), "label", "", "take");
  const radio = add(label, "input");
  radio.type = "radio";
  radio.name = "chosen";
  radio.autocomplete = "off";
  radio.value = take.name;
  const title = add(label, "div");
  add(title, "span", take.name);
  if (take.idea) add(title, "small", take.idea);
  const status = {revise: "評価器は全曲の中に修正候補を見つけました。",
                  review: "評価器は映像で意図を確かめる箇所を見つけました。"};
  const pointsToCheck = take.checks || [];
  if (pointsToCheck.length || Object.hasOwn(status, take.selection)) {
    const checks = el("checks");
    checks.hidden = false;
    const group = add(checks, "div", "", "watch-row");
    add(group, "h3", take.name);
    if (Object.hasOwn(status, take.selection)) add(group, "p", status[take.selection]);
    const buttons = add(group, "div", "", "buttons");
    const note = add(group, "p");
    for (const issue of pointsToCheck) {
      const i = issue.window - 1;
      const text = issue.code + " ・ " + issue.frames.join("–") + " 枚目";
      const button = add(buttons, "button", text);
      button.title = issue.suggestion;
      button.onclick = () => {
        seek(starts[i] + issue.frame - windows[i].frames[0]);
        note.textContent = issue.part + " ・ " + issue.suggestion;
      };
    }
  }
  const row = add(el("watch"), "div", "", "watch-row");
  add(row, "h3", take.name);
  const list = add(row, "div", "", "buttons");
  const points = take.watch || [];
  if (!points.length) add(list, "p", "計画にはこの試写で確認する動作の指定がありません。");
  for (const point of points) {
    const i = point.window - 1;
    const kind = Object.hasOwn(kinds, point.kind) ? kinds[point.kind] : point.kind;
    const both = ["chest", "knees", "nod"].includes(point.kind);
    const side = both ? "" : point.side === "l" ? "左" : point.side === "r" ? "右" : "";
    const button = add(list, "button", point.beat + " 拍　" + side + kind);
    button.title = "第 " + point.window + " 区間の元のフレーム " + point.frame + " へ移動します。";
    button.onclick = () => seek(starts[i] + point.frame - windows[i].frames[0]);
  }
  for (const item of take.preserved || []) {
    if (windows.some(w => w.beats[0] <= item.beat && item.beat < w.beats[1])) {
      warn(take.name + " の " + item.beat + " 拍で " + item.fields.join("、") + " に元の動作を使います。" + item.reason);
    }
  }
  for (const item of take.skipped || []) {
    warn(take.name + " の " + (item.beat ?? item.requested) + " 拍で計画器が指示を省きました。" + item.reason);
  }
}

const save = el("save");
const selected = () => el("choices").querySelector(":checked");
let saving = false;
function edited() {
  save.disabled = saving || !selected();
  if (selected()) el("message").textContent = "ページを閉じる前に、担当者は記録を保存してください。";
}
el("choices").onchange = edited;
for (const key of ["keep", "change", "reason"]) el(key).oninput = edited;
save.onclick = () => {
  if (saving || !selected()) return;
  const decision = {chosen: selected().value, keep: el("keep").value,
                    change: el("change").value, reason: el("reason").value};
  // ブラウザーの数値変換で元の設定値の精度を失わないように、記録の本文をそのまま使います。
  const file = new Blob([source.slice(0, -1), ',\n  "decision": ', JSON.stringify(decision), '\n}\n'],
                        {type: "application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = "decision.json";
  save.disabled = saving = true;
  link.click();
  el("message").textContent = "ブラウザーに保存を依頼しました。担当者はダウンロード先を確認してください。";
  setTimeout(() => {
    URL.revokeObjectURL(link.href);
    saving = false;
    save.disabled = !selected();
  }, 1000);
};
</script>
</html>
"""
