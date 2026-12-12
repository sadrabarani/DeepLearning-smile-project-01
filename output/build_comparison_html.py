"""Build a standalone comparison page from output/comparison.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "output" / "comparison.json").read_text(encoding="utf-8"))
legacy = json.loads((ROOT / "output" / "baseline_legacy.json").read_text(encoding="utf-8"))
payload = {"report": data, "legacy": legacy}

html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smile model comparison</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #f4f1ea;
    --ink: #1c1915;
    --muted: #6b645b;
    --line: #e3dcd0;
    --card: #fffdf8;
    --accent: #0f6e56;
    --accent-soft: #e5f4ef;
    --gold: #9a6b12;
    --gold-soft: #fbf3df;
    --bad: #9b3d2e;
    --shadow: 0 10px 30px rgba(40, 32, 20, 0.06);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background:
      radial-gradient(1200px 500px at 100% -10%, #efe6d4 0%, transparent 55%),
      var(--bg);
    color: var(--ink);
    font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
    line-height: 1.55;
  }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 36px 22px 72px; }
  header h1 { font-size: 32px; margin: 0 0 8px; letter-spacing: -0.03em; }
  header p { margin: 0; color: var(--muted); max-width: 720px; }
  .meta { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
  .pill {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 13px;
    color: var(--muted);
  }
  .hero {
    margin-top: 22px;
    background: linear-gradient(135deg, #143d34, #0f6e56);
    color: #f6fff9;
    border-radius: 18px;
    padding: 22px 24px;
    display: grid;
    grid-template-columns: 1.4fr 1fr;
    gap: 18px;
    box-shadow: var(--shadow);
  }
  .hero h2 { margin: 0 0 6px; font-size: 22px; }
  .hero .why { opacity: 0.88; font-size: 14px; }
  .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .stat {
    background: rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 10px 12px;
  }
  .stat b { display: block; font-size: 22px; font-variant-numeric: tabular-nums; }
  .stat span { font-size: 12px; opacity: 0.8; }
  section { margin-top: 28px; }
  h3 { margin: 0 0 12px; font-size: 18px; }
  .note { color: var(--muted); font-size: 13.5px; margin: -4px 0 12px; }
  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 16px;
    box-shadow: var(--shadow);
    overflow: hidden;
  }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { padding: 11px 12px; text-align: left; border-bottom: 1px solid var(--line); vertical-align: middle; }
  th {
    font-weight: 600;
    font-size: 12.5px;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
    background: #faf7f1;
    white-space: nowrap;
  }
  th:hover { color: var(--ink); }
  tr:last-child td { border-bottom: 0; }
  tr.selected td { background: var(--gold-soft); }
  tr.clickable { cursor: pointer; }
  tr.clickable:hover td { background: #f7f3ea; }
  tr.selected.clickable:hover td { background: #f6edd4; }
  .num { font-variant-numeric: tabular-nums; font-weight: 500; }
  .best { color: var(--accent); font-weight: 700; }
  .name { font-weight: 600; }
  .sub { display: block; color: var(--muted); font-weight: 400; font-size: 12px; }
  .bar {
    height: 7px;
    background: #efe8dc;
    border-radius: 99px;
    margin-top: 5px;
    overflow: hidden;
    min-width: 88px;
  }
  .bar > i {
    display: block;
    height: 100%;
    background: linear-gradient(90deg, #8fb9ad, #0f6e56);
    border-radius: 99px;
  }
  tr.selected .bar > i { background: linear-gradient(90deg, #e2c27a, #9a6b12); }
  .toolbar { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; align-items: center; }
  button.chip {
    border: 1px solid var(--line);
    background: var(--card);
    border-radius: 999px;
    padding: 6px 14px;
    font-family: inherit;
    cursor: pointer;
    color: var(--ink);
  }
  button.chip.on { background: var(--ink); color: #fff; border-color: var(--ink); }
  .grid { display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 14px; }
  .panel { padding: 16px 18px 18px; }
  .panel h4 { margin: 0 0 4px; }
  .panel p { margin: 0 0 10px; }
  .panel p:last-child { margin-bottom: 0; }
  .cm {
    display: grid;
    grid-template-columns: 72px 1fr 1fr;
    gap: 6px;
    align-items: center;
    margin-top: 10px;
  }
  .cm .h, .cm .lab { font-size: 12px; color: var(--muted); text-align: center; }
  .cell {
    border-radius: 10px;
    padding: 12px 8px;
    text-align: center;
    font-family: "IBM Plex Sans", sans-serif;
    font-weight: 600;
  }
  .tn { background: #e7f6ef; color: #0d5c45; }
  .tp { background: #e7f0fb; color: #1d4f86; }
  .fp, .fn { background: #fdeceb; color: #8d3326; }
  .sweep { display: flex; gap: 8px; align-items: flex-end; height: 120px; margin-top: 8px; }
  .tick { flex: 1; text-align: center; font-size: 11px; color: var(--muted); }
  .tick .col {
    height: 92px;
    display: flex;
    align-items: flex-end;
    justify-content: center;
  }
  .tick .col b {
    display: block;
    width: 18px;
    border-radius: 6px 6px 2px 2px;
    background: #c9ddd6;
  }
  .tick.on .col b { background: var(--accent); }
  .bins { width: 100%; }
  .seed-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .seed {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 14px 16px;
  }
  .seed b { font-family: "IBM Plex Sans", sans-serif; font-size: 20px; }
  .two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .legacy td, .legacy th { font-size: 13.5px; }
  footer { margin-top: 28px; color: var(--muted); font-size: 12.5px; }
  @media (max-width: 860px) {
    .hero, .grid, .two, .seed-row, .stats { grid-template-columns: 1fr; }
    .wrap { padding: 22px 14px 48px; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Model accuracy comparison</h1>
    <p>Numbers from <span class="num">output/comparison.json</span> on the new GENKI-4K split. The video model was chosen by validation accuracy, not by the test set.</p>
    <div class="meta" id="meta"></div>
  </header>

  <div class="hero" id="hero"></div>

  <section>
    <h3>Three MobileNetV2 seeds</h3>
    <p class="note" id="seed-note"></p>
    <div class="seed-row" id="seeds"></div>
  </section>

  <section>
    <h3>All runs</h3>
    <p class="note">Click a column title to sort. Click a row to show that run’s confusion matrix, threshold sweep, and head-pose accuracy below. Accuracy bars run from 88% to 100% so small gaps stay visible. Bold marks the best value in that column for the current view.</p>
    <div class="toolbar">
      <button class="chip on" id="all-btn" type="button">All runs</button>
      <button class="chip" id="s42-btn" type="button">Seed 42 only</button>
    </div>
    <div class="card">
      <table id="table">
        <thead>
          <tr>
            <th data-k="label">Model</th>
            <th data-k="val">Validation</th>
            <th data-k="test">Test</th>
            <th data-k="f1">Smile F1</th>
            <th data-k="e2e">End-to-end</th>
            <th data-k="thr">Threshold</th>
            <th data-k="epoch">Best epoch</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section>
    <h3 id="detail-title">Run details</h3>
    <div class="grid">
      <div class="card panel" id="detail-cm"></div>
      <div class="card panel" id="detail-sweep"></div>
    </div>
    <div class="card panel" id="detail-pose" style="margin-top:14px"></div>
  </section>

  <section>
    <h3>Eye alignment vs square crop</h3>
    <p class="note">On the 599 shared test images, at a fixed threshold of 0.5, so a locked threshold does not change the result.</p>
    <div class="two" id="align"></div>
  </section>

  <section>
    <h3>First version, old split</h3>
    <p class="note" id="legacy-note"></p>
    <div class="card">
      <table class="legacy" id="legacy"></table>
    </div>
    <div class="card panel" style="margin-top:14px">
      <h4>Why the first MobileNet was so far behind</h4>
      <p>On that same old test set the CNN trained from scratch reached 93.8% and MobileNetV2 reached 79.7%. The split and the crop were identical, so the pretrained model was trained poorly. Do not read the later 94% as a direct gain over 79.7%: the new split and the square 224 crop are different.</p>
      <p>The weights came from ImageNet, trained at 224. The first version stretched each face into 96×96. After the stride-2 stages the feature map is about 3×3, while the same network at 224 keeps about 7×7. Those filters also expect edges and texture at the ImageNet scale, and stretching a rectangular face into a square warps the eyes and the mouth. The CNN grew up on that warped input and could learn the distortion. MobileNet could not.</p>
      <p>The new head was updated too fast. For five epochs only the classifier trained, with Adam at 0.001. Then only the last blocks trained, at 1e-5, with the head at 1e-4. A learning rate of 0.001 is high for a random linear layer on frozen ImageNet features, and there was no schedule, so the rate stayed constant. The early layers never adapted to the small stretched faces.</p>
      <p>Frozen batch-norm layers were left in train mode, so GENKI batches overwrote the ImageNet running statistics. The current loop keeps those frozen layers in eval.</p>
      <p>The old confusion matrix shows the bias: 197 true no-smile, 79 false smile, 43 missed smile, 281 true smile. No-smile F1 was 76.4% and smile F1 was 82.2%. The threshold was fixed at 0.5. Moving it would not recover about 14 points; the features themselves were the problem.</p>
      <p>The current run is the same architecture: a square 224 crop, the head alone at 3e-4, then the full backbone at 3e-5, two warmup epochs and cosine decay, and frozen batch-norm kept in eval. Three seeds land near 94% test accuracy.</p>
    </div>
  </section>

  <footer>Built from the JSON files so it opens directly in a browser. The model was selected by the highest validation accuracy.</footer>
</div>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
const DATA = JSON.parse(document.getElementById("payload").textContent);
const runs = DATA.report.runs;
const selectedPath = DATA.report.selected;

const LABELS = {
  cnn_aligned: "CNN, aligned eyes",
  cnn_square: "CNN, square crop",
  densenet121: "DenseNet121",
  efficientnet_b0: "EfficientNet-B0",
  mobilenet: "MobileNetV2",
  resnet18: "ResNet18"
};

function pct(x) { return (x * 100).toFixed(1) + "%"; }
function pct2(x) { return (x * 100).toFixed(2) + "%"; }
function labelOf(r) { return LABELS[r.name] || r.name; }
function isSelected(r) { return r.run === selectedPath; }

function bar(v) {
  const w = Math.max(0, Math.min(100, ((v - 0.88) / 0.12) * 100));
  return `<div class="bar"><i style="width:${w.toFixed(1)}%"></i></div>`;
}

const meta = document.getElementById("meta");
meta.innerHTML = [
  ["Runs", runs.length],
  ["Selected model", "MobileNetV2 · seed 42"],
  ["Split", "2800 / 600 / 600"]
].map(([k, v]) => `<span class="pill">${k}: <b>${v}</b></span>`).join("");

const sel = runs.find(isSelected);
document.getElementById("hero").innerHTML = `
  <div>
    <div class="why">Video model</div>
    <h2>${labelOf(sel)} · seed ${sel.seed}</h2>
    <div class="why">Input ${sel.img_size}, ${sel.crop === "square" ? "square" : "aligned"} crop, threshold ${sel.val_choice.threshold.toFixed(2)}, epoch ${sel.best_epoch}. Test matrix: ${sel.confusion[0][0]} true no-smile, ${sel.confusion[0][1]} false smile, ${sel.confusion[1][0]} missed smile, ${sel.confusion[1][1]} true smile.</div>
  </div>
  <div class="stats">
    <div class="stat"><b>${pct(sel.val_choice.accuracy)}</b><span>Validation accuracy</span></div>
    <div class="stat"><b>${pct(sel.test_locked.accuracy)}</b><span>Test accuracy</span></div>
    <div class="stat"><b>${pct(sel.test_locked.f1)}</b><span>Smile F1</span></div>
  </div>`;

const seeds = DATA.report.seeds.find(s => s.name === "mobilenet");
document.getElementById("seed-note").textContent =
  `Mean test accuracy ${pct2(seeds.test_acc_mean)}, standard deviation ${pct2(seeds.test_acc_std)}, over ${seeds.n_seeds} training runs.`;
document.getElementById("seeds").innerHTML = runs
  .filter(r => r.name === "mobilenet")
  .sort((a, b) => a.seed - b.seed)
  .map(r => `<div class="seed ${isSelected(r) ? "selected" : ""}" style="${isSelected(r) ? "border-color:#d7b56a;background:#fbf3df" : ""}">
      <div class="sub">seed ${r.seed}${isSelected(r) ? " · selected" : ""}</div>
      <b>${pct(r.test_locked.accuracy)}</b>
      <div>Test · F1 ${pct(r.test_locked.f1)}</div>
      <div class="sub">Validation ${pct(r.val_choice.accuracy)} · threshold ${r.val_choice.threshold.toFixed(2)}</div>
    </div>`).join("");

let only42 = false;
let sortKey = "val";
let sortDir = -1;
const tbody = document.querySelector("#table tbody");

function visible() {
  return runs.filter(r => !only42 || r.seed === 42);
}

function value(r, k) {
  if (k === "label") return labelOf(r) + " " + r.seed;
  if (k === "val") return r.val_choice.accuracy;
  if (k === "test") return r.test_locked.accuracy;
  if (k === "f1") return r.test_locked.f1;
  if (k === "e2e") return r.end_to_end;
  if (k === "thr") return r.val_choice.threshold;
  return r.best_epoch;
}

function renderTable() {
  const rows = visible().slice().sort((a, b) => {
    const va = value(a, sortKey), vb = value(b, sortKey);
    if (va < vb) return -sortDir;
    if (va > vb) return sortDir;
    return 0;
  });
  const best = {};
  ["val", "test", "f1", "e2e"].forEach(k => {
    best[k] = Math.max(...rows.map(r => value(r, k)));
  });
  tbody.innerHTML = rows.map(r => {
    const mark = (k, text) => `<span class="num ${value(r, k) === best[k] ? "best" : ""}">${text}</span>`;
    return `<tr class="clickable ${isSelected(r) ? "selected" : ""}" data-run="${r.run}">
      <td><span class="name">${labelOf(r)}</span><span class="sub">seed ${r.seed} · ${r.img_size}px · ${r.crop === "square" ? "square" : "aligned"} · ${r.detected}/${r.test_images} faces</span></td>
      <td>${mark("val", pct(r.val_choice.accuracy))}${bar(r.val_choice.accuracy)}</td>
      <td>${mark("test", pct(r.test_locked.accuracy))}${bar(r.test_locked.accuracy)}</td>
      <td>${mark("f1", pct(r.test_locked.f1))}</td>
      <td>${mark("e2e", pct(r.end_to_end))}<span class="sub">${r.missed ? r.missed + (r.missed === 1 ? " face missed" : " faces missed") : "no missed faces"}</span></td>
      <td class="num">${r.test_locked.threshold.toFixed(2)}</td>
      <td class="num">${r.best_epoch}<span class="sub">val loss ${r.val_loss.toFixed(3)}</span></td>
    </tr>`;
  }).join("");
  tbody.querySelectorAll("tr").forEach(tr => {
    tr.addEventListener("click", () => showDetail(tr.dataset.run));
  });
  document.querySelectorAll("#table th").forEach(th => {
    const arrow = th.dataset.k === sortKey ? (sortDir < 0 ? " ↓" : " ↑") : "";
    th.textContent = th.dataset.base + arrow;
  });
}

document.querySelectorAll("#table th").forEach(th => {
  th.dataset.base = th.textContent;
  th.addEventListener("click", () => {
    if (sortKey === th.dataset.k) sortDir *= -1;
    else { sortKey = th.dataset.k; sortDir = th.dataset.k === "label" ? 1 : -1; }
    renderTable();
  });
});

document.getElementById("all-btn").onclick = () => {
  only42 = false;
  document.getElementById("all-btn").classList.add("on");
  document.getElementById("s42-btn").classList.remove("on");
  renderTable();
};
document.getElementById("s42-btn").onclick = () => {
  only42 = true;
  document.getElementById("s42-btn").classList.add("on");
  document.getElementById("all-btn").classList.remove("on");
  renderTable();
};

function showDetail(runId) {
  const r = runs.find(x => x.run === runId);
  document.getElementById("detail-title").textContent = `${labelOf(r)} · seed ${r.seed}`;
  const c = r.confusion;
  const n = c[0][0] + c[0][1] + c[1][0] + c[1][1];
  document.getElementById("detail-cm").innerHTML = `
    <h4>Test confusion matrix</h4>
    <div class="note" style="margin:0">Locked threshold ${r.test_locked.threshold.toFixed(2)} · ${n} detected images. The same model at 0.5 scores ${pct(r["test_at_0.5"].accuracy)}.</div>
    <div class="cm">
      <div></div><div class="h">Predicted no-smile</div><div class="h">Predicted smile</div>
      <div class="lab">Actual no-smile</div>
      <div class="cell tn">${c[0][0]}<div class="sub">correct</div></div>
      <div class="cell fp">${c[0][1]}<div class="sub">false smile</div></div>
      <div class="lab">Actual smile</div>
      <div class="cell fn">${c[1][0]}<div class="sub">missed</div></div>
      <div class="cell tp">${c[1][1]}<div class="sub">correct</div></div>
    </div>`;
  const sweep = r.val_sweep.slice().sort((a, b) => a.threshold - b.threshold);
  const maxA = Math.max(...sweep.map(s => s.accuracy));
  document.getElementById("detail-sweep").innerHTML = `
    <h4>Validation threshold sweep</h4>
    <div class="note" style="margin:0">Chosen accuracy ${pct(r.val_choice.accuracy)} at threshold ${r.val_choice.threshold.toFixed(2)}, F1 ${pct(r.val_choice.f1)}. Accuracy is the criterion; F1 only breaks ties.</div>
    <div class="sweep">
      ${sweep.map(s => {
        const h = 18 + ((s.accuracy - 0.90) / 0.08) * 74;
        const on = Math.abs(s.threshold - r.val_choice.threshold) < 1e-6;
        return `<div class="tick ${on ? "on" : ""}"><div class="col"><b style="height:${h.toFixed(0)}px"></b></div>${s.threshold.toFixed(2)}<br>${pct(s.accuracy)}</div>`;
      }).join("")}
    </div>`;
  const bins = (title, obj) => {
    const order = ["0-15", "15-30", "30+"];
    return `<div><div class="name">${title}</div>` + order.map(k => {
      const b = obj[k];
      return `<div style="margin-top:8px"><span class="num">${pct(b.accuracy)}</span> <span class="sub" style="display:inline">${b.n} images · ${k}°</span>${bar(b.accuracy)}</div>`;
    }).join("") + `</div>`;
  };
  document.getElementById("detail-pose").innerHTML = `
    <h4>Accuracy by head pose</h4>
    <div class="two" style="margin-top:8px">${bins("Yaw", r.yaw_bins)}${bins("Pitch", r.pitch_bins)}</div>`;
  document.querySelectorAll("#table tr").forEach(tr => {
    tr.classList.toggle("selected", tr.dataset.run === runId);
  });
}

const al = DATA.report.alignment;
document.getElementById("align").innerHTML = `
  <div class="card panel"><h4>Threshold 0.5</h4>
    <div>Square <b class="num">${pct2(al["square_acc_0.5"])}</b></div>
    <div>Aligned eyes <b class="num">${pct2(al["aligned_acc_0.5"])}</b></div>
    <div class="sub">${al.n_intersection} shared images</div></div>
  <div class="card panel"><h4>Each model’s locked threshold</h4>
    <div>Square <b class="num">${pct2(al.square_acc_at_locked)}</b></div>
    <div>Aligned eyes <b class="num">${pct2(al.aligned_acc_at_locked)}</b></div>
    <div class="sub">This also changes the threshold. The fair comparison is the 0.5 column.</div></div>`;

const leg = DATA.legacy;
document.getElementById("legacy-note").textContent = DATA.report.legacy_split_note + " " + leg.split + `, threshold ${leg.threshold}, ${leg.n_test} images.`;
document.getElementById("legacy").innerHTML = `
  <thead><tr><th>Model</th><th>Accuracy</th><th>Smile F1</th><th>No-smile F1</th></tr></thead>
  <tbody>
    <tr><td>CNN</td><td class="num">${pct(leg.cnn.accuracy)}</td><td class="num">${pct(leg.cnn.f1_smile)}</td><td class="num">${pct(leg.cnn.f1_no_smile)}</td></tr>
    <tr><td>MobileNetV2</td><td class="num">${pct(leg.mobilenet_v2.accuracy)}</td><td class="num">${pct(leg.mobilenet_v2.f1_smile)}</td><td class="num">${pct(leg.mobilenet_v2.f1_no_smile)}</td></tr>
  </tbody>`;

renderTable();
showDetail(selectedPath);
</script>
</body>
</html>
"""

html = html.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"))
out = ROOT / "output" / "comparison.html"
out.write_text(html, encoding="utf-8")
print(out, out.stat().st_size)
