const el = (id) => document.getElementById(id);
const locale =
  new URLSearchParams(location.search).get("lang") || location.hash.slice(1) || navigator.language;
let cn = /^zh/i.test(locale),
  full = false,
  tick = 0,
  playing = false,
  epoch = 0,
  raf = 0;
let soundOn = true,
  context,
  buffer,
  current,
  channels,
  generating = false;
const duration = () => (full ? 60 : 24);
const choose = (en, zh) => (cn ? zh : en);
const paths = {
  play: "M5 3v18l16-9z",
  pause: "M5 3h5v18H5zM14 3h5v18h-5z",
  again: "M4 5V1L0 7l4 5V8a8 8 0 1 1 0 8l-2 1.5A10.5 10.5 0 1 0 4 5z",
  muted: "M2 9v6h5l6 5V4L7 9z M16 8l7 7m-7 0 7-7",
  speaker: "M2 9v6h5l6 5V4L7 9z M16 8q4 4 0 8m3-11q7 7 0 14",
  expand: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
  shrink: "M9 3v6H3m12-6v6h6m-6 12v-6h6M9 21v-6H3",
};
function icon(id, name, label) {
  const e = el(id);
  const line = ["muted", "speaker", "expand", "shrink"].includes(name);
  e.innerHTML =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' +
    paths[name] +
    '" fill="' +
    (line ? "none" : "currentColor") +
    '" stroke="currentColor" stroke-width="' +
    (line ? "2" : "0") +
    '" stroke-linejoin="round" stroke-linecap="round"/></svg>';
  e.title = label;
  e.setAttribute("aria-label", label);
}
function controls() {
  const end = tick >= duration();
  icon(
    "play",
    playing ? "pause" : end ? "again" : "play",
    playing ? choose("Pause", "暂停") : end ? choose("Replay", "再看一次") : choose("Play", "播放"),
  );
  el("go").hidden = playing || tick > 0;
  el("goText").textContent = full
    ? choose("Play in real time", "原速播放")
    : choose("Play highlights", "播放精彩版");
  el("sound").disabled = full;
  icon(
    "sound",
    full || !soundOn ? "muted" : "speaker",
    full
      ? choose("Real-time replay is silent", "原速回放无配乐")
      : soundOn
        ? choose("Mute soundtrack", "关闭配乐")
        : choose("Enable soundtrack", "开启配乐"),
  );
  el("sound").setAttribute("aria-pressed", String(!full && soundOn));
  const big = document.fullscreenElement || el("panel").classList.contains("big");
  icon(
    "fullscreen",
    big ? "shrink" : "expand",
    big ? choose("Exit full screen", "退出全屏") : choose("Full screen", "全屏"),
  );
}
function chapters() {
  const shots = [
    "intro weights compat",
    "refused",
    "switch paths",
    "board online tokens",
    "answer",
    "single",
    "four",
  ];
  const list = marks.map((mark, i) => ({
    label: choose(mark[0], mark[1]),
    time: mark[full ? 3 : 2],
    shots: shots[i],
  }));
  if (full) {
    list[0].shots = "intro";
    list[3].shots = "board online";
    list.splice(4, 0, { label: choose("Sample", "预热输出"), time: run.sample.received, shots: "tokens" });
    list.splice(1, 0, {
      label: choose("Weights", "校验权重"),
      time: run.verified.received,
      shots: "weights compat",
    });
  }
  return list;
}
function describe() {
  const set = (id, en, zh) => (el(id).textContent = choose(en, zh));
  document.documentElement.lang = cn ? "zh-CN" : "en";
  document.title = choose("KUDA · TITAN V · AWQ replay", "KUDA · TITAN V · AWQ 运行回放");
  set("language", "简体中文", "English");
  set("heading", "TITAN V  /  KUDA", "TITAN V  /  KUDA");
  set("cut", "Highlights · 24 s", "精彩版 · 24 秒");
  set("real", "Real time · 60 s", "原速版 · 60 秒");
  el("cut").setAttribute("aria-pressed", String(!full));
  el("real").setAttribute("aria-pressed", String(full));
  el("time").max = duration();
  el("time").setAttribute("aria-label", choose("Elapsed seconds", "播放秒数"));
  el("jump").setAttribute("aria-label", choose("Chapters", "章节"));
  document.querySelector(".group").setAttribute("aria-label", choose("Replay mode", "回放模式"));
  el("jump").replaceChildren();
  chapters().forEach((mark) => {
    const t = mark.time,
      button = document.createElement("button");
    button.dataset.shots = mark.shots;
    button.type = "button";
    button.dataset.t = t;
    const ts = document.createElement("span");
    ts.textContent = clock(t);
    button.append(ts, mark.label);
    button.onclick = () => seek(t);
    el("jump").append(button);
  });
  if (full) {
    set(
      "modeNote",
      "Original 60-second clock. The animation replays recorded events and board samples. No inference runs here.",
      "按原始 60 秒时间轴回放事件和板卡采样。画面由记录重建，本机不执行推理。",
    );
  } else {
    set(
      "modeNote",
      "24-second edit with original music. Startup is compressed and the answer is slowed down. The top-right clock tracks the source recording.",
      "24 秒剪辑配有原创音乐。启动过程已压缩，出字已放慢。右上角始终显示原始记录时间。",
    );
  }
  set("more", "Check the numbers and read the transcript", "核对数据与问答原文");
  const m = run.reject,
    model = run.model;
  const conf = "sm_" + m.sm + " < sm_" + m.minimum_sm;
  set(
    "method",
    "Two processes ran in sequence on the same 12 GB TITAN V with the same five local files for " +
      model +
      ". Stock vLLM 0.19.1 refused this AWQ configuration (" +
      conf +
      "). KUDA enabled custom attention and AWQ projections in the same wheel. A rejected run has no throughput to compare.",
    "两个进程先后在同一张 12 GB TITAN V 上运行，" +
      model +
      " 的五个文件完全相同。默认 vLLM 0.19.1 的 AWQ 加载器拒绝了这套配置（" +
      conf +
      "）。第二个进程使用同一个 vLLM 安装包，启用 KUDA 注意力后端和 AWQ 投影。启动失败没有吞吐基线，不能计算相对提速。",
  );
  const table = el("rates");
  table.replaceChildren();
  const values = [
    [choose("Requests", "请求"), "Tokens", choose("Median", "中位耗时"), "tok/s"],
    ...["single", "staggered"].map((key, i) => {
      const row = run.result[key];
      return [
        i ? choose("4 staggered, total", "四路错峰合计") : choose("1 request", "单请求"),
        i ? 78 : 32,
        row.wall_ms.toFixed(3) + " ms",
        row.end_to_end_tps.toFixed(2),
      ];
    }),
  ];
  values.forEach((row, i) => {
    const line = table.insertRow();
    for (const value of row) {
      const cell = document.createElement(i ? "td" : "th");
      cell.textContent = value;
      line.append(cell);
    }
  });
  set(
    "limits",
    "Each case uses two warmups and the median elapsed time of five engine runs. Timing includes prefill and generation. It excludes model loading, tokenization, HTTP and the extra English answer. Four-request throughput is aggregate. Board samples include other GPU activity. This replay performs no inference.",
    "每组预热两次，取五次引擎实测的耗时中位数。计入预填充和生成，不计入加载、分词、HTTP 或额外英文问答。四路数据为请求合计。板卡读数包括整张显卡上的其他活动。回放不执行推理。",
  );
  const prefix = run.fa3
    ? choose(
        "The recorded path used KUDA paged FA3 decode, prefill and AWQ. Volta lacks Hopper WGMMA and TMA instructions. ",
        "记录确认使用了 KUDA 的分页 FA3 解码、预填充和 AWQ 投影。Volta 没有 Hopper 的 WGMMA 和 TMA 指令。",
      )
    : "";
  el("why").textContent =
    prefix +
    choose(
      "The source clock uses host receipt times. The graphics card is illustrated. Its fan animation, light trails and sound are artistic effects. Space toggles playback. Arrow keys seek two seconds.",
      "原始时间取自宿主收到事件的时间戳。显卡为绘制示意，风扇转速、光轨和声音是艺术效果。按空格播放或暂停，方向键快进或后退两秒。",
    );
  el("transcript").textContent = run.question + "   →   " + run.output.text;
  set("evidenceLink", "Inspect the original records on GitHub", "在 GitHub 查看原始记录");
  el("evidenceLink").href =
    "https://github.com/warlockee/kuda/tree/v0.3.0-alpha.1/benchmarks/results/" +
    (run.fa3 ? "awq-fa3" : "targets/qwen35/demo");
  controls();
}
function draw(at) {
  tick = clamp(at, 0, duration());
  const z = snapshot(tick, full);
  picture(z, cn);
  el("time").value = tick;
  el("time").setAttribute("aria-valuetext", clock(tick, 1) + " / " + clock(duration()));
  el("stamp").textContent = clock(tick) + " / " + clock(duration());
  const captions = {
    intro: choose("One TITAN V, one 7B checkpoint", "一张 TITAN V，一份 7B 权重"),
    weights: choose("Five files verified", "五个文件校验通过"),
    compat: choose("Stock vLLM starts", "默认 vLLM 正在启动"),
    refused: choose("Stock AWQ refused the TITAN V", "默认 AWQ 拒绝加载"),
    switch: choose("KUDA enabled on the same card", "同卡启用 KUDA"),
    paths: choose("Loading AWQ projections", "加载 AWQ 投影"),
    board: choose("Loading the model", "加载模型"),
    online: choose("Engine online", "引擎加载成功"),
    tokens: choose("Trials completed", "已完成测试") + " · " + z.trials.length + "/14",
    answer: z.answer ? run.question + "  " + z.answer.text : "",
  };
  const desc = z.result
    ? z.result.single.end_to_end_tps.toFixed(2) +
      choose(" single", " 单请求") +
      "   ·   " +
      z.result.staggered.end_to_end_tps.toFixed(2) +
      choose(" total tok/s", " 四路合计 tok/s")
    : captions[z.shot];
  el("readout").textContent = desc;
  canvas.setAttribute("aria-label", desc);
  const g = z.hardware;
  el("stats").textContent = g
    ? "GPU " + g.util + "%  ·  " + g.mem + " MiB  ·  " + g.watts.toFixed(1) + " W  ·  " + g.temp + " °C"
    : "";
  for (const button of el("jump").children) {
    const active = button.dataset.shots.split(" ").includes(z.shot);
    if (button.getAttribute("aria-current") !== String(active))
      button.setAttribute("aria-current", String(active));
  }
}
// If the viewer presses play immediately, keep the opening frame up while
// the score is synthesized. A slow or disabled worker never blocks playback.
let waitForMusic = 0;
function stopMusic() {
  if (current) {
    current.stop();
    current.disconnect();
    current = null;
  }
}
function startMusic() {
  stopMusic();
  if (!playing || !soundOn || full || !context || !channels || context.state !== "running") return;
  if (!buffer) {
    buffer = context.createBuffer(2, channels[0].length, sampleRate);
    channels.forEach((v, i) => buffer.copyToChannel(v, i));
    channels = [];
  }
  if (waitForMusic) {
    epoch = performance.now();
    waitForMusic = 0;
  }
  const offset = (performance.now() - epoch) / 1000;
  if (offset >= 24) return;
  current = context.createBufferSource();
  current.buffer = buffer;
  current.connect(context.destination);
  current.start(0, Math.max(0, offset));
}
function prepareMusic() {
  if (channels || generating || !window.Worker || !window.AudioContext) return;
  generating = true;
  const code =
    '"use strict";const sampleRate=' +
    sampleRate +
    ";" +
    soundtrack.toString() +
    ";onmessage=e=>{const parts=soundtrack(e.data);postMessage(parts,parts.map(p=>p.buffer));}";
  const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
  const worker = new Worker(url);
  const finish = () => {
    worker.terminate();
    URL.revokeObjectURL(url);
    generating = false;
  };
  worker.onmessage = (e) => {
    channels = e.data;
    finish();
    startMusic();
  };
  worker.onerror = () => {
    finish();
    soundOn = false;
    controls();
  };
  worker.postMessage(answerEvents.map((e) => mapTime(e.received, 1)));
}
function enableMusic() {
  if (!soundOn || full) return;
  if (!window.AudioContext || !window.Worker) {
    soundOn = false;
    controls();
    return;
  }
  try {
    prepareMusic();
    if (!context) context = new AudioContext();
    context
      .resume()
      .then(startMusic)
      .catch(() => {
        soundOn = false;
        controls();
      });
  } catch {
    soundOn = false;
    controls();
  }
}
function pause() {
  waitForMusic = 0;
  playing = false;
  cancelAnimationFrame(raf);
  stopMusic();
  controls();
}
function advance(now) {
  if (!playing) return;
  if (waitForMusic) {
    if (soundOn && now < waitForMusic) {
      raf = requestAnimationFrame(advance);
      return;
    }
    waitForMusic = 0;
    epoch = now;
  }
  const at = (now - epoch) / 1000;
  if (at - tick >= 1 / 60 - 0.001 || at >= duration()) draw(at);
  if (at >= duration()) pause();
  else raf = requestAnimationFrame(advance);
}
function toggle() {
  if (playing) {
    pause();
    return;
  }
  if (tick >= duration() - 0.0001) draw(0);
  epoch = performance.now() - 1000 * tick;
  playing = true;
  waitForMusic = !full && soundOn && tick === 0 ? performance.now() + 2500 : 0;
  controls();
  enableMusic();
  if (waitForMusic && !channels) {
    el("readout").textContent = choose("Preparing soundtrack…", "正在准备配乐…");
  }
  raf = requestAnimationFrame(advance);
}
function seek(t) {
  pause();
  draw(t);
  controls();
}
function mode(useFull) {
  if (full === useFull) return;
  pause();
  full = useFull;
  tick = 0;
  describe();
  draw(0);
}
el("cut").onclick = () => mode(false);
el("real").onclick = () => mode(true);
el("language").onclick = () => {
  cn = !cn;
  describe();
  draw(tick);
};
el("play").onclick = el("go").onclick = canvas.onclick = toggle;
el("sound").onclick = () => {
  soundOn = !soundOn;
  if (!soundOn) stopMusic();
  else if (playing) enableMusic();
  controls();
};
el("time").oninput = (e) => seek(+e.target.value);
el("fullscreen").onclick = async () => {
  const panel = el("panel");
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (panel.classList.contains("big") || !panel.requestFullscreen) panel.classList.toggle("big");
    else await panel.requestFullscreen();
  } catch {
    panel.classList.toggle("big");
  }
  controls();
};
document.addEventListener("fullscreenchange", controls);
document.addEventListener("visibilitychange", () => {
  if (document.hidden && playing) pause();
});
window.addEventListener("keydown", (e) => {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.code === "Escape") {
    el("panel").classList.remove("big");
    controls();
  }
  if (e.code === "Space" && !e.target.matches("button,summary")) {
    e.preventDefault();
    toggle();
  }
  if (["ArrowLeft", "ArrowRight"].includes(e.code)) {
    e.preventDefault();
    seek(tick + (e.code === "ArrowLeft" ? -2 : 2));
  }
});
describe();
draw(0);
if (window.Worker && window.AudioContext) {
  try {
    prepareMusic();
  } catch {
    soundOn = false;
    controls();
  }
} else {
  soundOn = false;
  controls();
}
