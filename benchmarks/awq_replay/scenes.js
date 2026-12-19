// The camera and particles are illustrations. Only recorded values enter labels.
function background(t, tone, hot = 1, roll = -0.29, speed = 1) {
  box(0, 0, W, H, "#07090d");
  light(1440, 529, 1010, 782, tone, 0.23 * hot);
  light(1001, 721, 930, 380, tone, 0.1 * hot);
  layer(() => {
    c.translate(1020, 540);
    c.rotate(roll);
    c.translate(-1020, -540);
    for (let n = 0; n < 64; n++) {
      const thick = n % 16 === 0,
        y = 10 + rnd(n + 140) * 1160;
      const x = ((rnd(n + 4) * 2420 + t * speed * (92 + rnd(n + 5) * 410)) % 3060) - 650;
      const len = 30 + rnd(n) * 510;
      c.globalAlpha = (0.06 + rnd(n + 29) * 0.41) * hot;
      box(x, y, len, thick ? 3 : 1, grad(x, y, x + len, y, tone + "00", tone + "70", tone));
      if (thick) light(x + len, y, 176, 5, tone, 0.65);
    }
    for (let i = 0; i < 200; i++) {
      const x = ((rnd(i + 4) * 2930 + t * speed * (15 + rnd(i + 5) * 80)) % 2640) - 270;
      const y = rnd(i + 100) * 1510 - 225;
      c.globalAlpha = 0.16 + 0.37 * rnd(i + 8);
      disk(x, y, 0.5 + 1.65 * rnd(i + 73), i % 5 ? tone : white);
    }
  });
  layer(() => {
    c.globalAlpha = 0.33;
    box(0, 0, W, H, rough);
  });
}
function shade(x = 1010) {
  box(0, 0, W, H, grad(0, 0, x, 0, "#06080afa", "#07090ce7", "#07090cc0", "#07090c00"));
}
function trim(z, tone) {
  const edge = "#080b0e";
  box(0, 0, W, 180, grad(0, 0, 0, 180, edge + "f7", edge + "77", edge + "00"));
  box(0, 902, W, 178, grad(0, 902, 0, 1080, edge + "00", edge + "d9", edge + "ff"));
  emblem(84, 59, 45, tone);
  text("KUDA", 153, 101, 52, white, bold, 950, -1.2, 190);
  box(356, 65, 2, 36, "#ffffff40");
  eye("TITAN V   /   12 GB", 390, 93, "#dee2dd", 26, 458);
  const tag = z.full ? tr("1× REPLAY", "1× 原速回放") : tr("HIGHLIGHTS", "变速回放");
  disk(1160, 82, 6.5, tone);
  eye(tag, 1183, 92, white, 24, 224);
  eye(tr("SOURCE", "原始时间"), 1450, 92, dim, 24, 142);
  eye(clock(z.source, 2), 1834, 98, tone, 39, 258, "right");
  const duration = z.full ? 60 : 24,
    ratio = z.time / duration;
  box(85, 962, 1749, 2, "#ffffff42");
  box(85, 961, 1749 * ratio, 4, tone);
  for (const mark of marks.slice(1)) {
    const loc = mark[z.full ? 3 : 2] / duration;
    box(85 + 1749 * loc, 958, 2, 11, loc <= ratio ? tone : "#818887");
  }
  if (ratio > 0 && ratio < 1) light(85 + 1749 * ratio, 963, 97, 12, tone, 0.8);
  eye(run.model, 86, 1023, "#d8dedc", 27, 630);
  eye("vLLM 0.19.1", 687, 1023, "#b3bdc0", 27, 290);
  const corner = z.result
    ? "github.com/warlockee/kuda"
    : z.source >= run.verified.received
      ? tr("SHA-256  /  5 OF 5 MATCH", "SHA-256  /  5 个文件全部匹配")
      : tr("CHECKING WEIGHTS", "正在校验模型文件");
  eye(corner, 1834, 1023, z.result ? green : "#d6deda", 26, 756, "right");
}
function label(str, x, y, tone, width = 780) {
  box(x, y - 24, 49, 6, tone);
  eye(str, x + 70, y - 11, tone, 28, width - 70);
}
function rail(x, y, bg, title, detail, w = 760) {
  box(x, y, 4, 99, bg);
  text(title, x + 28, y + 29, 27, "#a9b4b6", mono, 600, 1, w - 28);
  text(detail, x + 26, y + 93, 47, white, sans, 690, 0, w - 33);
}
function flash(z, tone) {
  // Short traveling edge, never a full-screen strobe.
  const p = z.age / 0.34;
  if (p >= 1 || z.shot === "intro") return;
  layer(() => {
    c.translate(mix(-160, 2440, cubic(p)), 0);
    c.transform(1, 0, -0.34, 1, 0, 0);
    box(-325, 0, 325, H, grad(-325, 0, 0, 0, tone + "00", tone + "0a", tone + "83"));
    box(0, 0, 8, H, tone);
  });
}
function check(x, y, r, col = green) {
  disk(x, y, r, col);
  stroke(
    [
      [x - r * 0.49, y + 0.03 * r],
      [x - 0.14 * r, y + 0.34 * r],
      [x + 0.5 * r, y - 0.36 * r],
    ],
    "#102309",
    0.17 * r,
  );
}
function scaleAt(x, y, k) {
  c.translate(x, y);
  c.scale(k, k);
  c.translate(-x, -y);
}
function intro(z) {
  const a = z.age,
    t = z.time,
    p = phase(a, 0, z.full ? 3.7 : 3);
  background(t, gold, 1.1, -0.35, 1.25);
  light(1260, 530, 820, 105, "#ffad42", 0.26);
  shade(1060);
  layer(() => {
    c.globalAlpha = 0.4;
    stroke(
      [
        [824, 913],
        [1758, 138],
        [1814, 138],
      ],
      gold + "77",
      1.4,
    );
    stroke(
      [
        [898, 913],
        [1818, 151],
      ],
      gold + "55",
      1.4,
    );
    crosshair(1736, 156, gold, 9);
  });
  const tilt = -0.285 + Math.sin(t * 1.28) * 0.049;
  gpu({
    x: 1364 + 39 * (1 - after(a, 0, 0.86)) + 25 * p,
    y: 524 + 8 * Math.cos(2 * t),
    t,
    roll: tilt,
    pitch: -0.63 + 0.2 * p,
    yaw: 0.43 - 0.23 * p,
    size: 0.85 + 0.055 * p,
    spin: 1.1,
    sweep: (0.04 + p * 1.22) % 1.3,
    rim: gold,
  });
  const pull = 1 - after(a, 0, 0.6);
  layer(() => {
    c.translate(-24 * pull, 0);
    label("NVIDIA  /  VOLTA  /  sm_70", 90, 322, gold);
    headline("TITAN V", 82, 562, 253, 698, grad(90, 343, 95, 577, "#fffef7", "#ffedbd", "#eab85b"));
    text(tr("Can it run 7B AWQ?", "能跑 7B AWQ 吗？"), 86, 685, 71, white, bold, 900, -2, 702);
    eye(tr("One card. One checkpoint.", "同一张卡   /   同一份权重"), 91, 767, "#c8c9c7", 32, 675);
  });
}
function verification(z) {
  const a = z.age,
    t = z.time;
  const test = z.shot === "compat";
  background(t, gold, 0.79, -0.17, 0.45);
  gpu({
    x: test ? 1638 : 1506,
    y: test ? 644 : 467,
    size: test ? 1.91 : 1.37,
    roll: -0.12 - 0.04 * Math.sin(t),
    t,
    spin: 1.2,
    pitch: -0.63 + 0.17 * Math.sin(a * 0.63),
    yaw: 0.47,
    sweep: (a * 0.21) % 1.35,
  });
  shade(1390);
  if (test) {
    label(tr("DEFAULT vLLM  /  INITIALIZING", "默认 vLLM  /  正在初始化"), 87, 289, gold, 1000);
    headline("AWQ", 79, 549, 282, 756, white);
    rail(90, 652, gold, tr("DETECTED GPU", "当前显卡"), "TITAN V   ·   sm_70");
    eye(tr("No plugin enabled", "插件已禁用"), 91, 852, gold, 32);
  } else {
    label(tr("CHECKPOINT VERIFIED", "权重校验通过"), 88, 295, gold);
    headline(run.verified.files + " / 5", 80, 590, 310, 735, gold);
    rail(90, 669, gold, tr("SHA-256  /  MATCH", "SHA-256  /  全部匹配"), run.model, 916);
    eye(tr("Starting stock vLLM…", "启动默认 vLLM…"), 90, 861, white, 31);
  }
}
function refused(z) {
  const a = z.age,
    t = z.time,
    settle = 1 - after(a, 0, 0.34);
  background(t, red, 1.27, -0.21, 0.38);
  layer(() => {
    c.globalAlpha = 0.49;
    gpu({
      x: 1550 + 40 * settle,
      y: 590,
      size: 1.4,
      roll: -0.17,
      pitch: -0.3,
      yaw: 0.36,
      t,
      spin: 0.3,
      rim: red,
    });
  });
  shade(1270);
  box(830, 115, 1090, 820, grad(830, 0, 1920, 0, "#b2090000", "#ba140638", "#65070054"));
  for (let y = 154; y < 902; y += 7) box(949, y, 971, 2, "#09020035");
  layer(() => {
    c.translate(1431, 527);
    c.rotate(-0.09);
    const s = 1 + settle * 0.21 + 0.01 * Math.sin(a * 5);
    c.scale(s, s);
    light(0, 0, 427, 427, red, 0.36);
    for (const rot of [-1, 1]) {
      layer(() => {
        c.rotate((rot * Math.PI) / 4);
        box(-284, -40, 568, 80, "#230703");
        box(-273, -31, 546, 62, red);
        box(-273, -31, 546, 2, "#ffd1b9");
      });
    }
  });
  label(tr("DEFAULT vLLM   /   AWQ", "默认 vLLM   /   AWQ 量化"), 89, 288, red);
  layer(() => {
    c.translate(89, 560);
    c.scale(1 + 0.045 * settle, 1 + 0.09 * settle);
    headline(tr("REJECTED", "拒绝加载"), -7, 0, 234, 1040, red);
  });
  const actual = "sm_" + run.reject.sm,
    minimum = "sm_" + run.reject.minimum_sm;
  text(actual, 87, 724, 91, white, mono, 700, -3, 333);
  text("<", 422, 723, 94, red, mono, 700);
  text(minimum, 562, 724, 91, white, mono, 700, -3, 333);
  eye(tr("TITAN V", "当前显卡"), 92, 797, dim, 29);
  eye(tr("AWQ MINIMUM", "AWQ 最低要求"), 565, 797, dim, 29);
  if (z.full) eye(tr("KUDA process started", "KUDA 进程已启动"), 91, 888, white, 26);
}
function engage(z) {
  const a = z.age,
    t = z.time,
    p = phase(a, 0, z.full ? 6 : 2.5),
    slide = 1 - after(a, 0, 0.56);
  background(t, green, 1.15, -0.41, 2);
  light(1455, 643, 795, 118, green, 0.25);
  shade(1063);
  gpu({
    x: 1412 + slide * 464,
    y: 501 - 100 * slide + Math.sin(3 * p) * 16,
    size: 0.9 + 0.022 * p,
    t,
    roll: -0.46 + p * 0.25,
    pitch: -0.75 + p * 0.47,
    yaw: 0.38 - 0.16 * p,
    spin: 2.2,
    sweep: 1.32 * p,
    rim: green,
  });
  const path = z.shot === "paths";
  if (path) {
    label(tr("PLUGIN  /  INITIALIZING", "插件  /  正在初始化"), 89, 300, green);
    headline("AWQ", 82, 535, 248, 725, white);
    text(
      run.fa3 ? tr("Paged FA3 decode", "FA3 分页解码") : tr("Paged decode", "分页解码"),
      87,
      661,
      63,
      green,
      bold,
      900,
      -2,
      744,
    );
    eye(tr("Custom attention + projections", "自定义注意力和投影"), 90, 769, white, 28, 739);
  } else {
    layer(() => {
      c.translate(-88 * slide, 0);
      label(tr("PLUGIN ENABLED", "已启用插件"), 91, 297, green);
      headline("KUDA", 81, 575, 306, 716, green);
      text(
        tr("Same GPU. Same weights.", "同一张卡，同一份权重。"),
        89,
        688,
        55,
        white,
        bold,
        850,
        -1.1,
        706,
      );
      eye(
        run.fa3 ? "kuda_awq   +   FA3 decode" : "kuda_awq   +   paged decode",
        93,
        776,
        "#d9e0d8",
        32,
        690,
      );
    });
  }
}
function board(z) {
  const g = z.hardware,
    t = z.time;
  background(t, green, 0.8, -0.17, 1.65);
  layer(() => {
    c.globalAlpha = 0.39;
    gpu({
      x: 1278,
      y: 303,
      size: 1.46 + 0.04 * z.age,
      t,
      roll: -0.12,
      pitch: -0.48,
      yaw: 0.12,
      spin: 2.51,
      sweep: z.age * 0.46,
      rim: green,
    });
  });
  shade(1280);
  label(tr("BOARD SAMPLES   /   TITAN V", "实机采样   /   TITAN V"), 89, 274, green);
  const mem = g.mem.toLocaleString("en-US");
  const w = headline(mem, 78, 550, 264, 847, white);
  eye("MiB", 113 + w, 547, green, 59, 180);
  eye(tr("GPU MEMORY IN USE", "显存占用"), 91, 620, "#d7deda", 33);
  // Step plot. Keep actual sample times, even when the cut is accelerated.
  const x0 = 88,
    x1 = 1827,
    y = 879,
    span = run.ready.received - run.active.t + 1;
  const px = (s) => x0 + clamp((s - run.active.t + 1) / span) * (x1 - x0);
  const py = (s) => y - (184 * s) / 12288;
  box(0, 645, W, 297, grad(0, 645, 0, 900, "#050a0900", "#050a09ce", "#060a09"));
  for (let i = 0; i < 5; i++) box(x0, y - 46 * i, x1 - x0, 1, "#ccffcd33");
  for (let i = 0; i <= 28; i++) box(x0 + (i * (x1 - x0)) / 28, y - 184, 1, 184, "#ccffcd1d");
  const points = [[x0, y]];
  for (const s of data.telemetry) {
    if (s.t > z.source || s.t < run.active.t - 1) continue;
    points.push([px(s.t), points.at(-1)[1]], [px(s.t), py(s.mem)]);
  }
  const tip = [px(z.source), py(g.mem)];
  points.push(tip);
  poly([...points, [tip[0], y]], grad(0, y - 187, 0, y, "#b4ff4977", "#b4ff4906"));
  stroke(points, green, 5);
  light(...tip, 80, 80, green, 0.63);
  disk(...tip, 9, white);
  for (const [i, v] of [g.util + "%", g.watts.toFixed(1) + " W", g.temp + " °C"].entries()) {
    const x = 1155 + i * 230;
    box(x - 16, 526, 191, 112, "#060b0df2");
    eye([tr("GPU LOAD", "GPU 负载"), tr("POWER", "板卡功耗"), tr("TEMP", "温度")][i], x, 562, dim, 22, 150);
    text(v, x, 617, 40, white, mono, 660, -0.8, 159);
  }
}
function ready(z) {
  const t = z.time,
    p = z.age;
  background(t, green, 1.15, -0.24, 2.35);
  layer(() => {
    c.globalAlpha = 0.47;
    gpu({
      x: 1273,
      y: 543,
      size: 1.43 + 0.095 * p,
      t,
      roll: -0.29,
      pitch: -0.44,
      yaw: 0.31,
      spin: 2.5,
      sweep: 0.5 * p,
      rim: green,
    });
  });
  shade(1570);
  check(128, 286, 38);
  eye(tr("vLLM ENGINE", "vLLM 引擎"), 190, 299, white, 33);
  headline(tr("ONLINE", "加载成功"), 73, 655, 352, 1345, green);
  text("NVIDIA TITAN V", 89, 787, 58, white, bold, 900, -1, 747);
  if (z.source >= run.sample.received) {
    eye(tr("WARMUP   /   ", "预热   /   ") + run.sample.ids.length + " tokens", 92, 877, green, 31);
  }
}
function tokens(z) {
  const seq = run.sample.ids.map((k) => (k === 198 ? " " : String(k - 15))).join("");
  const trial = z.trials.at(-1);
  background(z.time, green, 0.53, -0.22, 1);
  label(tr("WARMUP OUTPUT   /   32 TOKENS", "预热输出   /   32 TOKENS"), 88, 262, green, 1150);
  text(seq, 84, 437, 86, white, mono, 700, -1, 1730);
  const keys = ["single", "staggered"];
  for (const [n, key] of keys.entries()) {
    const done = z.trials.filter((row) => row.case === key);
    const y = 556 + n * 124;
    eye(n ? tr("4 STAGGERED", "四路错峰") : tr("1 REQUEST", "单请求"), 91, y + 49, white, 32, 330);
    for (let i = 0; i < 7; i++) {
      const x = 441 + i * 196;
      box(x, y, 173, 67, i < done.length ? (i < 2 ? "#424c51" : green) : "#222d2c");
      const tag = i < 2 ? tr("WARM ", "预热 ") + (i + 1) : tr("RUN ", "实测 ") + (i - 1);
      eye(tag, x + 86, y + 44, i >= done.length ? "#87918e" : i < 2 ? white : "#132009", 25, 158, "center");
    }
  }
  if (trial)
    eye(tr("LAST TRIAL  /  ", "上次耗时   /   ") + trial.wall_ms.toFixed(2) + " ms", 90, 879, green, 37);
}
function wave(z) {
  // A decorative voice-like ribbon reacts only to changes in the captured text.
  const a = z.age,
    phrase = z.answer.text.length / run.output.text.length;
  const swell = 1 - 0.66 * phase(a, 2.8, 3.8);
  light(1480, 630, 1025, 570, green, 0.08);
  for (let j = 0; j < 27; j++) {
    const line = [];
    for (let i = 0; i <= 165; i++) {
      const p = i / 165,
        distance = p - 0.83;
      const s = p * 10 - a * 4 + j * 0.107;
      const y =
        876 +
        (62 * j) / 26 +
        30 * Math.sin(s * 0.8) +
        (105 + 110 * phrase) * swell * Math.sin(1.5 * s + j * 0.04) * Math.exp(-23 * distance * distance) +
        22 * Math.cos(p * 15 - a * 4 - j * 0.18);
      line.push([p * W, y]);
    }
    stroke(line, j % 8 === 0 ? "#c4ff6960" : "#abff6326", j % 8 === 0 ? 1.9 : 1);
  }
  for (let i = 0; i < 28; i++) {
    const p = (rnd(i) * 0.8 + a * (0.15 + 0.13 * rnd(i + 1))) % 1;
    const y = 887 + Math.sin(22 * p - a * 5 + i * 0.5) * 111 * rnd(i + 12);
    light(p * W, y, 30, 3, green, 0.36);
  }
  box(0, 512, W, 446, grad(0, 512, 0, 955, "#07090d00", "#07090dd9", "#07090d66", "#07090d00"));
}
function lanes(z) {
  if (z.shot !== "four") return;
  for (let j = 0; j < 4; j++) {
    const segments = [];
    for (let i = 0; i <= 70; i++) {
      const p = i / 70;
      segments.push([1050 + 898 * p, 795 - 221 * p - 255 * p * p - j * (22 + 45 * p)]);
    }
    const line = grad(1050, 0, 1950, 0, "#bdff4d00", "#ceff7d70", "#a0ff3f1a");
    stroke(segments, line, 2);
    const k = Math.floor(((z.age * 0.58 + j * 0.217) % 1) * 71);
    const [x, y] = segments[k];
    light(x, y, 44, 13, green, 0.42);
    disk(x, y, 3.6, white);
    stroke(
      segments.slice(Math.max(0, k - 9), k + 1),
      grad(x - 110, y + 51, x, y, "#befe4500", "#e3ffacdc"),
      3,
    );
  }
}
function answer(z) {
  const t = z.time,
    a = z.age;
  background(t, green, 0.72, -0.37, 0.52);
  wave(z);
  const words = z.answer.text,
    complete = z.answer.finished;
  label(tr("MODEL OUTPUT   /   UNTIMED", "模型回答   /   不计入跑分"), 89, 257, green, 1350);
  text(run.question, 87, 346, 65, white, bold, 820, -1, 1690);
  const response = run.output.text;
  const line1 = response.slice(0, response.indexOf(" for "));
  const top = words.slice(0, line1.length);
  const bottom = words.slice(line1.length).trimStart();
  const typeLine = (line, ref, baseline) => {
    c.save();
    c.font = "900 129px " + bold;
    if ("letterSpacing" in c) c.letterSpacing = "-4px";
    const k = Math.min(1, 1732 / c.measureText(ref).width);
    c.translate(83, baseline);
    c.scale(k, 1);
    const width = text(line, 0, 0, 129, green, bold, 900, -4, 2800);
    c.restore();
    return width * k;
  };
  const a1 = typeLine(top, line1, 565);
  const a2 = typeLine(bottom, response.slice(line1.length).trimStart(), 722);
  if (!complete) {
    const bx = 98 + (bottom ? a2 : a1),
      by = bottom ? 723 : 566;
    box(bx, by - 106, 10, 113, white);
    light(bx, by - 58, 77, 184, green, 0.31);
  } else {
    check(112, 851, 22);
    eye(tr("ANSWER COMPLETE", "回答完成"), 153, 862, green, 32);
    if (zh) text("译文  GPU 能加快语言模型的计算。", 596, 865, 40, white, sans, 640, 0, 1111);
  }
}
function speed(z) {
  const n = z.shot === "four" ? 1 : 0,
    a = z.age;
  const result = z.result;
  const mode = n ? "staggered" : "single";
  const rate = result[mode].end_to_end_tps.toFixed(2);
  const single = result.single.end_to_end_tps.toFixed(2);
  const shape = n
    ? tr("4 STAGGERED REQUESTS   /   TOTAL", "4 个错峰请求   /   总吞吐")
    : tr("SINGLE REQUEST", "单请求吞吐");
  const stage = after(a, 0, 0.47);
  background(z.time, green, 1.2, -0.37, n ? 2.04 : 1.35);
  layer(() => {
    c.globalAlpha = 0.93;
    const t = z.time;
    gpu({
      x: n ? 1590 + 125 * (1 - stage) : 594 + 54 * a,
      y: n ? 509 + 34 * Math.sin(t) : 683 - 24 * a,
      size: n ? 1.14 + 0.033 * a : 2.74 - 0.115 * a,
      t,
      roll: n ? -0.48 + 0.039 * a : -0.1 - 0.15 * a,
      pitch: n ? -0.58 + 0.18 * Math.cos(0.72 * a) : -0.12 - 0.096 * a,
      yaw: n ? 0.52 : 0.25,
      spin: 1.5,
      sweep: (a / 3) % 1.4,
      rim: green,
    });
  });
  shade(n ? 1640 : 1567);
  lanes(z);
  label(shape, 90, 265, green, 1251);
  const x = 75,
    y = 631;
  layer(() => {
    c.translate(-28 * (1 - stage), 0);
    scaleAt(460, 496, 1 + 0.069 * (1 - stage));
    const w = headline(rate, x, y, 396, 1072, grad(90, 290, 102, 673, "#f7ffc6", "#bfff52", "#99ec21"));
    text("tok/s", x + w + 26, y - 9, 67, white, bold, 850, -2, 216);
  });
  const total = n ? 78 : 32;
  eye(total + " tokens   /   " + result[mode].wall_ms.toFixed(2) + " ms", 90, 727, white, 39, 992);
  eye(
    tr("5-run median   ·   Includes prefill", "5 次实测中位数   ·   含预填充"),
    92,
    796,
    "#bbc4c2",
    31,
    1040,
  );
  if (n) {
    box(86, 841, 945, 77, "#bfff5115");
    box(86, 841, 5, 77, green);
    text(tr("Single request", "单请求"), 111, 892, 34, white, sans, 660, 0, 322);
    text(single + " tok/s", 458, 895, 44, green, mono, 700, 0, 514);
    const x0 = 1226;
    box(x0 - 18, 814, 628, 108, "#0c120df5");
    check(x0 + 26, 868, 26);
    text(tr("RUN VERIFIED", "运行验证通过"), x0 + 76, 882, 42, white, bold, 900, -1, 489);
  } else {
    const trace = first("traces");
    const path = trace ? [...trace.attention, ...trace.projections].join("   /   ") : "KUDA   /   AWQ";
    eye(path, 90, 887, green, 29, 1178);
  }
}
const scenes = {
  intro,
  weights: verification,
  compat: verification,
  refused,
  switch: engage,
  paths: engage,
  board,
  online: ready,
  tokens,
  answer,
  single: speed,
  four: speed,
};
function picture(z, cn) {
  zh = cn;
  const tone = z.shot === "refused" ? red : ["intro", "compat", "weights"].includes(z.shot) ? gold : green;
  layer(() => {
    scenes[z.shot](z);
    flash(z, tone);
    trim(z, tone);
  });
}
