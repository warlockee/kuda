// The edit maps screen time to host receipt times from the checked recording.
// Scene changes, chart samples, text fragments and results share this one clock.
const first = (name) => data.events.find((e) => e.event === name);
const answerEvents = data.events.filter((e) => e.event === "answer");
const run = {
  fa3: !!first("traces"),
  model: first("verify").model,
  verified: first("verified"),
  reject: first("refused"),
  start: data.events.find((e) => e.event === "start" && e.backend === "kuda"),
  active: data.telemetry.find((s) => s.mem > 0),
  ready: first("loaded"),
  sample: first("sample"),
  question: answerEvents[0].question,
  output: answerEvents.at(-1),
  result: first("verified_run"),
};
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const mix = (a, b, p) => a + (b - a) * p;
const phase = (x, lo, hi) => clamp((x - lo) / (hi - lo));
const cubic = (x) => 1 - (1 - clamp(x)) ** 3;
const smooth = (x) => clamp(x) ** 2 * (3 - 2 * clamp(x));
const after = (t, a, d) => cubic((t - a) / d);
const lastAt = (rows, t, key) => {
  for (let i = rows.length - 1; i >= 0; --i) if (rows[i][key] <= t) return rows[i];
};
const knots = [
  [0, 0],
  [1.1, run.verified.received],
  [3, run.reject.received],
  [5.5, run.start.received],
  [8, run.active.t],
  [10.5, run.ready.received],
  [11, run.sample.received],
  [12, answerEvents[0].received],
  [15, run.output.received],
  [16, run.result.received],
  [19, run.result.received + 2],
  [24, 60],
];
function mapTime(time, from = 0) {
  const to = 1 - from;
  for (let n = 1; n < knots.length; n++) {
    const a = knots[n - 1],
      b = knots[n];
    if (time < b[from]) return mix(a[to], b[to], phase(time, a[from], b[from]));
  }
  return knots.at(-1)[to];
}
const marks = [
  ["TITAN V", "TITAN V", 0, 0],
  ["Rejected", "加载失败", 3.45, run.reject.received + 0.45],
  ["KUDA", "启用 KUDA", 6.18, run.reject.received + 4.6],
  ["GPU", "显卡负载", 9, run.active.t + 1.2],
  ["Output", "模型回答", 14.89, run.output.received + 0.1],
  ["Single", "单请求", 17.25, run.result.received + 1],
  ["4 requests", "四路合计", 22, 59.6],
];
function snapshot(seconds, full) {
  const time = clamp(seconds, 0, full ? 60 : 24);
  const source = full ? time : mapTime(time);
  const brief = full ? mapTime(source, 1) : time;
  const hardware = lastAt(data.telemetry, source, "t");
  const answer = lastAt(answerEvents, source, "received");
  const trials = data.events.filter((e) => e.event === "trial" && e.received <= source);
  const result = source >= run.result.received ? run.result : null;
  const event = lastAt(data.events, source, "received");
  let shot, begin;
  // Refusal and the second process start are only 1 ms apart. Keep the
  // refusal on screen in real time, with the new process shown in the log.
  const timeline = full
    ? [
        [0, "intro"],
        [run.verified.received, "weights"],
        [run.reject.received - 7.5, "compat"],
        [run.reject.received, "refused"],
        [run.reject.received + 4, "switch"],
        [run.active.t - 5.5, "paths"],
        [run.active.t, "board"],
        [run.ready.received, "online"],
        [run.sample.received, "tokens"],
        [answerEvents[0].received, "answer"],
        [run.result.received, "single"],
        [run.result.received + 2, "four"],
      ]
    : [
        [0, "intro"],
        [3, "refused"],
        [5.5, "switch"],
        [8, "board"],
        [10.5, "online"],
        [12, "answer"],
        [16, "single"],
        [19, "four"],
      ];
  for (const [t, key] of timeline)
    if (time >= t) {
      shot = key;
      begin = t;
    }
  return { time, source, brief, full, hardware, answer, trials, result, event, shot, age: time - begin };
}
function clock(seconds, precision = 0) {
  const t = Math.floor(seconds * 10 ** precision + 1e-7);
  const m = Math.floor(t / 10 ** precision / 60);
  const s = (t / 10 ** precision) % 60;
  return (
    String(m).padStart(2, "0") + ":" + s.toFixed(precision).padStart(precision ? 3 + precision : 2, "0")
  );
}
