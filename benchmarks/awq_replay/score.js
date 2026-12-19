// Original 120 BPM score. The recording contains no microphone or system audio.
// Offline synthesis keeps every transient aligned after pause, scrub or restart.
const sampleRate = 44100;
function soundtrack(cues) {
  const count = 24 * sampleRate;
  const left = new Float32Array(count),
    right = new Float32Array(count);
  const tau = Math.PI * 2,
    sine = Math.sin;
  let seed = 195712;
  const noise = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2147483648 - 1;
  };
  function voice(start, len, amp, pan, fn) {
    const from = Math.round(start * sampleRate),
      frames = Math.min(count - from, Math.round(len * sampleRate));
    const L = amp * Math.sqrt((1 - pan) * 0.5),
      R = amp * Math.sqrt((1 + pan) * 0.5);
    for (let n = 0; n < frames; n++) {
      const x = fn(n / sampleRate, n / frames) * Math.min(1, n / 74, (frames - n - 1) / 385);
      left[n + from] += x * L;
      right[n + from] += x * R;
    }
  }
  const hz = (note) => 440 * 2 ** ((note - 69) / 12);
  function key(at, note, len, amp, pan = 0, soft = false) {
    const w = tau * hz(note);
    voice(at, len, amp, pan, (t, p) => {
      const a = t * w,
        env = Math.min(1, t / (soft ? 0.11 : 0.007)) * (1 - p) ** (soft ? 1.25 : 2.6);
      return (
        env *
        (sine(a + 0.17 * sine(a * 2.01)) +
          0.23 * sine(a * 2.006) +
          0.1 * sine(a * 3.001) +
          0.13 * sine(a * 5.01) * Math.exp(-18 * t))
      );
    });
  }
  function pad(at, len, notes, amp = 0.099) {
    notes.forEach((note, j) => {
      const f = tau * hz(note);
      for (const detune of [-1, 1]) {
        voice(at, len, amp, detune * 0.5, (t, p) => {
          const a = t * (f + detune * (1.3 + 0.41 * j));
          const env = Math.min(1, t * 6) * (1 - p ** 3);
          return (sine(a) + 0.38 * sine(2 * a) + 0.17 * sine(3 * a) + 0.084 * sine(4 * a)) * env;
        });
      }
    });
  }
  function low(at, note, len, amp = 0.37) {
    voice(at, len, amp, 0, (t, p) => {
      const a = tau * (hz(note) * t + 0.29 * (1 - Math.exp(-43 * t)));
      return (sine(a) + 0.32 * sine(a * 2) + 0.18 * sine(a * 3)) * Math.min(1, 22 * t) * (1 - p * p);
    });
  }
  function wash(at, len, vol, pan = 0, rise = false) {
    let lo = 0,
      hi = 0;
    voice(at, len, vol, pan, (t, p) => {
      const u = rise ? p : 1 - p;
      const r = noise();
      lo += 0.036 * (r - lo);
      hi += (0.04 + 0.41 * u) * (r - hi);
      return (hi - lo) * u ** 1.4;
    });
  }
  function rush(end, len, vol = 0.32) {
    wash(end - len, len, vol, -0.56, true);
    wash(end - len, len, vol, 0.56, true);
    voice(end - len, len, 0.066, 0, (t, p) => sine(tau * (90 * t + 190 * t * p ** 3)) * p ** 3);
  }
  function drum(at, amp = 0.68) {
    voice(
      at,
      0.47,
      amp,
      0,
      (t) =>
        sine(tau * (47 * t + 3.7 * (1 - Math.exp(-42 * t)))) * Math.exp(-9 * t) +
        noise() * 0.14 * Math.exp(-230 * t),
    );
  }
  function snap(at, amp = 0.5) {
    wash(at, 0.166, amp, -0.18);
    wash(at + 0.008, 0.201, amp * 0.61, 0.35);
    voice(
      at,
      0.14,
      0.18,
      0,
      (t) => sine(tau * (158 * t + 1.34 * (1 - Math.exp(-85 * t)))) * Math.exp(-28 * t),
    );
  }
  function impact(at, note = 30) {
    drum(at, 0.79);
    low(at + 0.082, note, 1.42, 0.49);
    wash(at, 0.88, 0.42, -0.64);
    wash(at + 0.026, 0.76, 0.33, 0.76);
    key(at, note + 24, 1.3, 0.235);
  }
  // Bronze opening. A two-note warning interrupts the first downbeat.
  impact(0);
  pad(0.03, 3.04, [42, 49, 57], 0.089);
  [73, 80, 85].forEach((n, i) => key(0.27 + i * 0.24, n, 1.92, 0.14 - i * 0.02, (i - 1) * 0.48));
  drum(1.5, 0.51);
  drum(2, 0.61);
  drum(2.49, 0.58);
  rush(2.98, 1.18, 0.29);
  impact(3, 28);
  for (const at of [3.03, 3.27]) {
    voice(at, 0.172, 0.2, 0, (t, p) => {
      const a = tau * (205 * t - 25 * t * p);
      return (sine(a) + 0.23 * sine(a * 3) + 0.27 * sine(a * 1.4142)) * (1 - p ** 6);
    });
  }
  wash(3.51, 0.36, 0.29);
  for (let i = 0; i < 4; i++) wash(4.22 + i * 0.135, 0.048, 0.16, i % 2 ? -0.57 : 0.57);
  rush(5.49, 0.85, 0.34);
  // Activation, drive and the card coming online.
  for (const [start, end, root, notes] of [
    [5.5, 8, 30, [42, 49, 57, 61]],
    [8, 10.5, 26, [45, 50, 54, 61]],
    [10.5, 12, 33, [45, 52, 56, 61]],
    [16, 19, 30, [42, 49, 57, 61]],
    [19, 21, 26, [45, 50, 54, 61]],
    [21, 22.5, 28, [44, 47, 52, 59]],
  ]) {
    impact(start, root);
    pad(start, end - start + 0.38, notes, 0.067);
    for (let n = 0; start + (n + 0.5) * 0.25 < end; n++) {
      const at = start + n * 0.25;
      if (n > 0 && n % 2 === 0) {
        if (n % 4 === 2) snap(at, 0.39);
        else drum(at, 0.56);
        low(at + 0.064, root + (n % 8 === 6 ? 12 : 0), 0.352, 0.32);
      }
      if (n % 2) wash(at, 0.108, 0.18, 0.34);
      key(at + 0.007, notes[(n * 3) % 4] + (n % 4 < 2 ? 12 : 24), 0.4, 0.128, n % 2 ? 0.44 : -0.36);
    }
    for (const [idx, d] of [0, 0.125, 0.25, 0.375].entries())
      wash(end - 0.5 + d, 0.039, 0.13 + 0.03 * idx, idx % 2 ? 0.49 : -0.47);
  }
  rush(7.96, 0.58, 0.18);
  rush(10.47, 0.69, 0.22);
  // Let the real answer fragments set the rhythm before the score returns.
  pad(11.95, 4.1, [49, 56, 61, 64], 0.055);
  for (const [i, at] of cues.entries()) {
    key(at, [73, 76, 80, 85, 83, 80, 76, 78, 80, 85][i % 10], 0.43, 0.12, Math.sin(i * 2) * 0.45);
    wash(at, 0.037, 0.21);
  }
  rush(15.985, 1.46, 0.38);
  for (let i = 0; i < 7; i++) drum(15.12 + 0.125 * i, 0.11 + 0.035 * i);
  for (const [i, note] of [78, 80, 81, 85, 81, 80].entries())
    key(16 + i * 0.5, note, 1.36, 0.151, Math.sin(i) * 0.55);
  rush(18.995, 0.84, 0.25);
  key(19, 85, 2.36, 0.18, -0.24);
  key(20, 81, 1.49, 0.19, 0.26);
  key(21, 83, 1.36, 0.16, 0.21);
  impact(22.5);
  pad(22.5, 1.5, [42, 49, 54, 61], 0.085);
  for (const [i, n] of [73, 80, 85].entries()) key(22.47 + i * 0.125, n, 1.2, 0.185, (i - 1) * 0.34);
  // Cross-channel reflections, gentle saturation, and clean fades.
  let peak = 0;
  for (let i = 0; i < count; i++) {
    const fade = Math.min(1, (count - i - 1) / 16538, i / 182);
    const l = left[i] + (i > 8270 ? 0.143 * right[i - 8270] : 0);
    const r = right[i] + (i > 11271 ? 0.131 * left[i - 11271] : 0);
    left[i] = fade * Math.tanh(1.27 * l);
    right[i] = fade * Math.tanh(1.27 * r);
    peak = Math.max(peak, Math.abs(left[i]), Math.abs(right[i]));
  }
  const gain = 0.84 / Math.max(0.3, peak);
  for (let i = 0; i < count; i++) {
    left[i] *= gain;
    right[i] *= gain;
  }
  return [left, right];
}
