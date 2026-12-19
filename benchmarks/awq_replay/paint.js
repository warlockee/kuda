// Original orthographic drawing. The metal shroud, PCB, power sockets,
// fin stack and impeller occupy separate planes in the moving camera.
const canvas = document.getElementById("screen");
const c = canvas.getContext("2d", { alpha: false });
const W = 1920,
  H = 1080,
  TAU = 2 * Math.PI;
const white = "#f6f6ef",
  gold = "#ffca71",
  red = "#ff573f",
  green = "#bcff4a",
  dim = "#a6b1b4";
const sans = '"Segoe UI", "Microsoft YaHei", "Noto Sans CJK SC", system-ui, sans-serif';
const mono = '"Cascadia Mono", "SFMono-Regular", Consolas, monospace';
const condensed = 'Impact, Haettenschweiler, "Arial Narrow", "DejaVu Sans Condensed", sans-serif';
const bold = '"Arial Black", "Segoe UI", "Microsoft YaHei", system-ui, sans-serif';
let zh = false;
const tr = (en, cn) => (zh ? cn : en);
function layer(work) {
  c.save();
  work();
  c.restore();
}
function box(x, y, w, h, color) {
  c.fillStyle = color;
  c.fillRect(x, y, w, h);
}
function chain(points) {
  c.beginPath();
  c.moveTo(...points[0]);
  for (let i = 1; i < points.length; i++) c.lineTo(...points[i]);
}
function stroke(points, color, width = 1) {
  if (points.length < 2) return;
  chain(points);
  c.strokeStyle = color;
  c.lineWidth = width;
  c.stroke();
}
function poly(points, color, edge, width = 1) {
  chain(points);
  c.closePath();
  c.fillStyle = color;
  c.fill();
  if (edge) {
    c.strokeStyle = edge;
    c.lineWidth = width;
    c.stroke();
  }
}
function disk(x, y, r, fill, edge, width = 1) {
  c.beginPath();
  c.arc(x, y, r, 0, TAU);
  c.fillStyle = fill;
  c.fill();
  if (edge) {
    c.strokeStyle = edge;
    c.lineWidth = width;
    c.stroke();
  }
}
function stops(g, colors) {
  colors.forEach((color, i) => g.addColorStop(i / (colors.length - 1), color));
  return g;
}
const grad = (x, y, u, v, ...colors) => stops(c.createLinearGradient(x, y, u, v), colors);
function light(x, y, rx, ry, tone, alpha = 1) {
  if (alpha <= 0) return;
  layer(() => {
    c.translate(x, y);
    c.scale(rx, ry);
    c.globalAlpha *= alpha;
    box(-1, -1, 2, 2, stops(c.createRadialGradient(0, 0, 0, 0, 0, 1), [tone, tone + "52", tone + "00"]));
  });
}
function text(
  s,
  x,
  y,
  size,
  color = white,
  font = sans,
  weight = 700,
  spacing = 0,
  max = W,
  align = "left",
) {
  c.save();
  c.fillStyle = color;
  c.textAlign = align;
  c.textBaseline = "alphabetic";
  c.font = weight + " " + size + "px " + font;
  if ("letterSpacing" in c) c.letterSpacing = spacing + "px";
  const width = Math.min(max, c.measureText(s).width);
  c.fillText(s, x, y, max);
  c.restore();
  return width;
}
function eye(s, x, y, color = white, size = 27, max = 1640, align = "left") {
  text(s, x, y, size, color, mono, 600, 1.3, max, align);
}
function headline(s, x, y, size, max, color = white) {
  const cn = /[\u3400-\u9fff]/.test(s);
  return text(
    s,
    x,
    y,
    cn ? size * 0.85 : size,
    color,
    cn ? bold : condensed,
    cn ? 900 : 500,
    cn ? -size * 0.04 : -size * 0.008,
    max,
  );
}
function crosshair(x, y, tone = white, r = 7) {
  stroke(
    [
      [x - r, y],
      [x + r, y],
    ],
    tone,
    1.5,
  );
  stroke(
    [
      [x, y - r],
      [x, y + r],
    ],
    tone,
    1.5,
  );
}
function emblem(x, y, size, tone) {
  layer(() => {
    c.translate(x, y);
    c.scale(size / 60, size / 60);
    poly(
      [
        [0, 60],
        [14, 0],
        [30, 0],
        [16, 60],
      ],
      tone,
    );
    poly(
      [
        [26, 33],
        [53, 0],
        [73, 0],
        [44, 34],
        [60, 60],
        [40, 60],
      ],
      tone,
    );
  });
}
function rnd(n) {
  const v = Math.sin(n * 43.725 + 4.368) * 9862.214;
  return v - Math.floor(v);
}
const grain = document.createElement("canvas");
grain.width = grain.height = 192;
{
  const ctx = grain.getContext("2d");
  const noise = ctx.createImageData(192, 192);
  for (let n = 0; n < noise.data.length; n += 4) {
    const b = rnd(n) * 255;
    noise.data.set([b, b, b, 18], n);
  }
  ctx.putImageData(noise, 0, 0);
}
const rough = c.createPattern(grain, "repeat");
function screw(x, y, r = 6) {
  disk(x, y, r + 1, "#150e09", "#d3aa69", 1);
  disk(x, y, r * 0.82, grad(x, y - r, x, y + r, "#fff0cd", "#4a4035", "#bca17a"));
  poly(
    Array.from({ length: 6 }, (_, i) => [
      x + r * 0.5 * Math.cos((i * TAU) / 6),
      y + r * 0.5 * Math.sin((i * TAU) / 6),
    ]),
    "#151515",
  );
}
function blower(angle, shine) {
  const ring = (radius, colors) => disk(0, 0, radius, grad(-130, -140, 148, 142, ...colors));
  ring(179, ["#e0b870", "#ffeeaf", "#aa7b38", "#624625", "#e0b466"]);
  ring(174, ["#332814", "#060706", "#735227", "#281e0b", "#070704"]);
  ring(168, ["#b19561", "#19150e", "#47361d", "#e9b855", "#664e26"]);
  ring(163, ["#262620", "#080908", "#161411", "#26241e"]);
  disk(0, 0, 153, "#050607");
  layer(() => {
    c.rotate(angle);
    for (let i = 0; i < 66; i++) {
      const f = 0.5 + 0.5 * Math.cos((i * TAU) / 66 + angle * 2);
      c.rotate(TAU / 66);
      c.beginPath();
      c.moveTo(77, 0);
      c.quadraticCurveTo(110, -18, 145, -15);
      c.lineTo(148, -9);
      c.quadraticCurveTo(104, -13, 76, 11);
      c.closePath();
      c.fillStyle = grad(83, 2, 149, -10, "#090b0c", f > 0.5 ? "#313334" : "#202223", "#080a0b", "#393a39");
      c.fill();
      stroke(
        [
          [81, 4],
          [108, -9],
          [143, -13],
        ],
        "rgba(207,206,194," + (0.12 + 0.36 * f) + ")",
        1.15,
      );
    }
  });
  ring(87, ["#111214", "#605f59", "#07080b", "#44433d"]);
  ring(83, ["#4b4b45", "#131619", "#1e1f1d", "#08090b"]);
  disk(0, 0, 77, "#121415", "#444440");
  for (let i = 0; i < 20; i++) disk(0, 0, 74 - i * 2.72, "#14161800", i % 2 ? "#262725" : "#303231", 0.64);
  ring(59, ["#080907", "#838478", "#2e302d", "#000"]);
  const cap = c.createConicGradient(angle + 0.8, 0, 0);
  stops(cap, [
    "#262829",
    "#9f9f93",
    "#424341",
    "#222425",
    "#857e70",
    "#2c2b29",
    "#ada896",
    "#3a3832",
    "#262829",
  ]);
  disk(0, 0, 55, cap, "#181d1d", 1.6);
  for (let i = 0; i < 18; i++) disk(0, 0, 54 - i * 2.8, "#0000", "#0002", 0.75);
  light(-31, -39, 59, 43, "#fff4ca", shine * 0.2);
}
function metalFront(t, sweep, spin) {
  const outline = [
    [0, 25],
    [22, 0],
    [1040, 0],
    [1080, 33],
    [1080, 391],
    [1040, 424],
    [22, 424],
    [0, 400],
  ];
  poly(
    outline,
    grad(40, 0, 1040, 397, "#a0783d", "#f6d286", "#8e682d", "#f4d584", "#835a28"),
    "#c99c54",
    2,
  );
  // Anodized facets, including the recessed heatsink window.
  const pieces = [
    [
      [
        [0, 25],
        [22, 0],
        [305, 0],
        [251, 49],
        [64, 81],
      ],
      "#f3ce82",
      "#7d5525",
    ],
    [
      [
        [0, 25],
        [64, 81],
        [64, 332],
        [0, 400],
      ],
      "#d7aa54",
      "#886025",
    ],
    [
      [
        [0, 400],
        [64, 332],
        [251, 370],
        [302, 424],
        [22, 424],
      ],
      "#9c7839",
      "#483219",
    ],
    [
      [
        [64, 81],
        [251, 49],
        [220, 206],
        [251, 370],
        [64, 332],
      ],
      "#f3d396",
      "#a77d39",
    ],
    [
      [
        [251, 49],
        [305, 0],
        [695, 0],
        [646, 51],
      ],
      "#ffdc86",
      "#b88b3e",
    ],
    [
      [
        [251, 370],
        [653, 370],
        [712, 424],
        [302, 424],
      ],
      "#aa8143",
      "#644219",
    ],
    [
      [
        [251, 49],
        [297, 77],
        [297, 341],
        [251, 370],
        [220, 206],
      ],
      "#97612c",
      "#e8b763",
    ],
    [
      [
        [251, 49],
        [646, 51],
        [609, 80],
        [297, 77],
      ],
      "#553916",
      "#cda45a",
    ],
    [
      [
        [251, 370],
        [297, 341],
        [614, 341],
        [653, 370],
      ],
      "#e5bb63",
      "#fff0a1",
    ],
    [
      [
        [695, 0],
        [1040, 0],
        [1006, 43],
        [782, 45],
        [670, 132],
        [646, 51],
      ],
      "#fff0a2",
      "#d3a052",
    ],
    [
      [
        [609, 80],
        [646, 51],
        [670, 132],
        [664, 292],
        [653, 370],
        [614, 341],
      ],
      "#b2863e",
      "#654722",
    ],
    [
      [
        [670, 132],
        [782, 45],
        [860, 210],
        [664, 292],
      ],
      "#e8bf69",
      "#745424",
    ],
    [
      [
        [782, 45],
        [1006, 43],
        [1080, 168],
        [860, 210],
      ],
      "#ffe99c",
      "#c08e38",
    ],
    [
      [
        [664, 292],
        [860, 210],
        [774, 377],
        [653, 370],
      ],
      "#755325",
      "#e9bd62",
    ],
    [
      [
        [653, 370],
        [774, 377],
        [999, 383],
        [1040, 424],
        [712, 424],
      ],
      "#eac171",
      "#886230",
    ],
    [
      [
        [774, 377],
        [860, 210],
        [1080, 271],
        [999, 383],
      ],
      "#c39851",
      "#805a23",
    ],
    [
      [
        [1006, 43],
        [1040, 0],
        [1080, 33],
        [1080, 168],
      ],
      "#f8db98",
      "#715121",
    ],
    [
      [
        [1080, 271],
        [1080, 391],
        [1040, 424],
        [999, 383],
      ],
      "#95713c",
      "#634419",
    ],
    [
      [
        [1006, 43],
        [1080, 168],
        [1080, 271],
        [999, 383],
        [860, 210],
      ],
      "#b58440",
      "#f3c670",
    ],
  ];
  for (const [vertices, a, b] of pieces) {
    const [x, y] = vertices[0],
      [u, v] = vertices.at(2);
    poly(vertices, grad(x, y, u, v, a, b), "#ffdf9f51", 1.35);
  }
  layer(() => {
    chain(outline);
    c.closePath();
    c.clip();
    box(0, 0, 1080, 425, rough);
    for (let i = 0; i < 182; i++) {
      const y = rnd(i + 6) * 424;
      box(rnd(i) * 1080, y, 40 + 100 * rnd(i + 117), 0.49, "#fff1cd1b");
    }
    const x = 1500 * sweep - 220;
    box(
      0,
      0,
      1080,
      425,
      grad(x - 400, 0, x + 270, 210, "#08060000", "#ffe3a508", "#fff8d459", "#ffdf900e", "#28190300"),
    );
  });
  const dark = [
    [289, 69],
    [622, 69],
    [637, 109],
    [637, 310],
    [621, 352],
    [289, 352],
    [268, 210],
  ];
  poly(dark, "#151511", "#dcc689", 1.7);
  layer(() => {
    chain(dark);
    c.closePath();
    c.clip();
    box(268, 69, 370, 283, "#080907");
    for (let i = 0; i < 65; i++) {
      const x = 267 + i * 5.9;
      box(x, 79, 3.8, 265, grad(x, 79, x + 28, 346, "#111518", "#46484a", "#28292a", "#666767", "#171b1e"));
      box(x, 87, 1.2, 247, "#a2a79f50");
    }
    box(
      266,
      69,
      378,
      285,
      grad(270, 69, 278, 353, "#020405ed", "#0b0c0d36", "#070a0d02", "#0003", "#000e"),
    );
    box(266, 69, 378, 285, grad(293, 44, 598, 405, "#fff1c307", "#e8f4ff17", "#fff1c303", "#0004"));
    stroke(
      [
        [292, 77],
        [615, 77],
        [626, 117],
        [626, 309],
        [616, 342],
        [292, 342],
      ],
      "#fff9db3d",
      2,
    );
  });
  layer(() => {
    c.translate(131, 210);
    c.rotate(-Math.PI / 2);
    text("TITAN V", 0, 16, 44, "#fbe5a9", bold, 900, 4, 212, "center");
    text("TITAN V", 0, 14.5, 44, "#131516", bold, 900, 4, 212, "center");
  });
  layer(() => {
    c.translate(859, 211);
    blower(t * spin, 1);
  });
  for (const pt of [
    [23, 56],
    [23, 365],
    [238, 75],
    [238, 349],
    [655, 26],
    [650, 395],
    [1029, 24],
    [1031, 396],
    [274, 28],
    [274, 397],
  ])
    screw(...pt);
  stroke(
    [
      [27, 3],
      [1036, 3],
      [1075, 35],
    ],
    "#fff0b4",
    2.5,
  );
  stroke(
    [
      [1, 398],
      [26, 421],
      [1036, 421],
      [1076, 390],
    ],
    "#61421a",
    2.9,
  );
}
function gpu({
  x,
  y,
  size,
  t,
  roll = -0.29,
  pitch = -0.56,
  yaw = 0.28,
  spin = 1.55,
  sweep = 0.52,
  rim = gold,
}) {
  const cp = Math.cos(pitch),
    sp = Math.sin(pitch),
    cy = Math.cos(yaw),
    sy = Math.sin(yaw);
  // Camera basis for the cooler face, side extrusion and top plane.
  const u = [cy, sp * sy],
    v = [0, cp],
    d = [sy, -sp * cy];
  function plane(origin, a, b, draw) {
    layer(() => {
      c.transform(...a, ...b, ...origin);
      draw();
    });
  }
  const point = (i, j, k) => [i * u[0] + j * v[0] + k * d[0], i * u[1] + j * v[1] + k * d[1]];
  layer(() => {
    c.translate(x, y);
    c.rotate(roll);
    c.scale(size, size);
    c.translate(...point(-540, -212, 53));
    plane(point(0, 0, -124), u, v, () => {
      box(4, 9, 1060, 400, "#0c0d0f");
      box(38, 401, 968, 25, "#11141a");
      box(85, 417, 408, 32, "#553817");
      box(86, 423, 407, 25, "#b38540");
      for (let i = 0; i < 83; i++) box(87 + i * 4.85, 424, 3.3, 22, "#edc47a");
      box(150, 419, 9, 31, "#05070a");
      for (let i = 0; i < 42; i++) box(44 + i * 22, 413, 13, 4, i % 3 ? "#31343a" : "#9a997f");
      box(8, -22, 1085, 33, "#171a1e");
      box(4, -22, 1089, 3, "#45494b");
    });
    plane(point(-16, -48, -147), d, v, () => {
      const metal = grad(0, 20, 160, 460, "#c3c0b6", "#363636", "#14161b", "#989998", "#2b2d2b");
      poly(
        [
          [0, 0],
          [177, 0],
          [177, 488],
          [129, 488],
          [129, 523],
          [46, 523],
          [46, 488],
          [0, 488],
        ],
        metal,
        "#a6a7a2",
        2,
      );
      for (let i = 0; i < 24; i++) box(107, 49 + i * 16.8, 52, 9, "#0d0e11");
      for (let i = 0; i < 4; i++) {
        box(12, 53 + i * 99, 77, 78, "#171819");
        box(17, 58 + i * 99, 66, 67, "#343434");
        box(24, 68 + i * 99, 48, 49, "#040406");
      }
      box(0, 3, 177, 5, "#eae7d9");
    });
    plane(point(0, 0, -140), u, d, () => {
      box(0, 0, 1065, 140, grad(0, 0, 0, 140, "#161b20", "#414246", "#121415", "#090a0c", "#181a1b"));
      box(0, 5, 1060, 2, "#acb1b3");
      box(0, 17, 1051, 2, "#000");
      for (let i = 0; i < 99; i++) box(8 + i * 7, 28, 4, 67, "#08090a");
      box(0, 30, 697, 2, "#797677");
      box(205, 36, 379, 63, "#151617");
      text("TITAN", 392, 84, 47, "#e2e5d9", bold, 900, 4, 276, "center");
      for (let k = 0; k < 2; k++) {
        const x = 791 + 112 * k;
        box(x - 6, 19, 112 - 26 * k, 73, "#060708");
        for (let i = 0; i < 4 - k; i++)
          for (let j = 0; j < 2; j++) {
            box(x + i * 26, 28 + j * 27, 23, 23, "#393a3c");
            box(x + 3 + i * 26, 31 + j * 27, 17, 17, "#060709");
          }
      }
      box(
        10,
        107,
        1041,
        32,
        grad(30, 115, 1051, 140, "#5a492d", "#dfbc7c", "#7c5b31", "#e7c480", "#554020"),
      );
      box(22, 135, 1015, 3, "#ffe9ad");
      box(8, 0, 1044, 3, rim + "a0");
    });
    plane(point(0, 0, -140), d, v, () => {
      box(0, 1, 137, 420, "#353637");
      for (let i = 0; i < 38; i++) box(6, i * 10 + 18, 112, 7, "#0c0f10");
      box(122, 3, 19, 413, "#8d6c37");
      box(138, 8, 3, 395, "#e6c590");
    });
    plane([0, 0], u, v, () => metalFront(t, sweep, spin));
    const [a, b] = point(50 + clamp(sweep) * 950, 1, 0);
    light(a, b, 158, 4, "#fff6cc", 0.53);
    light(a, b, 56, 44, "#ffde8d", 0.26);
  });
}
