/* DensePol project page: false polarization at an object edge, DoFP vs DoT. */
(function () {
  'use strict';

  var root = document.getElementById('edge');
  if (!root) return;

  var NS = 'http://www.w3.org/2000/svg';
  var RAD = Math.PI / 180;
  var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Illustration parameters. The scene is a bright disk on a dark background with no polarization anywhere.
  var G = 24;                 // sensor pixels per side
  var R = 7.0;                // disk radius in pixels
  var BRIGHT = 0.8, DARK = 0.15;
  var CX0 = 12.25, CY0 = 12, DRIFT_X = 0.8, DRIFT_Y = 1.0, PERIOD = 6;   // the edge slides within one pixel block
  var SIGMA = 0.0007;         // the same small sensor noise in both cameras
  var SS = 6;                 // subsamples per pixel side, for partial coverage at the edge
  var DMAX = 0.6;             // DoLP shown at full color
  var CELL = 20, SIZE = G * CELL;

  // Micro-polarizer layout of a DoFP sensor, repeating every 2 x 2 pixels.
  var PAT = [[90, 45], [135, 0]];
  var ANGLES = [0, 45, 90, 135];
  var OFFSET = {};
  for (var oy = 0; oy < 2; oy++) for (var ox = 0; ox < 2; ox++) OFFSET[PAT[oy][ox]] = [oy, ox];

  function randn() {
    var u = 0, v = 0;
    while (!u) u = Math.random();
    while (!v) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function hueCss(th, s, l) { return 'hsl(' + ((2 * th) % 360).toFixed(1) + ' ' + s + '% ' + l + '%)'; }
  // AoLP 0..180 onto the full hue wheel, as RGB 0..255 (HSV with fixed saturation and value).
  function hueRgb(aolp, out) {
    var h = ((2 * aolp) % 360 + 360) % 360 / 60, s = 0.85;
    var i = Math.floor(h), f = h - i;
    var p = 1 - s, q = 1 - s * f, t = 1 - s * (1 - f);
    var r, g, b;
    switch (i % 6) {
      case 0: r = 1; g = t; b = p; break;
      case 1: r = q; g = 1; b = p; break;
      case 2: r = p; g = 1; b = t; break;
      case 3: r = p; g = q; b = 1; break;
      case 4: r = t; g = p; b = 1; break;
      default: r = 1; g = p; b = q;
    }
    out[0] = r * 255; out[1] = g * 255; out[2] = b * 255;
  }
  function stokes(I0, I45, I90, I135, out) {
    var s0 = (I0 + I45 + I90 + I135) / 2, s1 = I0 - I90, s2 = I45 - I135;
    out.dolp = s0 > 1e-6 ? Math.sqrt(s1 * s1 + s2 * s2) / s0 : 0;
    var a = 0.5 * Math.atan2(s2, s1) / RAD;
    out.aolp = a < 0 ? a + 180 : a;
    return out;
  }

  /* ---- fixed sensor noise ---- */
  var N = G * G;
  var noiseFP = new Float32Array(N);
  var noiseT = ANGLES.map(function () { return new Float32Array(N); });
  for (var p = 0; p < N; p++) {
    noiseFP[p] = SIGMA * randn();
    for (var k = 0; k < 4; k++) noiseT[k][p] = SIGMA * randn();
  }

  /* ---- canvases ---- */
  var views = {};
  Array.prototype.forEach.call(root.querySelectorAll('canvas[data-view]'), function (cv) {
    cv.width = SIZE; cv.height = SIZE;
    var small = document.createElement('canvas');
    small.width = G; small.height = G;
    var sctx = small.getContext('2d');
    views[cv.getAttribute('data-view')] = {
      cv: cv, ctx: cv.getContext('2d'), small: small, sctx: sctx, img: sctx.createImageData(G, G)
    };
  });
  var out = { dolp: 0, aolp: 0 }, rgb = [0, 0, 0];

  var scene = new Float32Array(N), raw = new Float32Array(N);
  var block = { x: 18, y: 10 };
  var cx = G / 2, cy = G / 2;

  function rasterize() {
    var r2 = R * R, inv = 1 / (SS * SS);
    for (var y = 0; y < G; y++) {
      for (var x = 0; x < G; x++) {
        var p = y * G + x, c = 0;
        var dx0 = x + 0.5 - cx, dy0 = y + 0.5 - cy;
        var d = Math.sqrt(dx0 * dx0 + dy0 * dy0);
        if (d < R - 0.75) c = 1;
        else if (d > R + 0.75) c = 0;
        else {
          var n = 0;
          for (var j = 0; j < SS; j++) {
            var py = y + (j + 0.5) / SS - cy;
            for (var i = 0; i < SS; i++) {
              var px = x + (i + 0.5) / SS - cx;
              if (px * px + py * py < r2) n++;
            }
          }
          c = n * inv;
        }
        scene[p] = DARK + (BRIGHT - DARK) * c;
        // With no polarization, every analyzer angle passes half of the light.
        raw[p] = 0.5 * scene[p] + noiseFP[p];
      }
    }
  }

  // Bilinear demosaicking: each missing angle is the average of the nearest pixels that have it.
  function demosaic(angle, x, y) {
    var o = OFFSET[angle];
    var xs = (x % 2 === o[1]) ? [x] : [x - 1, x + 1];
    var ys = (y % 2 === o[0]) ? [y] : [y - 1, y + 1];
    var s = 0, n = 0;
    for (var j = 0; j < ys.length; j++) {
      var yy = ys[j];
      if (yy < 0 || yy >= G) continue;
      for (var i = 0; i < xs.length; i++) {
        var xx = xs[i];
        if (xx < 0 || xx >= G) continue;
        s += raw[yy * G + xx]; n++;
      }
    }
    return s / n;
  }

  function paintPolar(view, compute) {
    var d = view.img.data, peak = 0;
    for (var y = 0; y < G; y++) {
      for (var x = 0; x < G; x++) {
        var p = y * G + x, j = 4 * p;
        compute(x, y, p, out);
        if (x > 0 && y > 0 && x < G - 1 && y < G - 1 && out.dolp > peak) peak = out.dolp;
        var v = Math.min(1, out.dolp / DMAX);
        var base = 22 + 46 * (scene[p] - DARK) / (BRIGHT - DARK);
        hueRgb(out.aolp, rgb);
        d[j] = base + (rgb[0] - base) * v;
        d[j + 1] = base + (rgb[1] - base) * v;
        d[j + 2] = base + (rgb[2] - base) * v;
        d[j + 3] = 255;
      }
    }
    return peak;
  }

  function present(view) {
    view.sctx.putImageData(view.img, 0, 0);
    var c = view.ctx;
    c.imageSmoothingEnabled = false;
    c.drawImage(view.small, 0, 0, SIZE, SIZE);
    c.strokeStyle = 'rgba(255,255,255,0.07)';
    c.lineWidth = 1;
    c.beginPath();
    for (var i = 1; i < G; i++) {
      c.moveTo(i * CELL + 0.5, 0); c.lineTo(i * CELL + 0.5, SIZE);
      c.moveTo(0, i * CELL + 0.5); c.lineTo(SIZE, i * CELL + 0.5);
    }
    c.stroke();
    var bx = block.x * CELL, by = block.y * CELL, bs = 2 * CELL;
    c.lineWidth = 6; c.strokeStyle = 'rgba(0,0,0,0.55)';
    c.strokeRect(bx - 1, by - 1, bs + 2, bs + 2);
    c.lineWidth = 3; c.strokeStyle = '#fff';
    c.strokeRect(bx - 1, by - 1, bs + 2, bs + 2);
  }

  var readDofp = root.querySelector('[data-read="dofp"]');
  var readDot = root.querySelector('[data-read="dot"]');
  var readBlock = root.querySelector('[data-read="block"]');

  /* ---- zoom on one 2 x 2 block ---- */
  var zoom = root.querySelector('.edge-zoom');
  function el(name, attrs, parent) {
    var e = document.createElementNS(NS, name);
    for (var a in attrs) e.setAttribute(a, attrs[a]);
    if (parent) parent.appendChild(e);
    return e;
  }
  var ZX = 45, ZY = 4, ZC = 55;             // block drawing: origin and cell size
  var clip = el('clipPath', { id: 'edge-clip' }, zoom);
  el('rect', { x: ZX, y: ZY, width: 2 * ZC, height: 2 * ZC, rx: 8 }, clip);
  var zg = el('g', { 'clip-path': 'url(#edge-clip)' }, zoom);
  el('rect', { x: ZX, y: ZY, width: 2 * ZC, height: 2 * ZC, fill: 'rgb(38,38,38)' }, zg);
  var zDisk = el('circle', { r: R * ZC, fill: 'rgb(204,204,204)' }, zg);
  for (var r = 0; r < 2; r++) {
    for (var c = 0; c < 2; c++) {
      var a = PAT[r][c], x0 = ZX + c * ZC, y0 = ZY + r * ZC, mx = x0 + ZC / 2, my = y0 + ZC / 2, h = 13;
      el('rect', { x: x0, y: y0, width: ZC, height: ZC, fill: 'none', stroke: 'rgba(255,255,255,0.55)', 'stroke-width': 1 }, zg);
      el('line', {
        x1: mx - h * Math.cos(a * RAD), y1: my + h * Math.sin(a * RAD),
        x2: mx + h * Math.cos(a * RAD), y2: my - h * Math.sin(a * RAD),
        stroke: hueCss(a, 80, 52), 'stroke-width': 3.2, 'stroke-linecap': 'round', 'class': 'edge-pol'
      }, zg);
    }
  }
  el('rect', { x: ZX, y: ZY, width: 2 * ZC, height: 2 * ZC, rx: 8, 'class': 'edge-frame' }, zoom);

  // Readings of the four pixels against analyzer angle, with the least-squares fit.
  var PL = 24, PW = 166, PT = 124, PH = 54, VMAX = 0.5;
  function PX(th) { return PL + th / 180 * PW; }
  function PY(v) { return PT + PH - Math.max(0, Math.min(VMAX, v)) / VMAX * PH; }
  el('line', { x1: PL - 8, x2: PL + PW + 4, y1: PT + PH, y2: PT + PH, 'class': 'sw-axis' }, zoom);
  var bars = ANGLES.map(function (a) {
    el('text', { x: PX(a), y: PT + PH + 14, 'text-anchor': 'middle' }, zoom).textContent = a + '°';
    return el('rect', { x: PX(a) - 8, width: 16, rx: 2, fill: hueCss(a, 80, 55) }, zoom);
  });
  var zFit = el('path', { 'class': 'sw-fit' }, zoom);

  function drawZoom() {
    var bx = block.x, by = block.y;
    zDisk.setAttribute('cx', (ZX + (cx - bx) * ZC).toFixed(2));
    zDisk.setAttribute('cy', (ZY + (cy - by) * ZC).toFixed(2));
    var I = {};
    for (var r = 0; r < 2; r++) for (var c = 0; c < 2; c++) I[PAT[r][c]] = raw[(by + r) * G + bx + c];
    ANGLES.forEach(function (a, k) {
      var y = PY(I[a]);
      bars[k].setAttribute('y', y.toFixed(2));
      bars[k].setAttribute('height', (PT + PH - y).toFixed(2));
    });
    var a0 = (I[0] + I[45] + I[90] + I[135]) / 4, a2 = (I[0] - I[90]) / 2, b2 = (I[45] - I[135]) / 2;
    var d = '';
    for (var t = 0; t <= 180; t += 3) {
      var v = a0 + a2 * Math.cos(2 * t * RAD) + b2 * Math.sin(2 * t * RAD);
      d += (t ? 'L' : 'M') + PX(t).toFixed(1) + ' ' + PY(v).toFixed(1);
    }
    zFit.setAttribute('d', d);
    stokes(I[0], I[45], I[90], I[135], out);
    return out.dolp;
  }

  /* ---- one frame ---- */
  var lastText = -1;
  function draw(time) {
    var w = 2 * Math.PI * time / PERIOD;
    cx = CX0 + DRIFT_X * Math.cos(w);
    cy = CY0 + DRIFT_Y * Math.sin(w);
    rasterize();

    var sv = views.scene, sd = sv.img.data;
    for (var p = 0; p < N; p++) {
      var g = 255 * scene[p];
      sd[4 * p] = sd[4 * p + 1] = sd[4 * p + 2] = g; sd[4 * p + 3] = 255;
    }
    present(sv);

    var peakFP = paintPolar(views.dofp, function (x, y, p, o) {
      return stokes(demosaic(0, x, y), demosaic(45, x, y), demosaic(90, x, y), demosaic(135, x, y), o);
    });
    present(views.dofp);

    var peakT = paintPolar(views.dot, function (x, y, p, o) {
      // DoT: every angle is read at this same pixel, one frame after another.
      var h = 0.5 * scene[p];
      return stokes(h + noiseT[0][p], h + noiseT[1][p], h + noiseT[2][p], h + noiseT[3][p], o);
    });
    present(views.dot);

    var blockDolp = drawZoom();

    // Update the numbers a few times a second so they stay readable.
    if (time - lastText > 0.2 || time < lastText) {
      lastText = time;
      readDofp.textContent = peakFP.toFixed(2);
      readDot.textContent = peakT.toFixed(2);
      readBlock.textContent = blockDolp.toFixed(2);
    }
  }

  /* ---- pick a block by clicking any panel ---- */
  function pick(e) {
    var rect = e.currentTarget.getBoundingClientRect();
    var x = Math.floor((e.clientX - rect.left) / rect.width * G);
    var y = Math.floor((e.clientY - rect.top) / rect.height * G);
    block.x = Math.max(0, Math.min(G - 2, x - (x % 2)));
    block.y = Math.max(0, Math.min(G - 2, y - (y % 2)));
    lastText = -1;
    draw(t);
  }
  Object.keys(views).forEach(function (k) { views[k].cv.addEventListener('click', pick); });

  /* ---- animation loop ---- */
  var playBtn = root.querySelector('.edge-play');
  var playing = !reduceMotion, visible = false, raf = 0, last = 0, t = PERIOD * 0.1;
  draw(t);

  function frame(ts) {
    if (!last) last = ts;
    t += Math.min(0.05, (ts - last) / 1000);
    last = ts;
    draw(t);
    raf = requestAnimationFrame(frame);
  }
  function start() { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } }
  function stop() { if (raf) cancelAnimationFrame(raf); raf = 0; }
  function setPlaying(p) {
    playing = p;
    playBtn.setAttribute('data-playing', String(p));
    playBtn.setAttribute('aria-label', p ? 'Pause the animation' : 'Play the animation');
    if (p && visible) start(); else stop();
  }
  playBtn.addEventListener('click', function () { setPlaying(!playing); });
  setPlaying(playing);

  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { visible = e.isIntersecting; });
      if (visible && playing) start(); else stop();
    }, { threshold: 0.15 }).observe(root);
  } else {
    visible = true;
    if (playing) start();
  }
})();
