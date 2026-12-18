/* DensePol project page: DoFP vs 4-angle DoT vs 180-angle DoT, on one simulated pixel. */
(function () {
  'use strict';

  var root = document.getElementById('sweep');
  if (!root) return;

  var NS = 'http://www.w3.org/2000/svg';
  var RAD = Math.PI / 180;
  var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Illustration parameters for one simulated pixel. These are not measured values.
  var RHO = 0.3, PHI = 60, SIGMA = 0.065;
  // DoFP: the four angles are read at four neighboring pixels whose polarization differs a little.
  var NEIGHBOR = { phi: 9, rho: 0.18, s0: 0.05 };

  // Timeline of one sweep, in seconds.
  var CYCLE = 5.4, T0 = 0.4, T_END = 3.8, T_COMMIT = 4.0;
  var HISTORY = 14;        // estimate lines drawn on each dial
  var ERR_WINDOW = 60;     // sweeps behind the typical-error readout

  // Plot geometry (viewBox 0 0 360 160).
  var PL = 34, PR = 10, PT = 10, PB = 26, PW = 360 - PL - PR, PH = 160 - PT - PB;
  var YMIN = 0.12, YMAX = 0.88;
  function X(th) { return PL + th / 180 * PW; }
  function Y(v) { return PT + (YMAX - Math.min(YMAX, Math.max(YMIN, v))) / (YMAX - YMIN) * PH; }

  function el(name, attrs, parent) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function randn() {
    var u = 0, v = 0;
    while (!u) u = Math.random();
    while (!v) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  // Polarizer angle 0..180 maps onto the full hue wheel, like the AoLP color map.
  function hue(th, s, l) { return 'hsl(' + ((2 * th) % 360).toFixed(1) + ' ' + s + '% ' + l + '%)'; }
  function response(th, s0, rho, phi) { return 0.5 * s0 * (1 + rho * Math.cos(2 * (th - phi) * RAD)); }
  function angDiff(a, b) { return ((a - b) % 180 + 270) % 180 - 90; }
  function smooth(x) { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); }
  function range(n) { var a = []; for (var i = 0; i < n; i++) a.push(i); return a; }

  function det3(m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
  }
  // Least-squares fit of I = a0 + a2 cos 2t + b2 sin 2t to the first n samples.
  function fit(th, v, n) {
    var S = [0, 0, 0, 0, 0, 0, 0, 0, 0], r = [0, 0, 0];
    for (var i = 0; i < n; i++) {
      var x = [1, Math.cos(2 * th[i] * RAD), Math.sin(2 * th[i] * RAD)];
      for (var a = 0; a < 3; a++) {
        r[a] += x[a] * v[i];
        for (var b = 0; b < 3; b++) S[3 * a + b] += x[a] * x[b];
      }
    }
    var d = det3(S);
    if (Math.abs(d) < 1e-9) return null;
    var p = [];
    for (var k = 0; k < 3; k++) {
      var m = S.slice();
      for (var j = 0; j < 3; j++) m[3 * j + k] = r[j];
      p.push(det3(m) / d);
    }
    return { a0: p[0], a2: p[1], b2: p[2], phi: (0.5 * Math.atan2(p[2], p[1]) / RAD + 180) % 180 };
  }
  function curve(f) {
    var d = '';
    for (var t = 0; t <= 180; t += 2) {
      var v = f(t);
      d += (t ? 'L' : 'M') + X(t).toFixed(1) + ' ' + Y(v).toFixed(1);
    }
    return d;
  }

  var KINDS = {
    dofp: { angles: [0, 45, 90, 135], time: function () { return T0; }, neighbors: true, dotR: 4.6, total: 4 },
    dot4: { angles: [0, 45, 90, 135], time: function (k) { return T0 + k * (T_END - T0) / 3; }, dotR: 4.6, total: 4 },
    dense: { angles: range(180), time: function (k) { return T0 + k * (T_END - T0) / 179; }, dotR: 2.1, total: 180 }
  };

  function makeLane(node) {
    var kind = node.getAttribute('data-kind');
    var cfg = KINDS[kind];
    var N = cfg.angles.length;
    var times = cfg.angles.map(function (_, k) { return cfg.time(k); });
    var values = new Array(N);
    var lane = { n: 0, committed: false, history: [], errors: [] };

    /* ---- plot ---- */
    var plot = node.querySelector('.plot');
    var grid = el('g', {}, plot);
    [0, 45, 90, 135, 180].forEach(function (t) {
      el('line', { x1: X(t), x2: X(t), y1: PT, y2: PT + PH, 'class': 'sw-gridline' }, grid);
      el('text', { x: X(t), y: PT + PH + 17, 'text-anchor': 'middle' }, grid).textContent = t + '°';
    });
    el('line', { x1: PL, x2: PL + PW, y1: PT + PH, y2: PT + PH, 'class': 'sw-axis' }, grid);
    var yl = el('text', { x: 14, y: PT + PH / 2, 'text-anchor': 'middle', transform: 'rotate(-90 14 ' + (PT + PH / 2) + ')' }, grid);
    yl.textContent = 'brightness';
    el('path', { d: curve(function (t) { return response(t, 1, RHO, PHI); }), 'class': 'sw-true' }, plot);
    var live = el('g', {}, plot);
    var fitPath = el('path', { d: '', 'class': 'sw-fit' }, live);
    var dotG = el('g', {}, live);
    var dots = cfg.angles.map(function (a) {
      return el('circle', { cx: X(a).toFixed(1), cy: Y(0.5), r: cfg.dotR, fill: hue(a, 82, 50), 'class': 'sw-dot' + (cfg.dotR > 3 ? ' big' : '') }, dotG);
    });

    /* ---- capture mechanism ---- */
    var mech = node.querySelector('.mech');
    var CX = 60, CY = 58;
    var counter, axisG, pulse, flash, ticks = [];
    if (kind === 'dofp') {
      var cell = 24, gap = 3, x0 = (120 - (4 * cell + 3 * gap)) / 2, y0 = 6;
      var pattern = [[90, 45], [135, 0]];
      for (var r = 0; r < 4; r++) {
        for (var c = 0; c < 4; c++) {
          var a = pattern[r % 2][c % 2], x = x0 + c * (cell + gap), y = y0 + r * (cell + gap);
          el('rect', { x: x, y: y, width: cell, height: cell, rx: 4, fill: hue(a, 70, 94), stroke: hue(a, 55, 74), 'stroke-width': 1 }, mech);
          var mx = x + cell / 2, my = y + cell / 2, h = 8;
          el('line', {
            x1: mx - h * Math.cos(a * RAD), y1: my + h * Math.sin(a * RAD),
            x2: mx + h * Math.cos(a * RAD), y2: my - h * Math.sin(a * RAD),
            stroke: hue(a, 75, 42), 'stroke-width': 2.2, 'stroke-linecap': 'round'
          }, mech);
        }
      }
      el('rect', { x: x0 - 2.5, y: y0 - 2.5, width: 2 * cell + gap + 5, height: 2 * cell + gap + 5, rx: 6, 'class': 'sw-super' }, mech);
      flash = el('rect', { x: x0 - 3, y: y0 - 3, width: 4 * cell + 3 * gap + 6, height: 4 * cell + 3 * gap + 6, rx: 6, 'class': 'sw-flash', opacity: 0 }, mech);
    } else {
      el('circle', { cx: CX, cy: CY, r: 48, 'class': 'sw-track', 'stroke-width': kind === 'dense' ? 9 : 11 }, mech);
      var tickG = el('g', {}, mech);
      cfg.angles.forEach(function (a) {
        var pair = [];
        [a, a + 180].forEach(function (b) {
          var r1 = kind === 'dense' ? 44.5 : 43, r2 = kind === 'dense' ? 51.5 : 53;
          pair.push(el('line', {
            x1: (CX + r1 * Math.cos(b * RAD)).toFixed(2), y1: (CY - r1 * Math.sin(b * RAD)).toFixed(2),
            x2: (CX + r2 * Math.cos(b * RAD)).toFixed(2), y2: (CY - r2 * Math.sin(b * RAD)).toFixed(2),
            stroke: hue(a, 82, 52), 'stroke-width': kind === 'dense' ? 1.8 : 4, 'class': 'sw-tick'
          }, tickG));
        });
        ticks.push(pair);
      });
      lane.tickG = tickG;
      el('circle', { cx: CX, cy: CY, r: 40, 'class': 'sw-disk' }, mech);
      var clipId = 'sw-clip-' + kind;
      var cp = el('clipPath', { id: clipId }, mech);
      el('circle', { cx: CX, cy: CY, r: 38.5 }, cp);
      axisG = el('g', {}, mech);
      var grating = el('g', { 'clip-path': 'url(#' + clipId + ')', 'class': 'sw-grating' }, axisG);
      for (var o = -36; o <= 36; o += 6) el('line', { x1: CX - 42, x2: CX + 42, y1: CY + o, y2: CY + o }, grating);
      lane.axisLine = el('line', { x1: CX - 40, x2: CX + 40, y1: CY, y2: CY, 'class': 'sw-axisline' }, axisG);
      el('circle', { cx: CX, cy: CY, r: 3.2, 'class': 'sw-hub' }, mech);
      pulse = el('circle', { cx: CX, cy: CY, r: 40, 'class': 'sw-pulse', opacity: 0 }, mech);
    }
    counter = el('text', { x: 60, y: 130, 'text-anchor': 'middle', 'class': 'sw-count' }, mech);

    /* ---- AoLP dial ---- */
    var gauge = node.querySelector('.gauge');
    var GX = 85, GY = 90, GR = 70;
    function gp(a, r) { return { x: GX + r * Math.cos(a * RAD), y: GY - r * Math.sin(a * RAD) }; }
    for (var s = 0; s < 180; s += 5) {
      var p0 = gp(s, GR), p1 = gp(s + 5, GR);
      el('path', { d: 'M' + p0.x.toFixed(2) + ' ' + p0.y.toFixed(2) + ' A' + GR + ' ' + GR + ' 0 0 0 ' + p1.x.toFixed(2) + ' ' + p1.y.toFixed(2), stroke: hue(s + 2.5, 75, 58), 'stroke-width': 7, fill: 'none' }, gauge);
    }
    el('line', { x1: GX - GR - 5, x2: GX + GR + 5, y1: GY, y2: GY, 'class': 'sw-base' }, gauge);
    el('text', { x: GX + GR, y: GY + 12, 'text-anchor': 'middle' }, gauge).textContent = '0°';
    el('text', { x: GX - GR, y: GY + 12, 'text-anchor': 'middle' }, gauge).textContent = '180°';
    var tp = gp(PHI, GR + 4);
    el('line', { x1: GX, y1: GY, x2: tp.x, y2: tp.y, 'class': 'sw-truth' }, gauge);
    var tl = gp(PHI, GR + 13);
    el('text', { x: tl.x, y: tl.y + 3, 'text-anchor': 'middle', 'class': 'sw-truth-label' }, gauge).textContent = 'true';
    var estG = el('g', {}, gauge);
    el('circle', { cx: GX, cy: GY, r: 3, 'class': 'sw-hub' }, gauge);
    var readout = node.querySelector('.readout strong');

    function drawHistory() {
      while (estG.firstChild) estG.removeChild(estG.firstChild);
      var n = lane.history.length;
      lane.history.forEach(function (phi, i) {
        var age = n - 1 - i, latest = age === 0, q = gp(phi, GR - 7);
        el('line', {
          x1: GX, y1: GY, x2: q.x.toFixed(2), y2: q.y.toFixed(2),
          'class': latest ? 'sw-est latest' : 'sw-est',
          'stroke-opacity': latest ? 1 : Math.max(0.14, 0.7 - age * 0.045).toFixed(2)
        }, estG);
      });
      var sq = 0;
      lane.errors.forEach(function (e) { sq += e * e; });
      if (lane.errors.length) readout.textContent = '±' + Math.sqrt(sq / lane.errors.length).toFixed(1) + '°';
    }

    /* ---- per-sweep logic ---- */
    lane.newCycle = function () {
      for (var k = 0; k < N; k++) {
        var s0 = 1, rho = RHO, phi = PHI;
        if (cfg.neighbors) {
          s0 = 1 + NEIGHBOR.s0 * randn();
          rho = RHO * (1 + NEIGHBOR.rho * randn());
          phi = PHI + NEIGHBOR.phi * randn();
        }
        values[k] = response(cfg.angles[k], s0, rho, phi) + SIGMA * randn();
        dots[k].setAttribute('cy', Y(values[k]).toFixed(1));
        dots[k].classList.remove('on');
        if (ticks[k]) { ticks[k][0].classList.remove('on'); ticks[k][1].classList.remove('on'); }
      }
      fitPath.setAttribute('d', '');
      lane.n = 0;
      lane.committed = false;
      lane.lastCapture = -10;
      counter.textContent = kind === 'dofp' ? '1 shot' : 'frame 0 / ' + cfg.total;
    };

    lane.commit = function () {
      var f = fit(cfg.angles, values, N);
      if (f) {
        lane.history.push(f.phi);
        if (lane.history.length > HISTORY) lane.history.shift();
        lane.errors.push(angDiff(f.phi, PHI));
        if (lane.errors.length > ERR_WINDOW) lane.errors.shift();
      }
      lane.committed = true;
    };

    function polarizerAngle(tc) {
      if (kind === 'dense') return 179 * smooth01((tc - T0) / (T_END - T0));
      if (tc <= times[0]) return 0;
      for (var k = 0; k < 3; k++) {
        if (tc < times[k + 1]) return 45 * k + 45 * smooth(((tc - times[k]) / (times[k + 1] - times[k]) - 0.3) / 0.6);
      }
      return 135 + 45 * smooth((tc - (T_COMMIT + 0.2)) / (CYCLE - T_COMMIT - 0.6));
    }
    function smooth01(x) { return Math.min(1, Math.max(0, x)); }

    lane.update = function (tc) {
      var n = 0;
      while (n < N && times[n] <= tc) n++;
      if (n !== lane.n) {
        for (var k = lane.n; k < n; k++) {
          dots[k].classList.add('on');
          if (ticks[k]) { ticks[k][0].classList.add('on'); ticks[k][1].classList.add('on'); }
          lane.lastCapture = times[k];
        }
        lane.n = n;
        var f = n >= 3 ? fit(cfg.angles, values, n) : null;
        fitPath.setAttribute('d', f ? curve(function (t) { return f.a0 + f.a2 * Math.cos(2 * t * RAD) + f.b2 * Math.sin(2 * t * RAD); }) : '');
        if (kind !== 'dofp') counter.textContent = 'frame ' + n + ' / ' + cfg.total;
      }

      // Fade the sweep out just before the next one starts.
      var fade = (1 - smooth((tc - (CYCLE - 0.5)) / 0.45)).toFixed(3);
      live.setAttribute('opacity', fade);
      if (lane.tickG) lane.tickG.setAttribute('opacity', fade);

      var since = tc - lane.lastCapture;
      if (kind === 'dofp') {
        flash.setAttribute('opacity', since >= 0 && since < 0.5 ? (0.85 * (1 - since / 0.5)).toFixed(3) : 0);
      } else {
        var ang = polarizerAngle(tc);
        axisG.setAttribute('transform', 'rotate(' + (-ang).toFixed(2) + ' ' + CX + ' ' + CY + ')');
        lane.axisLine.setAttribute('stroke', hue(ang % 180, 82, 48));
        if (kind === 'dot4' && since >= 0 && since < 0.45) {
          var q = since / 0.45;
          pulse.setAttribute('r', (40 + 11 * q).toFixed(2));
          pulse.setAttribute('opacity', (0.9 * (1 - q)).toFixed(3));
          pulse.setAttribute('stroke', hue(Math.round(ang) % 180, 82, 52));
        } else {
          pulse.setAttribute('opacity', 0);
        }
      }

      if (!lane.committed && tc >= T_COMMIT) {
        lane.commit();
        drawHistory();
      }
    };

    // Run some sweeps up front so the dials and readouts start near their long-run values.
    for (var i = 0; i < ERR_WINDOW; i++) { lane.newCycle(); lane.commit(); }
    drawHistory();
    lane.newCycle();
    return lane;
  }

  var lanes = Array.prototype.map.call(root.querySelectorAll('.lane'), makeLane);

  // A finished sweep for the first paint, for print and for reduced motion.
  lanes.forEach(function (l) { l.update(T_COMMIT - 0.05); });

  /* ---- animation loop ---- */
  var playBtn = root.querySelector('.sweep-play');
  var playing = !reduceMotion, visible = false, raf = 0, last = 0, t = 0, cycle = -1;

  function frame(ts) {
    if (!last) last = ts;
    t += Math.min(0.05, (ts - last) / 1000);
    last = ts;
    var c = Math.floor(t / CYCLE), tc = t - c * CYCLE;
    if (c !== cycle) {
      cycle = c;
      lanes.forEach(function (l) { l.newCycle(); });
    }
    lanes.forEach(function (l) { l.update(tc); });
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
