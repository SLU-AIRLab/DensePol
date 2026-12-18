/* DensePol project page */
(function () {
  'use strict';

  /* ---------- copy BibTeX ---------- */

  var copyBtn = document.getElementById('copy-bibtex');
  if (copyBtn) {
    var copyLabel = copyBtn.querySelector('span');
    var copyTimer = 0;
    copyBtn.addEventListener('click', function () {
      var code = document.getElementById('bibtex');
      var done = function (ok) {
        if (!ok) {
          var range = document.createRange();
          range.selectNodeContents(code);
          var sel = window.getSelection();
          sel.removeAllRanges();
          sel.addRange(range);
        }
        copyLabel.textContent = ok ? 'Copied' : 'Selected';
        clearTimeout(copyTimer);
        copyTimer = setTimeout(function () { copyLabel.textContent = 'Copy'; }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(code.textContent).then(function () { done(true); }, function () { done(false); });
      } else {
        done(false);
      }
    });
  }

  /* ---------- enlarge figures in place ---------- */

  var zoomLinks = document.querySelectorAll('a[href^="static/images/"]');
  if (zoomLinks.length && window.HTMLDialogElement) {
    var box = document.createElement('dialog');
    box.className = 'lightbox';
    box.setAttribute('aria-label', 'Enlarged figure');
    box.innerHTML =
      '<button type="button" class="lightbox-close" aria-label="Close">' +
        '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>' +
      '</button>' +
      '<figure class="lightbox-fig"><img alt=""><figcaption></figcaption></figure>';
    document.body.appendChild(box);
    var boxImg = box.querySelector('img');
    var boxCap = box.querySelector('figcaption');

    var closeBox = function () {
      if (box.open) box.close();
      document.documentElement.classList.remove('lightbox-open');
    };
    box.querySelector('.lightbox-close').addEventListener('click', closeBox);
    // Anything outside the picture and its caption closes the view.
    box.addEventListener('click', function (e) {
      if (e.target === box || e.target.classList.contains('lightbox-fig')) closeBox();
    });
    box.addEventListener('close', function () {
      document.documentElement.classList.remove('lightbox-open');
      boxImg.removeAttribute('src');
    });

    Array.prototype.forEach.call(zoomLinks, function (a) {
      var thumb = a.querySelector('img');
      if (!thumb) return;
      a.addEventListener('click', function (e) {
        // Keep the usual behavior for opening the file in a new tab.
        if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
        e.preventDefault();
        boxImg.src = a.getAttribute('href');
        boxImg.alt = thumb.alt;
        var cap = a.closest('figure') && a.closest('figure').querySelector('figcaption');
        boxCap.textContent = cap ? cap.textContent : '';
        boxCap.hidden = !cap;
        document.documentElement.classList.add('lightbox-open');
        box.showModal();
      });
    });
  }

  /* ---------- highlight the current section in the top bar ---------- */

  var navLinks = Array.prototype.slice.call(document.querySelectorAll('.toplinks a'));
  var sections = navLinks.map(function (a) { return document.querySelector(a.getAttribute('href')); });
  if ('IntersectionObserver' in window) {
    var shown = {};
    var navObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { shown[e.target.id] = e.isIntersecting; });
      var current = null;
      for (var i = 0; i < sections.length; i++) {
        if (sections[i] && shown[sections[i].id]) { current = sections[i].id; break; }
      }
      navLinks.forEach(function (a) {
        if (a.getAttribute('href') === '#' + current) a.setAttribute('aria-current', 'true');
        else a.removeAttribute('aria-current');
      });
    }, { rootMargin: '-40% 0px -55% 0px' });
    sections.forEach(function (s) { if (s) navObserver.observe(s); });
  }

  /* ---------- polarizer viewer ---------- */

  var viewer = document.querySelector('.viewer');
  if (viewer) setupViewer(viewer);

  function setupViewer(root) {
    var canvas = root.querySelector('canvas');
    var ctx = canvas.getContext('2d');
    var status = root.querySelector('.viewer-status');
    var probe = root.querySelector('.probe');
    var slider = root.querySelector('#theta');
    var thetaOut = root.querySelector('#theta-out');
    var dialAxis = root.querySelector('.dial-axis');
    var dialTicks = root.querySelector('.dial-ticks');
    var playBtn = root.querySelector('.play');
    var boost = root.querySelector('#boost');
    var boostLabel = root.querySelector('.boost');
    var modeBtns = Array.prototype.slice.call(root.querySelectorAll('.modes button'));
    var legends = Array.prototype.slice.call(root.querySelectorAll('.legend'));
    var svg = root.querySelector('.curve svg');
    var grid = svg.querySelector('.curve-grid');
    var curveLine = svg.querySelector('.curve-line');
    var nowLine = svg.querySelector('.curve-now');
    var nowDot = svg.querySelector('.curve-dot');
    var readout = root.querySelector('.px-readout');

    var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    var W = 0, H = 0, N = 0;
    var lin, A, B;                    // linear RGB, and DoLP * (cos 2phi, sin 2phi) per pixel
    var Ab, Bb;                       // the same with DoLP boosted for the exaggerated view
    var frame, dolpImg, aolpImg, rgbImg;
    var theta = 0, mode = 'polarizer', drawn = '';
    var ready = false, inView = false, playing = !reduceMotion;
    var px = 0, py = 0;               // selected pixel
    var selRho = 0, selPhi = 0;       // its DoLP and AoLP (radians)

    var RAD = Math.PI / 180;
    var BOOST = 4;

    // Dial ticks every 15 degrees, longer every 45.
    var ticks = '';
    for (var d = 0; d < 360; d += 15) {
      var a = d * RAD, long = d % 45 === 0;
      var r1 = long ? 15.5 : 17.5, r2 = 20;
      ticks += '<line x1="' + (24 + r1 * Math.cos(a)).toFixed(2) + '" y1="' + (24 + r1 * Math.sin(a)).toFixed(2) +
               '" x2="' + (24 + r2 * Math.cos(a)).toFixed(2) + '" y2="' + (24 + r2 * Math.sin(a)).toFixed(2) + '"/>';
    }
    dialTicks.innerHTML = ticks;

    // sRGB <-> linear lookup tables.
    var S2L = new Float32Array(256);
    for (var i = 0; i < 256; i++) {
      var c = i / 255;
      S2L[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
    }
    var LUTN = 4096;
    var L2S = new Uint8ClampedArray(LUTN + 1);
    for (i = 0; i <= LUTN; i++) {
      var l = i / LUTN;
      L2S[i] = Math.round(255 * (l <= 0.0031308 ? l * 12.92 : 1.055 * Math.pow(l, 1 / 2.4) - 0.055));
    }

    // Polynomial fit to matplotlib's viridis.
    function viridis(t) {
      var c0 = [0.2777273272234177, 0.005407344544966578, 0.3340998053353061];
      var c1 = [0.1050930431085774, 1.404613529898575, 1.384590162594685];
      var c2 = [-0.3308618287255563, 0.214847559468213, 0.09509516302823659];
      var c3 = [-4.634230498983486, -5.799100973351585, -19.33244095627987];
      var c4 = [6.228269936347081, 14.17993336680509, 56.69055260068105];
      var c5 = [4.776384997670288, -13.74514537774601, -65.35303263337234];
      var c6 = [-5.435455855934631, 4.645852612178535, 26.3124352495832];
      var o = [0, 0, 0];
      for (var k = 0; k < 3; k++) {
        var v = c0[k] + t * (c1[k] + t * (c2[k] + t * (c3[k] + t * (c4[k] + t * (c5[k] + t * c6[k])))));
        o[k] = Math.round(255 * Math.min(1, Math.max(0, v)));
      }
      return o;
    }

    // Fully saturated hue wheel, h in [0, 1).
    function hue(h, out, j) {
      var x = h * 6, s = Math.floor(x), f = x - s, q = 1 - f, r, g, b;
      switch (s % 6) {
        case 0: r = 1; g = f; b = 0; break;
        case 1: r = q; g = 1; b = 0; break;
        case 2: r = 0; g = 1; b = f; break;
        case 3: r = 0; g = q; b = 1; break;
        case 4: r = f; g = 0; b = 1; break;
        default: r = 1; g = 0; b = q;
      }
      out[j] = r * 255; out[j + 1] = g * 255; out[j + 2] = b * 255;
    }

    function loadImage(src) {
      return new Promise(function (resolve, reject) {
        var img = new Image();
        img.onload = function () { resolve(img); };
        img.onerror = function () { reject(new Error('Could not load ' + src)); };
        img.src = src;
      });
    }

    function init() {
      Promise.all([loadImage(root.getAttribute('data-rgb')), loadImage(root.getAttribute('data-encoded'))])
        .then(function (imgs) {
          var rgbEl = imgs[0], encEl = imgs[1];
          W = encEl.naturalWidth; H = encEl.naturalHeight; N = W * H;
          canvas.width = W; canvas.height = H;
          var off = document.createElement('canvas');
          off.width = W; off.height = H;
          var octx = off.getContext('2d', { willReadFrequently: true });
          octx.drawImage(rgbEl, 0, 0, W, H);
          var rgb = octx.getImageData(0, 0, W, H).data;   // throws on file:// pages
          octx.clearRect(0, 0, W, H);
          octx.drawImage(encEl, 0, 0, W, H);
          var enc = octx.getImageData(0, 0, W, H).data;
          prepare(rgb, enc);
        })
        .then(function () {
          ready = true;
          root.classList.add('ready');
          status.hidden = true;
          drawGrid();
          pickDefaultPixel();
          setTheta(theta);
          selectPixel(px, py);
          if (playing && inView) startLoop();
        })
        .catch(function () {
          status.textContent = location.protocol === 'file:'
            ? 'Browsers block this viewer on pages opened straight from disk. Serve the folder (for example with python3 -m http.server) and reload.'
            : 'The sample image could not be loaded.';
        });
    }

    function prepare(rgb, enc) {
      lin = new Float32Array(N * 3);
      A = new Float32Array(N);
      B = new Float32Array(N);
      Ab = new Float32Array(N);
      Bb = new Float32Array(N);
      frame = ctx.createImageData(W, H);
      dolpImg = ctx.createImageData(W, H);
      aolpImg = ctx.createImageData(W, H);
      rgbImg = ctx.createImageData(W, H);

      var vir = new Uint8ClampedArray(256 * 3);
      for (var t = 0; t < 256; t++) {
        var v = viridis(t / 255);
        vir[3 * t] = v[0]; vir[3 * t + 1] = v[1]; vir[3 * t + 2] = v[2];
      }

      var fd = frame.data, dd = dolpImg.data, ad = aolpImg.data, rd = rgbImg.data;
      for (var p = 0, j = 0, m = 0; p < N; p++, j += 4, m += 3) {
        // Encoding: red = DoLP, green = (cos 2phi + 1) / 2, blue = (sin 2phi + 1) / 2.
        var rho = enc[j] / 255;
        var cs = enc[j + 1] / 127.5 - 1, sn = enc[j + 2] / 127.5 - 1;
        var n = Math.sqrt(cs * cs + sn * sn);
        if (n > 1e-6) { cs /= n; sn /= n; } else { cs = 1; sn = 0; }
        A[p] = rho * cs;
        B[p] = rho * sn;
        // Exaggerated view: about 4x for weak polarization, saturating below 1 so nothing turns black.
        var boosted = Math.tanh(BOOST * rho);
        Ab[p] = boosted * cs;
        Bb[p] = boosted * sn;

        lin[m] = S2L[rgb[j]]; lin[m + 1] = S2L[rgb[j + 1]]; lin[m + 2] = S2L[rgb[j + 2]];
        rd[j] = rgb[j]; rd[j + 1] = rgb[j + 1]; rd[j + 2] = rgb[j + 2];

        var vi = Math.min(255, Math.round(rho / 0.35 * 255)) * 3;
        dd[j] = vir[vi]; dd[j + 1] = vir[vi + 1]; dd[j + 2] = vir[vi + 2];

        if (rho < 0.05) {
          ad[j] = ad[j + 1] = ad[j + 2] = 150;
        } else {
          var ph = 0.5 * Math.atan2(sn, cs);
          if (ph < 0) ph += Math.PI;
          hue(ph / Math.PI, ad, j);
        }
        fd[j + 3] = dd[j + 3] = ad[j + 3] = rd[j + 3] = 255;
      }
    }

    // Start on the most strongly polarized 12 x 12 block away from the border.
    function pickDefaultPixel() {
      var S = 12, best = -1;
      for (var by = S * 2; by + S < H - S * 2; by += S) {
        for (var bx = S * 2; bx + S < W - S * 2; bx += S) {
          var sa = 0, sb = 0;
          for (var y = by; y < by + S; y++) {
            for (var x = bx; x < bx + S; x++) { var k = y * W + x; sa += A[k]; sb += B[k]; }
          }
          var mag = sa * sa + sb * sb;
          if (mag > best) { best = mag; px = bx + (S >> 1); py = by + (S >> 1); }
        }
      }
    }

    function render() {
      if (!ready) return;
      if (mode === 'polarizer') {
        var PA = boost.checked ? Ab : A, PB = boost.checked ? Bb : B;
        var C = Math.cos(2 * theta * RAD), S = Math.sin(2 * theta * RAD);
        var fd = frame.data;
        for (var p = 0, j = 0, m = 0; p < N; p++, j += 4, m += 3) {
          // Malus's law: I(theta) = S0 / 2 * (1 + DoLP * cos(2 (theta - AoLP))), shown at twice the exposure.
          var f = 1 + PA[p] * C + PB[p] * S;
          if (f < 0) f = 0;
          f *= LUTN;
          var a = lin[m] * f;     fd[j] = L2S[a >= LUTN ? LUTN : a | 0];
          a = lin[m + 1] * f;     fd[j + 1] = L2S[a >= LUTN ? LUTN : a | 0];
          a = lin[m + 2] * f;     fd[j + 2] = L2S[a >= LUTN ? LUTN : a | 0];
        }
        ctx.putImageData(frame, 0, 0);
        drawn = 'polarizer';
      } else if (drawn !== mode) {
        ctx.putImageData(mode === 'dolp' ? dolpImg : mode === 'aolp' ? aolpImg : rgbImg, 0, 0);
        drawn = mode;
      }
    }

    /* curve plot */
    var PL = 34, PR = 8, PT = 8, PB = 24, PW = 320 - PL - PR, PH = 150 - PT - PB;
    var VMIN = 0.4, VMAX = 1.6;
    function xOf(t) { return PL + t / 180 * PW; }
    function yOf(v) { return PT + (VMAX - Math.min(VMAX, Math.max(VMIN, v))) / (VMAX - VMIN) * PH; }
    function brightness(t) { return 1 + selRho * Math.cos(2 * (t * RAD - selPhi)); }

    function drawGrid() {
      var g = '';
      [0.5, 1, 1.5].forEach(function (v) {
        var y = yOf(v).toFixed(1);
        g += '<line x1="' + PL + '" x2="' + (PL + PW) + '" y1="' + y + '" y2="' + y + '"' + (v === 1 ? ' class="base"' : '') + '/>';
        g += '<text x="' + (PL - 6) + '" y="' + (+y + 3.5) + '" text-anchor="end">' + v + '×</text>';
      });
      [0, 45, 90, 135, 180].forEach(function (t) {
        g += '<text x="' + xOf(t).toFixed(1) + '" y="' + (PT + PH + 16) + '" text-anchor="middle">' + t + '°</text>';
      });
      grid.innerHTML = g;
    }

    // Average the Stokes direction over a 5 x 5 window so one noisy pixel does not dominate.
    function selectPixel(x, y) {
      px = x; py = y;
      var sa = 0, sb = 0, n = 0;
      for (var yy = Math.max(0, y - 2); yy <= Math.min(H - 1, y + 2); yy++) {
        for (var xx = Math.max(0, x - 2); xx <= Math.min(W - 1, x + 2); xx++) {
          var k = yy * W + xx; sa += A[k]; sb += B[k]; n++;
        }
      }
      sa /= n; sb /= n;
      selRho = Math.sqrt(sa * sa + sb * sb);
      selPhi = 0.5 * Math.atan2(sb, sa);
      if (selPhi < 0) selPhi += Math.PI;

      var d = '';
      for (var t = 0; t <= 180; t += 2) {
        d += (t ? 'L' : 'M') + xOf(t).toFixed(1) + ' ' + yOf(brightness(t)).toFixed(1);
      }
      curveLine.setAttribute('d', d);
      readout.textContent = 'DoLP ' + selRho.toFixed(2) + '  ·  AoLP ' + Math.round(selPhi / RAD) % 180 + '°';
      probe.style.left = ((x + 0.5) / W * 100) + '%';
      probe.style.top = ((y + 0.5) / H * 100) + '%';
      updateMarker();
    }

    function updateMarker() {
      var x = xOf(theta).toFixed(1);
      nowLine.setAttribute('x1', x); nowLine.setAttribute('x2', x);
      nowLine.setAttribute('y1', PT); nowLine.setAttribute('y2', PT + PH);
      nowDot.setAttribute('cx', x);
      nowDot.setAttribute('cy', yOf(brightness(theta)).toFixed(1));
    }

    function setTheta(t) {
      theta = ((Math.round(t) % 180) + 180) % 180;
      slider.value = theta;
      thetaOut.textContent = theta + '°';
      dialAxis.style.transform = 'rotate(' + (-theta) + 'deg)';
      render();
      if (ready) updateMarker();
    }

    /* automatic sweep */
    var raf = 0, last = 0, acc = 0, SPEED = 120;  // degrees per second: one full brightness cycle every 1.5 s
    function tick(ts) {
      if (!last) last = ts;
      acc += Math.min(0.1, (ts - last) / 1000) * SPEED;
      last = ts;
      if (acc >= 1) { var step = Math.floor(acc); acc -= step; setTheta(theta + step); }
      raf = requestAnimationFrame(tick);
    }
    function startLoop() { if (raf || !ready) return; last = 0; raf = requestAnimationFrame(tick); }
    function stopLoop() { if (raf) cancelAnimationFrame(raf); raf = 0; }
    function setPlaying(p) {
      playing = p;
      playBtn.setAttribute('data-playing', String(p));
      playBtn.setAttribute('aria-label', p ? 'Pause the sweep' : 'Play the sweep');
      if (p && inView) startLoop(); else stopLoop();
    }
    setPlaying(playing);

    /* events */
    slider.addEventListener('input', function () { setPlaying(false); setTheta(+slider.value); });
    playBtn.addEventListener('click', function () { setPlaying(!playing); });
    boost.addEventListener('change', render);
    modeBtns.forEach(function (btn) {
      btn.addEventListener('click', function () {
        mode = btn.getAttribute('data-mode');
        modeBtns.forEach(function (b) { b.setAttribute('aria-pressed', String(b === btn)); });
        legends.forEach(function (lg) { lg.hidden = lg.getAttribute('data-for') !== mode; });
        boost.disabled = mode !== 'polarizer';
        boostLabel.classList.toggle('is-off', mode !== 'polarizer');
        render();
      });
    });
    canvas.addEventListener('click', function (e) {
      if (!ready) return;
      var r = canvas.getBoundingClientRect();
      var x = Math.floor((e.clientX - r.left) / r.width * W);
      var y = Math.floor((e.clientY - r.top) / r.height * H);
      selectPixel(Math.max(0, Math.min(W - 1, x)), Math.max(0, Math.min(H - 1, y)));
    });

    /* load when close to the viewport, animate only while visible */
    if ('IntersectionObserver' in window) {
      var started = false;
      new IntersectionObserver(function (entries) {
        if (!started && entries.some(function (e) { return e.isIntersecting; })) { started = true; init(); }
      }, { rootMargin: '600px 0px' }).observe(root);
      new IntersectionObserver(function (entries) {
        entries.forEach(function (e) { inView = e.isIntersecting; });
        if (inView && playing) startLoop(); else stopLoop();
      }, { threshold: 0.2 }).observe(root.querySelector('.viewer-stage'));
    } else {
      inView = true;
      init();
    }
  }
})();
