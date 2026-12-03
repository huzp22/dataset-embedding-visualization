'use strict';

const $ = id => document.getElementById(id);
const levels = {scene: ['Scene', 'scene'], actions: ['Action', 'action'], subtasks: ['Subtask', 'subtask']};
const requestedLevel = new URLSearchParams(location.search).get('level');
const level = Object.hasOwn(levels, requestedLevel) ? requestedLevel : 'scene';
const [levelName, folderPrefix] = levels[level];
const dataFolder = folderPrefix + '-points-data/';
$('label-level').value = level;
$('title').textContent = levelName + ' 原始点与覆盖边界';
document.title = $('title').textContent;
$('label-level').onchange = () => {
  const url = new URL(location.href);
  url.searchParams.set('level', $('label-level').value);
  location.assign(url);
};
const palette = ['#64caff','#ff9988','#a8ec73','#ffd168','#ae95ff','#ff83bf','#5dd7c4','#e7ee85',
  '#7b9aff','#e4b994','#97d2a9','#d093fb','#6de7f5','#faad48','#cad8ef','#ec718d'];
const integer = new Intl.NumberFormat('zh-CN');
const pointLayer = $('points');
const chart = $('overlay');
const overlay = chart.getContext('2d');
const gl = pointLayer.getContext('webgl');
const fallback = gl ? null : pointLayer.getContext('2d');
const view = {zoom: 1, x: 0, y: 0};
const cache = new Map();
let map, method, visible, buttons, drag, highlight = null, pinned = null, selected = null;
let frame = 0, activeLoad = 0, loading = false, sampleRequest, videoUrl;
let program, offsetPosition, scalePosition, markerSize, colorPosition;

function element(tag, value) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  return node;
}

function initGraphics() {
  if (!gl) return;
  function shader(type, source) {
    const result = gl.createShader(type);
    gl.shaderSource(result, source);
    gl.compileShader(result);
    if (!gl.getShaderParameter(result, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(result));
    return result;
  }
  program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER,
    'attribute vec2 p; uniform vec2 s,o; uniform float z; void main(){gl_Position=vec4((p-.5)*s+o,0.,1.);gl_PointSize=z;}'));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER,
    'precision mediump float; uniform vec4 c; void main(){gl_FragColor=c;}'));
  gl.bindAttribLocation(program, 0, 'p');
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.enableVertexAttribArray(0);
  gl.enable(gl.BLEND);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  offsetPosition = gl.getUniformLocation(program, 'o');
  scalePosition = gl.getUniformLocation(program, 's');
  markerSize = gl.getUniformLocation(program, 'z');
  colorPosition = gl.getUniformLocation(program, 'c');
}

function fit() {
  const {width, height} = chart.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  for (const canvas of [pointLayer, chart]) {
    const w = Math.round(width * dpr), h = Math.round(height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  }
  return {width, height, dpr, side: Math.min(width, height) * view.zoom,
    cx: width / 2 + view.x, cy: height / 2 + view.y};
}

function records() {
  return map.methods[method];
}

function coordinate(x, y, geometry) {
  return [
    geometry.cx + (x - .5) * geometry.side,
    geometry.cy - (y - .5) * geometry.side,
  ];
}

function paintPoints(geometry) {
  const focus = highlight ?? pinned;
  const {width, height, dpr, side} = geometry;
  if (!width || !height) return;
  const baseAlpha = .075 * Math.min(1, Math.sqrt(825000 / map.total));
  if (gl) {
    gl.viewport(0, 0, pointLayer.width, pointLayer.height);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!$('show-points').checked) return;
    gl.uniform2f(offsetPosition, 2 * view.x / width, -2 * view.y / height);
    gl.uniform2f(scalePosition, 2 * side / width, 2 * side / height);
    gl.uniform1f(markerSize, Math.max(1, dpr * Math.min(2.5, view.zoom ** .27)));
    records().forEach((dataset, index) => {
      const entry = cache.get(dataset.file);
      if (!visible.has(index) || !entry?.buffer) return;
      const hex = parseInt(palette[index].slice(1), 16);
      const alpha = focus === null ? baseAlpha : focus === index ? .43 : .028;
      gl.uniform4f(colorPosition, (hex >> 16) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255, alpha);
      gl.bindBuffer(gl.ARRAY_BUFFER, entry.buffer);
      gl.vertexAttribPointer(0, 2, gl.UNSIGNED_SHORT, true, 8, 0);
      gl.drawArrays(gl.POINTS, 0, dataset.count);
    });
    return;
  }
  fallback.setTransform(dpr, 0, 0, dpr, 0, 0);
  fallback.clearRect(0, 0, width, height);
  if (!$('show-points').checked) return;
  const px = Math.min(2, view.zoom ** .24);
  records().forEach((dataset, index) => {
    const words = cache.get(dataset.file)?.words;
    if (!visible.has(index) || !words) return;
    fallback.fillStyle = palette[index];
    fallback.globalAlpha = focus === null ? baseAlpha : focus === index ? .43 : .028;
    for (let i = 0; i < words.length; i += 4) {
      const x = geometry.cx + (words[i] / 65535 - .5) * side;
      const y = geometry.cy - (words[i+1] / 65535 - .5) * side;
      if (x >= 0 && x < width && y >= 0 && y < height) fallback.fillRect(x, y, px, px);
    }
  });
  fallback.globalAlpha = 1;
}

function paintOverlay(geometry) {
  const focus = highlight ?? pinned;
  const {width, height, dpr} = geometry;
  overlay.setTransform(dpr, 0, 0, dpr, 0, 0);
  overlay.clearRect(0, 0, width, height);
  if ($('show-contours').checked) {
    const order = [...visible].sort((a,b) => Number(a === focus) - Number(b === focus));
    for (const index of order) {
      overlay.strokeStyle = palette[index];
      overlay.lineWidth = focus === index ? 1.9 : 1.1;
      overlay.globalAlpha = focus === null ? .78 : focus === index ? 1 : .16;
      overlay.beginPath();
      for (const line of records()[index].contours) {
        overlay.moveTo(...coordinate(...line[0], geometry));
        for (let i = 1; i < line.length; i++) overlay.lineTo(...coordinate(...line[i], geometry));
      }
      overlay.stroke();
    }
    overlay.globalAlpha = 1;
  }
  if (selected && visible.has(selected.dataset)) {
    const [x, y] = coordinate(selected.x, selected.y, geometry);
    overlay.beginPath();
    overlay.arc(x, y, 6, 0, Math.PI * 2);
    overlay.strokeStyle = '#fff';
    overlay.lineWidth = 1.5;
    overlay.stroke();
  }
}

function redraw() {
  if (frame || !map) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    const geometry = fit();
    paintPoints(geometry);
    paintOverlay(geometry);
    $('zoom-out').disabled = view.zoom === 1;
    $('zoom-in').disabled = view.zoom === 32;
    chart.style.touchAction = view.zoom > 1 ? 'none' : 'pan-y';
  });
}

function updateStatus() {
  const selectedData = records().filter((_, index) => visible.has(index));
  const total = selectedData.reduce((sum, d) => sum + d.count, 0);
  const loaded = selectedData.filter(d => cache.has(d.file)).reduce((sum, d) => sum + d.count, 0);
  const status = $('status');
  const text = visible.size + ' / ' + records().length + ' 个数据集 · ';
  if (loaded === total) {
    status.textContent = text + integer.format(total) + ' 个真实点';
  } else {
    status.textContent = text + integer.format(loaded) + ' / ' + integer.format(total) +
      (loading ? ' 个点已载入' : ' 个点可用');
    if (!loading) {
      const retry = element('button', '重试载入');
      retry.onclick = loadPoints;
      status.append(' ', retry);
    }
  }
}

async function loadPoints() {
  const batch = ++activeLoad;
  loading = true;
  updateStatus();
  const pending = records().filter(dataset => !cache.has(dataset.file));
  async function next() {
    while (pending.length && batch === activeLoad) {
      const dataset = pending.shift();
      try {
        const response = await fetch(dataFolder + dataset.file);
        if (!response.ok) throw new Error('HTTP ' + response.status);
        const data = await response.arrayBuffer();
        if (data.byteLength !== dataset.count * 8) throw new Error('数据长度异常');
        if (cache.has(dataset.file)) continue;
        const buffer = gl?.createBuffer();
        if (gl) {
          gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
          gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        }
        cache.set(dataset.file, {buffer, words: new Uint16Array(data), ids: new DataView(data)});
        redraw();
      } catch (error) {
        console.warn(dataset.name, error.message);
      }
      updateStatus();
    }
  }
  await Promise.all(Array.from({length: 6}, next));
  if (batch === activeLoad) {
    loading = false;
    updateStatus();
  }
}

function zoom(multiplier, x = 0, y = 0) {
  const next = Math.min(32, Math.max(1, view.zoom * multiplier));
  if (next === 1) {
    reset();
    return;
  }
  const ratio = next / view.zoom;
  view.x = x + (view.x - x) * ratio;
  view.y = y + (view.y - y) * ratio;
  view.zoom = next;
  redraw();
}

function reset() {
  Object.assign(view, {zoom: 1, x: 0, y: 0});
  redraw();
}

function nearest(x, y) {
  const geometry = fit();
  const u = (x - geometry.cx) / geometry.side + .5;
  const v = (.5 - (y - geometry.cy) / geometry.side);
  let distance = (8 / geometry.side) ** 2;
  let match = null;
  records().forEach((dataset, index) => {
    if (!visible.has(index)) return;
    const entry = cache.get(dataset.file);
    if (!entry) return;
    const {words, ids} = entry;
    for (let i = 0; i < words.length; i += 4) {
      const xpoint = words[i] / 65535, ypoint = words[i+1] / 65535;
      const d = (xpoint - u) ** 2 + (ypoint - v) ** 2;
      if (d < distance) {
        distance = d;
        match = {x: xpoint, y: ypoint, id: ids.getUint32(i*2+4, true), dataset: index, name: dataset.name};
      }
    }
  });
  return match;
}

async function api(path, point, signal) {
  const query = new URLSearchParams({dataset: point.name, id: point.id, level});
  const response = await fetch('api/' + path + '?' + query, {signal});
  if (!response.ok) throw new Error('HTTP ' + response.status);
  return response;
}

function clearVideo() {
  const video = $('video');
  video.pause();
  video.hidden = true;
  video.removeAttribute('src');
  if (videoUrl) URL.revokeObjectURL(videoUrl);
  videoUrl = null;
  $('video-status').textContent = '';
}

async function select(point) {
  sampleRequest?.abort();
  clearVideo();
  selected = point;
  $('play').hidden = true;
  $('sample-count').textContent = '';
  redraw();
  if (!point) {
    $('sample-title').textContent = '标注样例';
    $('sample-text').textContent = '放大后点击一个点，查看对应的原始描述。';
    return;
  }
  const controller = sampleRequest = new AbortController();
  $('sample-title').textContent = point.name;
  $('sample-text').textContent = '正在读取描述…';
  try {
    const response = await api(level === 'scene' ? 'scene-label' : 'annotation-label', point, controller.signal);
    const row = await response.json();
    if (controller.signal.aborted) return;
    $('sample-text').textContent = row.label;
    $('sample-count').textContent = '在该数据集出现 ' + integer.format(row.occurrences) + ' 次';
    $('play').hidden = false;
  } catch (error) {
    if (!controller.signal.aborted) $('sample-text').textContent = '暂时无法读取此描述，可重新点选。';
  }
}

$('play').onclick = async () => {
  const point = selected;
  if (!point) return;
  clearVideo();
  $('video-status').textContent = '正在准备视频…';
  try {
    const response = await api('clip', point, sampleRequest.signal);
    if (!response.headers.get('content-type')?.startsWith('video/')) throw new Error('视频服务暂不可用');
    const blob = await response.blob();
    if (selected !== point) return;
    const video = $('video');
    videoUrl = URL.createObjectURL(blob);
    video.src = videoUrl;
    video.hidden = false;
    $('video-status').textContent = '';
    video.play().catch(() => {});
  } catch (error) {
    if (selected === point) $('video-status').textContent = '视频暂时无法读取，可重试。';
  }
};

function showCoverage() {
  const grid = $('coverage-grid');
  const tiles = records().map((row, index) => {
    const button = element('button');
    button.type = 'button';
    button.setAttribute('aria-label', '高亮 ' + row.name + ' 的覆盖区');
    const title = element('strong', row.name);
    title.title = row.name;
    title.style.color = palette[index];
    const canvas = element('canvas');
    canvas.setAttribute('aria-hidden', 'true');
    button.append(title, canvas, element('small', integer.format(row.count) + ' 个样本'));
    button.onclick = () => {
      pinned = pinned === index ? null : index;
      if (pinned !== null) visible.add(pinned);
      updateLegend();
      $('viewport').scrollIntoView({block: 'nearest'});
    };
    return {button, canvas};
  });
  grid.replaceChildren(...tiles.map(tile => tile.button));
  const render = () => tiles.forEach(({canvas}, index) => {
    const {width, height} = canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const g = {cx:width/2, cy:height/2, side:Math.min(width,height) * .98};
    ctx.beginPath();
    for (const line of records()[index].contours) {
      ctx.moveTo(...coordinate(...line[0], g));
      for (const point of line.slice(1)) ctx.lineTo(...coordinate(...point, g));
      ctx.closePath();
    }
    ctx.fillStyle = palette[index] + '32';
    ctx.strokeStyle = palette[index];
    ctx.lineWidth = .85;
    ctx.fill('evenodd');
    ctx.stroke();
  });
  const observer = new ResizeObserver(render);
  observer.observe(grid);
  return render;
}

function updateLegend() {
  buttons.forEach((button, index) => {
    button.setAttribute('aria-pressed', String(visible.has(index)));
  });
  Array.from($('coverage-grid').children).forEach((tile,index) => {
    tile.setAttribute('aria-pressed', String(index === pinned));
  });
  updateStatus();
  redraw();
}

async function main() {
  try {
    const response = await fetch(dataFolder + 'map.json');
    if (!response.ok) throw new Error('HTTP ' + response.status);
    map = await response.json();
    initGraphics();
    for (const key of Object.keys(map.methods)) {
      const label = key === 'umap' ? '共享 UMAP' : '共享 PCA';
      $('layout').append(new Option(label, key));
    }
    method = map.defaultMethod || Object.keys(map.methods)[0];
    $('layout').value = method;
    visible = new Set(records().keys());
    buttons = records().map((dataset, index) => {
      const button = element('button', dataset.name);
      button.type = 'button';
      button.title = dataset.name + ' · ' + integer.format(dataset.count) + ' 条去重描述';
      const spot = element('i');
      spot.className = 'swatch';
      spot.style.backgroundColor = palette[index];
      spot.setAttribute('aria-hidden', 'true');
      button.prepend(spot);
      $('legend').append(button);
      button.onpointerenter = () => {highlight = visible.has(index) ? index : null; redraw();};
      button.onpointerleave = () => {highlight = null; redraw();};
      button.onclick = () => {
        if (visible.has(index)) {
          visible.delete(index);
          if (pinned === index) pinned = null;
          if (selected?.dataset === index) select(null);
        } else {
          visible.add(index);
        }
        highlight = null;
        updateLegend();
      };
      return button;
    });
    const redrawCoverage = showCoverage();
    $('layout').onchange = () => {
      method = $('layout').value;
      select(null);
      reset();
      redrawCoverage();
      loadPoints();
    };
    $('show-all').onclick = () => {visible = new Set(records().keys()); highlight = null; pinned = null; updateLegend();};
    for (const id of ['show-points','show-contours']) $(id).onchange = redraw;
    $('zoom-in').onclick = () => zoom(1.42);
    $('zoom-out').onclick = () => zoom(1 / 1.42);
    $('reset').onclick = reset;
    chart.onwheel = event => {
      event.preventDefault();
      const rect = chart.getBoundingClientRect();
      zoom(event.deltaY < 0 ? 1.2 : 1 / 1.2, event.clientX - rect.left - rect.width / 2,
        event.clientY - rect.top - rect.height / 2);
    };
    chart.onpointerdown = event => {
      if (event.button !== 0) return;
      drag = {x: event.clientX, y: event.clientY, tx: view.x, ty: view.y, moved: false};
      chart.setPointerCapture(event.pointerId);
    };
    chart.onpointermove = event => {
      if (!drag) return;
      const x = event.clientX - drag.x, y = event.clientY - drag.y;
      drag.moved ||= Math.abs(x) + Math.abs(y) > 4;
      if (!drag.moved) return;
      view.x = drag.tx + x;
      view.y = drag.ty + y;
      redraw();
    };
    chart.onpointerup = event => {
      if (drag && !drag.moved) {
        const rect = chart.getBoundingClientRect();
        const point = nearest(event.clientX - rect.left, event.clientY - rect.top);
        if (point) select(point);
      }
      drag = null;
    };
    chart.onpointercancel = () => {drag = null;};
    chart.onkeydown = event => {
      if (event.key !== 'Enter') return;
      const rect = chart.getBoundingClientRect();
      const point = nearest(rect.width / 2, rect.height / 2);
      if (point) select(point);
    };
    new ResizeObserver(redraw).observe($('viewport'));
    updateLegend();
    loadPoints();
  } catch (error) {
    $('status').textContent = '地图数据加载失败';
    console.error(error);
  }
}

main();
