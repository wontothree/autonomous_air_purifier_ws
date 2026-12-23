const el = (id) => document.getElementById(id);
function writeText(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

const phases = {
  idle: '목표 대기', tracking: '이동 중', settling: '정차 확인 중',
  arrived: '도착', stopping: '정지 중', stopped: '정지', failed: '주행 실패',
};

function xy(point) {
  if (!Array.isArray(point) || !Number.isFinite(point[0]) || !Number.isFinite(point[1])) return '—';
  return point.slice(0, 2).map(v => Math.abs(v) < .005 ? '0.00' : v.toFixed(2)).join(', ') + ' m';
}

function paintTracking(data) {
  const online = Boolean(data?.connected);
  const status = online ? data.status : null;
  const connection = el('connection');
  connection.classList.toggle('live', online && data.ready);
  writeText(connection, online ? (data.ready ? '실시간' : '준비 중') : data ? '연결 대기' : '재연결 중');
  const phase = el('phase');
  phase.dataset.state = status?.state || '';
  writeText(phase, !online ? '상태 미확인' : phases[status?.state] || '상태 확인 중');
  writeText(el('location'), xy(online && data.position));
  writeText(el('target'), xy(status?.target));

  const feedback = el('action-feedback');
  const failed = status?.state === 'failed';
  feedback.classList.toggle('error', !online || failed || Boolean(data?.feedback_error));
  const detail = failed ? status.detail || '주행에 실패했습니다. 다른 목표점을 선택하세요.' : status?.detail;
  const message = data?.feedback_error ? data.feedback : detail || data?.feedback;
  writeText(feedback, !online ? '연결을 기다리고 있습니다. 로봇 상태를 확인할 수 없습니다.' :
    message || (!data.ready && !status?.busy ? '주행을 준비하고 있습니다.' : ''));
}

// Switching presets leaves the collision overlay independent.
const presets = {
  normal: [], lidar: ['lidar'], amcl: ['amcl'],
  plan: ['plan', 'costmap'], mppi: ['plan', 'local_costmap', 'mppi'],
};
const algorithmLayers = [...new Set(Object.values(presets).flat())];
const layerLegend = {
  lidar: [['전방', '#42e0fe'], ['후방', '#fd83cb']],
  amcl: [['위치 후보', '#f4bf4c'], ['추정 위치와 오차', '#f04939'], ['95% 타원', '#7e41e6']],
  plan: [['A* 전역 경로', '#2f8cff']],
  costmap: [['전역 비용', 'linear-gradient(90deg,#ffac45,#f24034)']],
  local_costmap: [['지역 비용', 'linear-gradient(90deg,#2ce4d8,#ff417e)']],
  mppi: [['후보', '#ba77fb'], ['최적 궤적', '#68fa71']],
  guard: [['로봇 외곽', '#eff4f7'], ['충돌 감시 개입', '#ff5c43']],
};
const stateNames = {live: '표시', waiting: '대기', off: '꺼짐', error: '오류'};
const modeButtons = document.querySelectorAll('[data-preset]');
const layerChecks = document.querySelectorAll('[data-layer]');
let layerSnapshot;
let layerRevision = 0;
let changingLayers = false;
let layerFailure = '';
let legendKey;

function paintLegend(layers) {
  const active = Object.keys(layerLegend).filter(key => layers[key]);
  const key = active.join(',');
  if (key === legendKey) return;
  legendKey = key;
  el('layer-legend').replaceChildren(...active.flatMap(name => layerLegend[name]).map(([label, color]) => {
    const item = document.createElement('span');
    const swatch = document.createElement('i');
    swatch.style.background = color;
    item.append(swatch, label);
    return item;
  }));
}

function paintLayers() {
  const {layers, layer_state: states, layer_error: error} = layerSnapshot || {};
  const ready = Boolean(layers && states);
  el('presets').disabled = el('layers').disabled = !ready || changingLayers;
  let currentMode = ready ? '사용자 설정' : '';
  for (const button of modeButtons) {
    const keys = presets[button.dataset.preset];
    const selected = ready && algorithmLayers.every(key => layers[key] === keys.includes(key));
    button.setAttribute('aria-pressed', String(selected));
    if (selected) currentMode = button.textContent;
  }
  writeText(el('mode-name'), currentMode);
  for (const input of layerChecks) {
    const key = input.dataset.layer;
    const state = states?.[key];
    const badge = input.nextElementSibling;
    input.checked = Boolean(layers?.[key]);
    badge.dataset.state = state || '';
    writeText(badge, stateNames[state] || '—');
  }
  paintLegend(layers || {});
  const feedback = el('layer-feedback');
  feedback.classList.toggle('error', Boolean(layerFailure || error));
  const pathWaiting = states?.plan === 'waiting' || states?.mppi === 'waiting';
  const hint = pathWaiting ? '주행 중 경로와 궤적 데이터가 도착하면 표시됩니다.' : '';
  writeText(feedback, !ready ? '시뮬레이터 연결 후 레이어를 선택할 수 있습니다.' :
    changingLayers ? '레이어 변경 중…' : layerFailure || error || hint);
}

async function changeLayers(changes) {
  if (changingLayers || !layerSnapshot) return;
  changingLayers = true;
  layerFailure = '';
  paintLayers();
  try {
    const response = await fetch('/api/tracking/layers', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(changes), signal: AbortSignal.timeout(15000),
    });
    const data = await response.json();
    if (!response.ok || !data.layers || !data.layer_state) {
      layerFailure = data.error || data.layer_error || '레이어를 변경할 수 없습니다.';
    } else if (layerSnapshot) {
      layerSnapshot = data;
    }
  } catch {
    layerFailure = '응답을 받지 못했습니다. 표시 상태를 확인한 뒤 다시 선택하세요.';
  } finally {
    // A poll started before this acknowledgement may still carry the previous settings.
    layerRevision++;
    changingLayers = false;
    paintLayers();
  }
}

for (const button of modeButtons) {
  button.addEventListener('click', () => {
    const keys = presets[button.dataset.preset];
    changeLayers(Object.fromEntries(algorithmLayers.map(key => [key, keys.includes(key)])));
  });
}
for (const input of layerChecks) {
  input.addEventListener('change', () => changeLayers({[input.dataset.layer]: input.checked}));
}

async function update() {
  const revision = layerRevision;
  try {
    const response = await fetch('/api/tracking', {signal: AbortSignal.timeout(3500), cache: 'no-store'});
    if (!response.ok) throw new Error('Tracking feed unavailable');
    const data = await response.json();
    paintTracking(data);
    if (!data.connected || (!changingLayers && revision === layerRevision)) {
      layerSnapshot = data.connected ? data : null;
      paintLayers();
    }
  } catch {
    paintTracking(null);
    layerSnapshot = null;
    paintLayers();
  } finally {
    setTimeout(update, 450);
  }
}

// The stop request must remain available even when telemetry or a layer request stalls.
const stopButton = el('stop-tracking');
let clearNotice;
stopButton.addEventListener('click', async () => {
  const notice = el('stop-feedback');
  clearTimeout(clearNotice);
  stopButton.disabled = true;
  notice.classList.remove('error');
  writeText(notice, '정지 요청 중…');
  try {
    const response = await fetch('/api/tracking/stop', {method: 'POST', signal: AbortSignal.timeout(5000)});
    if (!response.ok) {
      const result = await response.json();
      notice.classList.add('error');
      writeText(notice, result.error || '정지를 요청하지 못했습니다. 다시 시도하세요.');
    } else {
      writeText(notice, '정지 요청을 보냈습니다.');
    }
  } catch {
    notice.classList.add('error');
    writeText(notice, '정지 응답을 받지 못했습니다. 상태를 확인하고 다시 시도하세요.');
  } finally {
    stopButton.disabled = false;
    clearNotice = setTimeout(() => writeText(notice, ''), notice.classList.contains('error') ? 8000 : 2000);
  }
});

update();
