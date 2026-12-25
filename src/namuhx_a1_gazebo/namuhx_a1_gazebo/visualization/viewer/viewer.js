const find = (id) => document.getElementById(id);
const scene = find('scene');
const frame = find('frame');
const stop = find('stop');
const connection = find('connection');
const states = {
  idle: '대기 중', tracking: '이동 중', settling: '정차 확인 중',
  arrived: '도착', stopping: '정지 중', stopped: '정지', failed: '이동 실패',
};

let state;
let frameNumber;
let objectURL;
let sending = '';
let commandId = 0;

function canNavigate() {
  return state?.ready && state.live && frameNumber != null && !sending;
}

function updateControls() {
  scene.classList.toggle('ready', Boolean(canNavigate()));
  // A missing frame, stale telemetry or extra goal subscriber must not block Stop.
  // Let the service report availability even if the state request itself failed.
  stop.disabled = sending === 'stop';
}

function coordinates(point) {
  return point.map((value) => value.toFixed(2)).join(', ') + ' m';
}

function showMarker(id, coordinate) {
  const marker = find(id);
  marker.hidden = !coordinate;
  if (coordinate) {
    const [x, y] = coordinate;
    marker.style.left = `${50 - 100 * x / state.width_m}%`;
    marker.style.top = `${50 + 100 * y / state.height_m}%`;
  }
}

function pointAt(event) {
  const rect = scene.getBoundingClientRect();
  return [(0.5 - (event.clientX - rect.left) / rect.width) * state.width_m,
          ((event.clientY - rect.top) / rect.height - 0.5) * state.height_m];
}

function showFeedback(message, error = false) {
  const feedback = find('feedback');
  feedback.textContent = message;
  feedback.classList.toggle('error', error);
}

function clearFrame() {
  scene.classList.remove('has-frame');
  frameNumber = undefined;
  frame.removeAttribute('src');
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = undefined;
}

function render() {
  const live = state?.live && frameNumber != null;
  connection.classList.toggle('live', Boolean(live));
  connection.lastElementChild.textContent = !state ? '연결 끊김' : live ? '실시간' : '카메라 대기 중';
  const mission = state?.mission;
  const target = mission?.target;
  find('phase').textContent = !state ? '연결 끊김' : states[mission?.state] || 'Nav2 연결 중';
  const [x, y] = state?.position || [];
  find('robot-x').textContent = x === undefined ? '—' : x.toFixed(2);
  find('robot-y').textContent = y === undefined ? '—' : y.toFixed(2);
  find('destination').textContent = target ? coordinates(target) : '—';
  showMarker('robot', live && state.position);
  showMarker('goal', live && target);
  updateControls();
}

async function update() {
  try {
    const response = await fetch('/api/state', {signal: AbortSignal.timeout(2500)});
    if (!response.ok) throw new Error('State unavailable');
    state = await response.json();
    if (!state.live) {
      clearFrame();
    } else if (state.frame != null && state.frame !== frameNumber) {
      const image = await fetch(`/frame.jpg?${state.frame}`, {signal: AbortSignal.timeout(2500)});
      if (!image.ok) throw new Error('Image unavailable');
      const next = URL.createObjectURL(await image.blob());
      frame.src = next;
      if (objectURL) URL.revokeObjectURL(objectURL);
      objectURL = next;
      frameNumber = state.frame;
      scene.classList.add('has-frame');
    }
  } catch {
    state = undefined;
    clearFrame();
  } finally {
    render();
    setTimeout(update, 300);
  }
}

async function command(action, body) {
  if (sending === 'stop' || (action === 'goal' && !canNavigate())) return;
  const id = ++commandId;
  sending = action;
  showFeedback(action === 'goal' ? '목표를 전송하고 있습니다.' : '정지를 요청하고 있습니다.');
  updateControls();
  try {
    const response = await fetch(`/api/${action}`, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body), signal: AbortSignal.timeout(4500),
    });
    const data = await response.json();
    if (id !== commandId) return;
    if (!response.ok) throw new Error(data.error || '요청을 처리하지 못했습니다.');
    showFeedback(action === 'goal' ? '목표를 전송했습니다.' : '정지를 요청했습니다.');
  } catch (error) {
    if (id === commandId) showFeedback(error.message, true);
  } finally {
    if (id === commandId) {
      sending = '';
      updateControls();
    }
  }
}

scene.addEventListener('pointermove', (event) => {
  if (state?.live) find('cursor').textContent = coordinates(pointAt(event));
});
scene.addEventListener('pointerleave', () => { find('cursor').textContent = '좌표 단위 · m'; });
scene.addEventListener('click', (event) => {
  if (!canNavigate()) return;
  const [x, y] = pointAt(event);
  command('goal', {x, y});
});
stop.addEventListener('click', () => command('stop', {}));
update();
