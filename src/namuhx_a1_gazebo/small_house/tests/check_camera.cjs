// Optional browser logic check. Run with Node 18+ from a source checkout.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');

test('camera allows Stop while navigation is unavailable and blocks duplicate clicks', async () => {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, {
          classList: {toggle() {}, remove() {}}, lastElementChild: {}, style: {},
          removeAttribute() {},
          addEventListener(name, fn) { this[name] = fn; },
        });
      }
      return elements.get(id);
    },
  };
  let commands = 0;
  let complete;
  const fetch = async url => {
    if (url === '/api/state') {
      return {ok: true, json: async () => ({
        ready: false, stop_ready: true, live: false, mission: {state: 'stopping'},
      })};
    }
    assert.equal(url, '/api/stop');
    commands++;
    return new Promise(resolve => { complete = resolve; });
  };
  const script = fs.readFileSync(path.join(process.env.A1_PACKAGE_DIR || path.join(__dirname, '../../namuhx_a1_gazebo'), 'visualization/viewer/viewer.js'), 'utf8');
  vm.runInNewContext(script, {document, fetch, AbortSignal, setTimeout() {}});
  await new Promise(resolve => setImmediate(resolve));
  const stop = elements.get('stop');
  assert.equal(elements.get('phase').textContent, '정지 중');
  assert.equal(stop.disabled, false);
  elements.get('scene').click({});
  assert.equal(commands, 0);
  const pending = stop.click();
  assert.equal(stop.disabled, true);
  await stop.click();
  assert.equal(commands, 1);
  complete({ok: true, json: async () => ({stop_requested: true, stopped: false})});
  await pending;
  assert.equal(stop.disabled, false);
  assert.match(elements.get('feedback').textContent, /정지를 요청/);
});
