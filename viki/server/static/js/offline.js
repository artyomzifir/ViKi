// Offline tab — drives the durable offline workflows exposed by
// /api/offline: articulated retarget, photographic recipe, photographic
// render and trajectory export. The form builds the same canonical request
// the CLI produces; the server normalizes it, pins inputs and enqueues a job.
// No stage algorithm runs in the browser or in the FastAPI process.
import { api, log } from './core.js';
import { esc, prettyId } from './episodes.js';

const OPERATIONS = [
  'articulated_retarget',
  'photographic_recipe',
  'photographic_render',
  'trajectory_export',
];

const TERMINAL = new Set(['done', 'error', 'cancelled', 'interrupted']);
const CAN_RETRY = new Set(['error', 'cancelled', 'interrupted']);
const STORE_KEY = 'viki-offline-v1';

let root = null;
let timer = 0;
let state = {
  dataset: '',
  episode: null,
  options: null,
  capabilities: [],
  methods: [],
  jobs: [],
  health: null,
  selectedJob: null,
  savedEpisode: '',
  detailSig: '',
  detailGeneration: 0,
  detailBusy: false,
  busy: false,
};

function savedState() {
  try { return JSON.parse(localStorage.getItem(STORE_KEY) || '{}') || {}; }
  catch { return {}; }
}
function persist(patch) {
  try { localStorage.setItem(STORE_KEY, JSON.stringify({ ...savedState(), ...patch })); }
  catch { /* storage disabled: the panel still works */ }
}

// ── small DOM helpers ─────────────────────────────────────────────────────

function el(role) {
  return root?.querySelector(`[data-role="${role}"]`);
}
function cfgEl(key) {
  return root?.querySelector(`[data-cfg="${key}"]`);
}
function escAttr(v) {
  return esc(v);
}
function section(title, body, open = false) {
  return `<section class="calib-sec">
    ${open ? `<details open><summary class="calib-sec-title">${title}</summary>${body}</details>`
      : `<div class="calib-sec-title">${title}</div>${body}`}
  </section>`;
}
function row(label, inner, hint = '') {
  return `<div class="cfg-row"><label>${label}</label>${inner}</div>`
    + (hint ? `<div class="hint">${hint}</div>` : '');
}
function textField(key, label, placeholder = '', hint = '', list = '') {
  return row(label, `<input data-cfg="${key}" placeholder="${escAttr(placeholder)}"
    ${list ? `list="${list}"` : ''}>`, hint);
}
function numberField(key, label, value, step = 'any', hint = '') {
  return row(label, `<input type="number" data-cfg="${key}" step="${step}"
    value="${escAttr(value)}">`, hint);
}
function checkboxField(key, label, checked, hint = '') {
  return row(label, `<input type="checkbox" data-cfg="${key}" ${checked ? 'checked' : ''}>`, hint);
}
function vecRow(key, label, values, unit = 'm', step = 0.001) {
  const axes = ['x', 'y', 'z'];
  return `<div class="ret-vector"><span>${label} <i>${unit}</i></span>
    ${axes.map((axis, i) => `<label>${axis}<input type="number" data-cfg="${key}"
      data-idx="${i}" value="${escAttr(values?.[i] ?? 0)}" step="${step}"></label>`).join('')}</div>`;
}
function badge(status) {
  const cls = status === 'reviewed' ? 'ok' : status === 'experimental' ? 'warn' : '';
  return `<span class="badge ${cls}" title="registry status: ${escAttr(status)}">${esc(status)}</span>`;
}
function options(rows, valueKey, labelFn, selected = '') {
  return rows.map(item => {
    const value = typeof item === 'string' ? item : item[valueKey];
    const label = typeof item === 'string' ? item : labelFn(item);
    return `<option value="${escAttr(value)}" ${String(value) === String(selected) ? 'selected' : ''}>${esc(label)}</option>`;
  }).join('');
}
function emptyOption(label = '— none —', selected = true) {
  return `<option value="" ${selected ? 'selected' : ''}>${esc(label)}</option>`;
}
function deepGet(obj, path) {
  return path.split('.').reduce((acc, key) => (acc == null ? acc : acc[key]), obj);
}
function episodeLabel(ep) {
  return `${prettyId(ep.id)}${ep.task ? ' · ' + ep.task : ''}`;
}
function cameraIds() {
  const cams = state.options?.captured_cameras || [];
  return cams.map(c => (typeof c === 'string' ? c : c.id || c.camera_id)).filter(Boolean);
}
// Cameras in a photographic session are not only the captured ones: a preset
// may carry a reserved camera's background that the capture list omits.
function recipeCameras() {
  const seen = new Set();
  const out = [];
  const add = id => {
    if (id && !seen.has(String(id))) { seen.add(String(id)); out.push(String(id)); }
  };
  cameraIds().forEach(add);
  for (const preset of state.options?.normalization_presets || []) {
    if (preset.operation !== 'photographic_recipe') continue;
    for (const camera of Object.keys(preset.config?.backgrounds || {})) add(camera);
  }
  for (const run of state.options?.background_runs || []) add(run.camera_id);
  return out;
}
function recipeCameraIds() {
  const ids = new Set(recipeCameras());
  for (const run of state.options?.background_runs || []) {
    if (run.camera_id) ids.add(String(run.camera_id));
  }
  return [...ids];
}
function backgroundOptions(camera, backgrounds, selected = '') {
  const rows = backgrounds.filter(run => !run.camera_id || String(run.camera_id) === String(camera));
  const options = rows.map(run => {
    const stateText = run.freshness?.state || run.state || '';
    const invalid = run.state !== 'done'
      || (run.freshness?.state && run.freshness.state !== 'current');
    return `<option value="${escAttr(run.run_id)}" ${String(run.run_id) === String(selected) ? 'selected' : ''}
      ${invalid ? 'disabled' : ''}>${esc(run.run_id)}${run.camera_id ? ' · ' + esc(run.camera_id) : ''}
      ${stateText ? ' · ' + esc(stateText) : ''}${invalid ? ' · unavailable' : ''}</option>`;
  }).join('');
  const known = rows.some(run => String(run.run_id) === String(selected)) || !selected;
  return emptyOption('— background revision —', !selected)
    + options
    + (!known ? `<option value="${escAttr(selected)}" selected>${esc(selected)} · preset</option>` : '');
}
function currentOperation() {
  return el('operation')?.value || OPERATIONS[0];
}
function capability(kind) {
  return state.capabilities.find(row => row.kind === kind) || null;
}
function methodInfo(name) {
  return state.methods.find(row => row.method === name) || null;
}

// ── shell ────────────────────────────────────────────────────────────────

function shell() {
  return `
    <aside class="ret-runcol offline-left">
      <div class="calib-sec-title">1 · Episode</div>
      <div class="cfg-row"><label>Dataset</label><select data-role="dataset"></select></div>
      <div class="cfg-row"><label>Episode</label><select data-role="episode"></select></div>
      <button data-role="refresh">⟳ Refresh options</button>
      <div class="hint" data-role="ep-meta">Select an episode.</div>

      <div class="calib-sec-title">2 · Operation</div>
      <select data-role="operation"></select>
      <div class="hint" data-role="op-meta">Capabilities are read from the server registry.</div>
      <div class="cfg-row"><label>Plan name</label><input data-role="plan-name" placeholder="plan-name"></div>
      <div class="hint">A named plan keeps earlier runs addressable.</div>

      <div class="calib-sec-title">Workers</div>
      <div class="hint" data-role="health">checking cpu / gpu workers…</div>

      <div class="offline-actions">
        <button data-role="check">Check request</button>
        <button class="primary" data-role="submit">Queue job</button>
      </div>
      <div class="hint offline-error" data-role="error"></div>
    </aside>

    <section class="offline-form" data-role="form"></section>

    <aside class="ret-side offline-side">
      <div class="calib-sec-title">3 · Queue</div>
      <div data-role="jobs" class="scene-jobs"><div class="hint">no jobs loaded</div></div>
      <div class="calib-sec-title">4 · Result</div>
      <div data-role="detail" class="hint">Completed jobs show validation metrics, tracking metrics and artifact links.</div>
    </aside>`;
}

function attachShell() {
  el('dataset').addEventListener('change', () => loadEpisodes().catch(showError));
  el('episode').addEventListener('change', () => selectEpisode().catch(showError));
  el('refresh').addEventListener('click', () => loadOptions().catch(showError));
  el('operation').addEventListener('change', () => {
    persist({ operation: currentOperation() });
    renderForm();
    syncOperationMeta();
  });
  el('plan-name').addEventListener('input', () => { /* read at submit time */ });
  el('check').addEventListener('click', () => preflight().catch(showError));
  el('submit').addEventListener('click', () => submit().catch(showError));
  el('jobs').addEventListener('click', onJobClick);
}

// ── data loading ─────────────────────────────────────────────────────────

async function loadDatasets() {
  const { datasets } = await api('GET', '/api/datasets');
  const sel = el('dataset');
  sel.innerHTML = (datasets || []).map(d => `<option value="${escAttr(d.name)}">${esc(d.name)} (${d.episodes})</option>`).join('');
  if (!sel.options.length) {
    el('episode').innerHTML = '<option value="">no datasets</option>';
    return;
  }
  sel.value = state.dataset && [...sel.options].some(o => o.value === state.dataset)
    ? state.dataset : sel.options[0].value;
  state.dataset = sel.value;
  await loadEpisodes();
}

async function loadEpisodes() {
  state.dataset = el('dataset').value;
  state.episode = null;
  state.options = null;
  el('ep-meta').textContent = 'loading episodes…';
  const { episodes } = await api('GET', `/api/datasets/${encodeURIComponent(state.dataset)}/episodes`);
  const sel = el('episode');
  sel.innerHTML = (episodes || []).map(ep =>
    `<option value="${escAttr(ep.id)}">${esc(episodeLabel(ep))}</option>`).join('');
  if (!sel.options.length) {
    el('episode').innerHTML = '<option value="">no episodes</option>';
    el('ep-meta').textContent = 'This dataset has no episodes.';
    return;
  }
  sel.value = [...sel.options].some(o => o.value === state.savedEpisode)
    ? state.savedEpisode : sel.options[0].value;
  await selectEpisode();
}

async function selectEpisode() {
  const id = el('episode').value;
  const { episodes } = await api('GET', `/api/datasets/${encodeURIComponent(state.dataset)}/episodes`);
  state.episode = (episodes || []).find(ep => ep.id === id) || null;
  if (!state.episode) return;
  const sameEpisode = state.savedEpisode === id;
  state.savedEpisode = id;
  if (!sameEpisode) {
    state.selectedJob = null;
    state.detailSig = '';
  }
  persist({ dataset: state.dataset, episode: id,
            job: sameEpisode ? state.selectedJob : null });
  const has = state.episode.has || {};
  el('ep-meta').innerHTML = esc(state.episode.path || id)
    + `<br>plan ${has.plan ? 'present' : 'missing'} · cln ${has.cln ? 'present' : 'missing'}`
    + ` · object ${has.object_model ? 'present' : 'missing'}`;
  await loadOptions();
  await refreshJobs();
  if (state.selectedJob) {
    const job = state.jobs.find(row => row.id === state.selectedJob);
    if (job) await showDetail(job.id).catch(() => { /* keep queue visible */ });
    else persist({ job: null });
  }
}

async function loadMethods() {
  const data = await api('GET', '/api/offline/methods');
  state.capabilities = data.methods || [];
  state.methods = data.retarget_methods || [];
  const sel = el('operation');
  const rows = OPERATIONS.map(kind => capability(kind)).filter(Boolean);
  sel.innerHTML = rows.map(cap =>
    `<option value="${escAttr(cap.kind)}">${esc(cap.kind.replaceAll('_', ' '))} · ${esc(cap.lane)}</option>`).join('');
  const preferred = rows.find(r => r.kind === 'articulated_retarget') || rows[0];
  sel.value = preferred ? preferred.kind : '';
}

async function loadOptions() {
  if (!state.episode) return;
  const data = await api('GET', `/api/offline/options?episode=${encodeURIComponent(state.episode.path || state.episode.id)}`);
  state.options = data;
  renderForm();
  syncOperationMeta();
}

// ── operation form ───────────────────────────────────────────────────────

function syncOperationMeta() {
  const op = currentOperation();
  const cap = capability(op);
  el('op-meta').innerHTML = cap
    ? `${badge(cap.status)} <span>${esc(cap.description || '')}</span>
       <br>lane ${esc(cap.lane)}${cap.gpu ? ' · gpu' : ''}${cap.requires_plan ? ' · needs a plan' : ''}`
    : 'This operation is not advertised by the server.';
  const planRow = el('plan-name')?.closest('.cfg-row');
  if (planRow) planRow.hidden = op !== 'articulated_retarget';
  const name = el('plan-name');
  if (name && !name.value) {
    const method = currentMethod();
    name.value = op === 'articulated_retarget'
      ? `plan-${(method || 'articulated').replace(/[^A-Za-z0-9_-]/g, '-').slice(0, 60)}`
      : '';
  }
}

function currentMethod() {
  return root?.querySelector('[data-role="method"]')?.value || null;
}

function presetSelect(op) {
  const presets = (state.options?.normalization_presets || []).filter(p => p.operation === op);
  return `<div class="cfg-row"><label>Config preset</label>
    <select data-role="preset">${emptyOption(presets.length ? '— no preset —' : '— no preset found —')}
    ${options(presets, 'name', p => `${p.name} · ${p.operation}`)}</select></div>
    <div class="hint">Presets are recognized JSON configs in the episode root, shown before queueing.</div>`;
}

function renderForm() {
  const box = el('form');
  if (!box) return;
  if (!state.episode || !state.options) {
    box.innerHTML = '<div class="empty-state"><h2>Select an episode</h2><p>Options and presets load from the server.</p></div>';
    return;
  }
  const op = currentOperation();
  if (op === 'articulated_retarget') box.innerHTML = articulatedForm();
  else if (op === 'photographic_recipe') box.innerHTML = recipeForm();
  else if (op === 'photographic_render') box.innerHTML = renderRenderForm();
  else if (op === 'trajectory_export') box.innerHTML = exportForm();
  else box.innerHTML = '<div class="empty-state"><h2>Unsupported operation</h2></div>';
  wireForm();
}

function urdfDatalist() {
  const urdf = state.options?.provided_assets?.urdf || [];
  return `<datalist id="offline-urdf">${urdf.map(path =>
    `<option value="${escAttr(path)}"></option>`).join('')}</datalist>`;
}

function articulatedForm() {
  const methods = state.methods.filter(m => m.status === 'experimental');
  const chosen = (methods.find(m => m.requires_prefix) || methods[0] || {}).method || '';
  const supportsPrefix = (name) => !!(methodInfo(name)?.requires_prefix);
  return `
    <div class="calib-sec-title">Articulated retarget · typed request</div>
    ${section('Method & preset', `
      ${presetSelect('articulated_retarget')}
      ${row('Method', `<select data-role="method" data-cfg="method">${options(methods, 'method', m => m.method)}</select>`)}
      <div class="hint" data-role="method-meta"></div>
      <div class="hint">Method lanes, status and prefix requirement come from the retarget registry.</div>`)}
    ${section('Geometry', `
      ${textField('assembly_urdf', 'Assembly URDF', 'models/…/assembly.urdf',
    'Workspace-relative or absolute; existing URDFs are offered as a dropdown.', 'offline-urdf')}
      ${textField('fitting_urdf', 'Fitting URDF', 'models/…/fitting.urdf', '', 'offline-urdf')}
      ${vecRow('base_position', 'Base position', [0, 0, 0], 'm')}
      ${vecRow('base_rpy_deg', 'Base RPY', [0, 0, 0], 'deg', 1)}
      <div class="hint">Robot base pose in the calibrated scene. Relative config paths resolve against the workspace root.</div>`, true)}
    ${section('Pinned prefix', `
      ${textField('prefix_control', 'prefix control .npz', 'path to control npz')}
      ${textField('prefix_report', 'prefix report .json', 'path to report json')}
      ${textField('prefix_sha256', 'control SHA-256', 'required pin')}
      ${textField('prefix_source_sha256', 'source SHA-256', 'required lineage pin')}
      <div class="hint" data-role="prefix-hint"></div>`, true)}
    ${section('Initial state', `
      ${textField('initial_q', 'initial q', 'comma-separated joint values', 'Sent only to prefix-free methods; omitted for prefix methods.')}`.replace('<section', '<section data-role="initial-section"'), true)}
    ${section('Object tracking (optional)', `
      ${textField('object_tracks_path', 'object tracks', 'workspace path to tracks')}
      ${textField('object_pose_provenance', 'pose provenance', 'declared source of object poses',
    'Required with object tracks; it is recorded, not interpreted.')}
      ${textField('object_ids', 'object IDs', 'comma-separated')}
      ${numberField('min_object_confidence', 'min confidence', '0.5', '0.01')}
      <div class="hint">Leave empty unless the selected method consumes object motion.</div>`, true)}
    ${urdfDatalist()}`;
}

function recipeForm() {
  const plans = state.options?.plans || [];
  const backgrounds = state.options?.background_runs || [];
  const cams = recipeCameraIds();
  const camRows = cams.length ? cams.map(cam => {
    const presetRow = (state.options?.normalization_presets || [])
      .find(p => p.operation === 'photographic_recipe' && p.config?.backgrounds?.[cam]);
    const presetRun = presetRow?.config?.backgrounds?.[cam] || '';
    return `
    <div class="cfg-row"><label>${esc(cam)}</label>
      <select data-camera="${escAttr(cam)}">${backgroundOptions(cam, backgrounds, presetRun)}</select>
    </div>`;
  }).join('') : '<div class="hint">No captured cameras reported for this episode.</div>';
  const assetPaths = (state.options?.object_assets || []).map(a =>
    a.manifest || a.path || a.assets_path || a.object_assets_path || '').filter(Boolean);
  return `
    <div class="calib-sec-title">Photographic recipe · typed request</div>
    ${section('Preset & plan', `
      ${presetSelect('photographic_recipe')}
      <div class="cfg-row"><label>Plan</label><select data-cfg="plan_id">
        ${emptyOption('— select a plan —')}
        ${options(plans, 'run_id', p => `${p.run_id}${p.active ? ' · active' : ''}`)}
      </select></div>
      <div class="hint">The recipe pins one exact plan run, never “whatever is active later”.</div>`)}
    ${section('Cameras & background revisions', `
      ${camRows}
      <div class="hint">Each camera maps to one current scene-background run. Revision lists come from the episode runs.</div>`, true)}
    ${section('Object asset source', `
      ${textField('object_assets_path', 'asset manifest', 'workspace path to viki_supplied_mesh_tracks_v1',
    'Mesh root stays workspace-relative inside the manifest.', 'offline-assets')}
      ${textField('renderer_profile', 'renderer profile', 'registry profile',
    'Preset values are preserved; the renderer profile is code-owned and validated by the backend.')}
      <div class="cfg-row"><label>Comparison camera</label><select data-cfg="comparison_camera">
        ${emptyOption('— none —')}${options(cams, null, c => c)}
      </select></div>
      ${checkboxField('diagnostics', 'Diagnostics', false)}
      <datalist id="offline-assets">${assetPaths.map(p => `<option value="${escAttr(p)}"></option>`).join('')}</datalist>`)}
    ${section('Available mask / render context', `
      ${contextList('Mask revisions', state.options?.mask_runs)}
      ${contextList('Completed renders', state.options?.render_runs)}
      <div class="hint">Read-only inventory. A mask revision is attached here through the recipe camera rows.</div>`, true)}`;
}

function contextList(title, rows) {
  if (!Array.isArray(rows) || !rows.length) return `<div class="hint">${title}: none reported.</div>`;
  return `<div class="hint">${title}: ` + rows.slice(0, 12).map(r =>
    `${esc(r.run_id || r.name || '?')}${r.state ? ' · ' + esc(r.state) : ''}`).join(', ') + '</div>';
}

function renderRenderForm() {
  const recipes = state.options?.photographic_recipes || [];
  return `
    <div class="calib-sec-title">Photographic render · typed request</div>
    ${section('Recipe', `
      <div class="cfg-row"><label>Recipe run</label><select data-cfg="recipe_run_id">
        ${emptyOption('— select a recipe —')}
        ${options(recipes, 'run_id', r => `${r.run_id}${r.freshness?.state ? ' · ' + r.freshness.state : ''}`)}
      </select></div>
      <div class="hint">Rendering re-validates the pinned recipe, backgrounds and object assets before a GPU worker runs.</div>`)}
    ${section('Frames', `
      ${checkboxField('keep_frames', 'Keep per-frame PNGs', false)}
      <div class="hint">GPU lane. The final preview is the batch backend preview artifact; the WebGL scene is an approximation.</div>`, true)}`;
}

function exportForm() {
  const plans = state.options?.plans || [];
  const renders = state.options?.render_runs || [];
  const id = state.episode?.id || 'episode';
  return `
    <div class="calib-sec-title">Trajectory export · typed request</div>
    ${section('Plan', `
      <div class="cfg-row"><label>Plan</label><select data-cfg="plan_id">
        ${emptyOption('— select a plan —')}
        ${options(plans, 'run_id', p => `${p.run_id}${p.active ? ' · active' : ''}`)}
      </select></div>`)}
    ${section('Dataset bundle', `
      ${textField('out_dir', 'Output directory', `datasets/${id}-export`, 'Workspace-relative or absolute; must not exist.')}
      ${textField('name', 'Dataset name', '', 'Optional plain name.')}
      <div class="hint">The bundle is numpy-only: npz + JSON manifest.</div>`)}
    ${section('Optional RGB', `
      <div class="cfg-row"><label>Render run</label><select data-cfg="synthesis_run_id">
        ${emptyOption('— none (no RGB) —')}
        ${options(renders, 'run_id', r => r.run_id)}
      </select></div>
      <div class="hint">Only completed photographic renders are listed. Selection pins their files.</div>`, true)}`;
}

function wireForm() {
  const preset = root.querySelector('[data-role="preset"]');
  if (preset) preset.addEventListener('change', () => {
    const op = currentOperation();
    const row = (state.options?.normalization_presets || []).find(p => p.operation === op && p.name === preset.value);
    if (row) applyPreset(row.config);
  });
  const method = root.querySelector('[data-role="method"]');
  if (method) {
    method.value = method.value || (state.methods.find(m => m.status === 'experimental' && m.requires_prefix)?.method || '');
    method.addEventListener('change', syncMethodMeta);
    syncMethodMeta();
  }
}

function syncMethodMeta() {
  const info = methodInfo(currentMethod());
  const box = root.querySelector('[data-role="method-meta"]');
  if (box && info) {
    box.innerHTML = `${badge(info.status)} ${esc(info.description || '')}
      <br>lane ${esc(info.lane)}${info.requires_prefix ? ' · prefix required' : ''}
      ${info.production_ready ? '' : ' · <b>production-unverified</b>'}`;
  }
  const prefix = root.querySelector('[data-role="prefix-hint"]');
  if (prefix) prefix.textContent = info?.requires_prefix
    ? 'The selected method requires a pinned prefix; control, report and both SHA-256 pins are submitted.'
    : 'This method has no prefix; prefix fields are omitted from the request.';
  const initial = root.querySelector('[data-role="initial-section"]');
  if (initial) initial.hidden = !!info?.requires_prefix;
  const plan = el('plan-name');
  if (plan && !plan.value) plan.value = `plan-${(currentMethod() || 'articulated').slice(0, 60)}`;
}

// Fill typed controls from a discovered config preset. The config stays
// visible in the controls and is read back at submit time, so later edits win.
function applyPreset(config) {
  if (!config || typeof config !== 'object') return;
  for (const [key, value] of Object.entries(config)) {
    if (key === 'backgrounds' && value && typeof value === 'object') {
      for (const [camera, run] of Object.entries(value)) {
        const sel = root.querySelector(`[data-camera="${CSS.escape(camera)}"]`);
        if (sel) {
          if (![...sel.options].some(o => o.value === String(run))) {
            sel.insertAdjacentHTML('beforeend', `<option value="${escAttr(run)}">${esc(run)}</option>`);
          }
          sel.value = String(run);
        }
      }
      continue;
    }
    const nodes = root.querySelectorAll(`[data-cfg="${CSS.escape(key)}"]`);
    if (!nodes.length) continue;
    if (key === 'initial_q' || key === 'object_ids') {
      const text = Array.isArray(value) ? value.join(',') : String(value ?? '');
      nodes[0].value = text;
      continue;
    }
    if (Array.isArray(value)) {
      nodes.forEach(node => {
        const index = Number(node.dataset.idx);
        if (Number.isInteger(index)) node.value = value[index] ?? 0;
      });
      continue;
    }
    nodes.forEach(node => {
      if (!(node instanceof HTMLInputElement || node instanceof HTMLSelectElement)) return;
      if (node.type === 'checkbox') node.checked = !!value;
      else {
        if (node.tagName === 'SELECT' && ![...node.options].some(o => o.value === String(value))) {
          node.insertAdjacentHTML('beforeend', `<option value="${escAttr(value)}">${esc(value)}</option>`);
        }
        node.value = value ?? '';
      }
    });
    if (key === 'method') {
      const sel = root.querySelector('[data-role="method"]');
      if (sel) syncMethodMeta();
    }
    if (key === 'plan_id') {
      const plan = el('plan-name');
      if (plan && !plan.value) plan.value = String(value);
    }
  }
  log('preset applied to the typed form', 'ok');
}

// ── request building ─────────────────────────────────────────────────────

function vec(key) {
  return [0, 1, 2].map(i =>
    Number(root.querySelector(`[data-cfg="${key}"][data-idx="${i}"]`)?.value ?? 0));
}
function value(key) {
  return String(cfgEl(key)?.value ?? '').trim();
}
function bool(key) {
  return !!cfgEl(key)?.checked;
}
function listValue(key) {
  const text = value(key);
  if (!text) return null;
  return text.split(',').map(part => part.trim()).filter(Boolean);
}

function buildRequest() {
  const op = currentOperation();
  const body = { operation: op, episode: state.episode.path || state.episode.id, config: {}, plan: null };
  if (op === 'articulated_retarget') {
    const method = currentMethod();
    if (!method) throw new Error('Select a retarget method.');
    const info = methodInfo(method);
    const config = {
      method,
      assembly_urdf: value('assembly_urdf'),
      fitting_urdf: value('fitting_urdf'),
      base_position: vec('base_position'),
      base_rpy_deg: vec('base_rpy_deg'),
    };
    if (!config.assembly_urdf) throw new Error('Assembly URDF is required.');
    if (!config.fitting_urdf) throw new Error('Fitting URDF is required.');
    if (info?.requires_prefix) {
      for (const key of ['prefix_control', 'prefix_report', 'prefix_sha256', 'prefix_source_sha256']) {
        if (!value(key)) throw new Error(`Method ${method} requires ${key}.`);
      }
      Object.assign(config, {
        prefix_control: value('prefix_control'),
        prefix_report: value('prefix_report'),
        prefix_sha256: value('prefix_sha256'),
        prefix_source_sha256: value('prefix_source_sha256'),
      });
    } else {
      const initial = listValue('initial_q');
      if (initial) config.initial_q = initial.map(Number);
    }
    if (value('object_tracks_path')) {
      config.object_tracks_path = value('object_tracks_path');
      if (!value('object_pose_provenance')) {
        throw new Error('object_pose_provenance is required with object tracks.');
      }
      config.object_pose_provenance = value('object_pose_provenance');
    }
    const ids = listValue('object_ids');
    if (ids) config.object_ids = ids;
    const min = value('min_object_confidence');
    if (min !== '') config.min_object_confidence = Number(min);
    body.config = config;
    body.plan = el('plan-name').value.trim();
    if (!body.plan) throw new Error('Plan name is required for articulated retarget.');
    return body;
  }
  if (op === 'photographic_recipe') {
    const backgrounds = {};
    root.querySelectorAll('[data-camera]').forEach(sel => {
      if (sel.value) backgrounds[sel.dataset.camera] = sel.value;
    });
    const plan = value('plan_id');
    const asset = value('object_assets_path');
    if (!plan) throw new Error('Select the plan run the recipe pins.');
    if (!Object.keys(backgrounds).length) throw new Error('Select at least one camera background revision.');
    if (!asset) throw new Error('Object asset manifest path is required.');
    body.config = { plan_id: plan, backgrounds, object_assets_path: asset };
    if (value('renderer_profile')) body.config.renderer_profile = value('renderer_profile');
    if (value('comparison_camera')) body.config.comparison_camera = value('comparison_camera');
    body.config.diagnostics = bool('diagnostics');
    return body;
  }
  if (op === 'photographic_render') {
    const recipe = value('recipe_run_id');
    if (!recipe) throw new Error('Select a photographic recipe run.');
    body.config = { recipe_run_id: recipe, keep_frames: bool('keep_frames') };
    return body;
  }
  if (op === 'trajectory_export') {
    const out = value('out_dir');
    const plan = value('plan_id');
    if (!plan) throw new Error('Select the plan run to export.');
    if (!out) throw new Error('Output directory is required.');
    body.config = { out_dir: out, plan_id: plan, name: value('name') || null };
    if (value('synthesis_run_id')) body.config.synthesis_run_id = value('synthesis_run_id');
    return body;
  }
  throw new Error('Unsupported operation.');
}

async function preflight() {
  const body = buildRequest();
  setBusy(true);
  const preview = el('form');
  try {
    const data = await api('POST', '/api/offline/normalize', { ...body, enqueue: false });
    log('request normalized', 'ok');
    showPreview(data, preview);
  } finally { setBusy(false); }
}

function showPreview(data, container) {
  const req = data.request || {};
  const block = document.createElement('section');
  block.className = 'calib-sec offline-preview';
  block.innerHTML = `<div class="calib-sec-title">Effective request · normalized</div>
    <div class="hint">fingerprint ${esc(data.fingerprint || req.fingerprint || '')} · kind ${esc(req.kind || '')}
      · lane ${esc(req.lane || '')} · ${(req.inputs || []).length} pinned inputs</div>
    <pre class="offline-json">${esc(JSON.stringify(req, null, 2))}</pre>
    <div class="hint">Read-only. Edit the typed fields above to change the request.</div>`;
  const old = container.querySelector('.offline-preview');
  if (old) old.remove();
  container.prepend(block);
}

async function submit() {
  const body = buildRequest();
  setBusy(true);
  try {
    el('error').textContent = '';
    const data = await api('POST', '/api/offline/submit', { ...body, enqueue: true });
    const job = data.job;
    log(`queued ${job.kind} · ${job.id.slice(0, 8)} · ${job.lane}`, 'ok');
    state.selectedJob = job.id;
    await refreshJobs();
    await showDetail(job.id);
  } finally { setBusy(false); }
}

function setBusy(busy) {
  state.busy = busy;
  for (const role of ['submit', 'check']) {
    const button = el(role);
    if (button) button.disabled = busy;
  }
}

function showError(err) {
  const message = String(err?.message || err);
  const box = el('error');
  if (box) {
    box.innerHTML = `<b>${esc(message)}</b>`;
    if (/stale|busy|not current|already exists/i.test(message)) {
      box.innerHTML += '<br>Refresh options, or choose a current revision / a new plan or output name.';
    }
    box.innerHTML += `<details><summary>JSON error</summary><pre class="offline-json">${esc(JSON.stringify({ error: message }, null, 2))}</pre></details>`;
  }
  log(message, 'error');
}

// ── queue, progress, results ─────────────────────────────────────────────

async function refreshJobs() {
  if (!state.episode) return;
  const data = await api('GET', `/api/offline/jobs?episode=${encodeURIComponent(state.episode.path || state.episode.id)}`);
  state.jobs = data.jobs || [];
  state.health = data.health || null;
  renderHealth();
  renderJobs();
  const selected = state.jobs.find(j => j.id === state.selectedJob);
  if (selected && !state.detailBusy) {
    const sig = jobSignature(selected);
    if (sig !== state.detailSig) await showDetail(selected.id).catch(() => { /* next poll */ });
  }
}

function jobSignature(job) {
  return [jobState(job), job.finished_at ?? '', JSON.stringify(job.progress || {}),
          job.error || ''].join('|');
}

function renderHealth() {
  const box = el('health');
  if (!box) return;
  const h = state.health;
  if (!h) { box.textContent = 'worker health unavailable'; return; }
  const one = (name, lane) => {
    if (!lane) return `${name}: unknown`;
    const waiting = (lane.waiting || []).length;
    return `${name}: <span style="color:${lane.online ? 'var(--green)' : 'var(--red)'}">`
      + `${lane.online ? 'online' : 'offline'}</span>`
      + (waiting ? ` · ${waiting} waiting` : '');
  };
  box.innerHTML = `${one('CPU', h.cpu)}<br>${one('GPU', h.gpu)}`;
}

function jobState(job) {
  return job.state || job.status || 'unknown';
}

function jobProgressText(job) {
  const p = job.progress || {};
  const bits = [];
  if (p.stage) bits.push(p.stage);
  if (p.total != null) bits.push(`${p.frame ?? 0}/${p.total}`);
  else if (p.frame != null) bits.push(`frame ${p.frame}`);
  if (p.message) bits.push(p.message);
  if (job.waiting?.reason) bits.push(`waiting: ${job.waiting.reason}`);
  return bits.join(' · ') || (jobState(job) === 'queued' ? 'queued' : jobState(job));
}

function jobPct(job) {
  const p = job.progress || {};
  if (jobState(job) === 'done') return 100;
  if (p.total) return Math.round(100 * (p.frame || 0) / p.total);
  return 0;
}

function renderJobs() {
  const box = el('jobs');
  if (!box) return;
  if (!state.jobs.length) {
    box.innerHTML = '<div class="hint">No offline jobs for this episode.</div>';
    return;
  }
  box.innerHTML = state.jobs.slice(0, 25).map(job => {
    const st = jobState(job);
    const pct = jobPct(job);
    const terminal = TERMINAL.has(st);
    return `<div class="job-row ${escAttr(st)}" data-job="${escAttr(job.id)}"
        style="cursor:pointer;${state.selectedJob === job.id ? 'outline:1px solid var(--accent);' : ''}">
      <span class="job-row-ep">${esc((job.kind || 'job').replaceAll('_', ' '))} · ${esc(job.lane || '?')}</span>
      <span class="job-row-st">${esc(st)} · ${esc(jobProgressText(job))}</span>
      <span class="perc-bar"><i style="width:${pct}%"></i></span>
      <span>
        ${st === 'queued' || st === 'running' ? `<button data-act="cancel" data-id="${escAttr(job.id)}">✕</button>` : ''}
        ${CAN_RETRY.has(st) ? `<button data-act="retry" data-id="${escAttr(job.id)}">↻</button>` : ''}
        ${st === 'done' ? `<button data-act="results" data-id="${escAttr(job.id)}">≡</button>` : ''}
      </span>
    </div>`;
  }).join('');
}

function onJobClick(event) {
  const button = event.target.closest('[data-act]');
  if (button) {
    event.stopPropagation();
    const id = button.dataset.id;
    const act = button.dataset.act;
    if (act === 'cancel') cancelJob(id).catch(showError);
    else if (act === 'retry') retryJob(id).catch(showError);
    else if (act === 'results') showDetail(id).catch(showError);
    return;
  }
  const rowEl = event.target.closest('[data-job]');
  if (rowEl) showDetail(rowEl.dataset.job).catch(showError);
}

async function cancelJob(id) {
  await api('POST', `/api/offline/jobs/${encodeURIComponent(id)}/cancel`);
  log('cancel requested', 'ok');
  await refreshJobs();
}

async function retryJob(id) {
  const job = await api('POST', `/api/offline/jobs/${encodeURIComponent(id)}/retry`);
  state.selectedJob = job.id;
  log(`retry queued · ${job.id.slice(0, 8)}`, 'ok');
  await refreshJobs();
  await showDetail(job.id);
}

async function showDetail(id) {
  state.selectedJob = id;
  persist({ job: id });
  const gen = ++state.detailGeneration;
  state.detailBusy = true;
  const box = el('detail');
  if (!box) { state.detailBusy = false; return; }
  box.innerHTML = '<div class="hint">loading job…</div>';
  try {
    const job = await api('GET', `/api/offline/jobs/${encodeURIComponent(id)}`);
    if (gen !== state.detailGeneration) return;
    const st = jobState(job);
    let results = null;
    if (st === 'done') {
      try { results = await api('GET', `/api/offline/jobs/${encodeURIComponent(id)}/results`); }
      catch (err) { results = { error: String(err.message || err) }; }
    }
    if (gen !== state.detailGeneration) return;
    state.detailSig = jobSignature(job);
    renderJobs();
    box.innerHTML = detailHTML(job, results, st);
  } finally {
    if (gen === state.detailGeneration) state.detailBusy = false;
  }
}

function timeText(value) {
  if (value == null) return '—';
  const date = typeof value === 'number' ? new Date(value * 1000) : new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
}

function jsonBlock(title, value) {
  if (value == null) return '';
  return `<div class="hint"><b>${esc(title)}</b></div>
    <pre class="offline-json">${esc(JSON.stringify(value, null, 2))}</pre>`;
}

const METRIC_LABELS = {
  position_rmse_mm: 'FK position RMSE (mm)',
  position_max_mm: 'FK position max (mm)',
  orientation_max_rad: 'orientation max (rad)',
  accepted_kinematic_control: 'kinematic FCL acceptance',
  physical_success: 'physical success',
  task_success: 'task success',
  hardware_ready: 'hardware ready',
  frames: 'frames',
  source_pose: 'target source',
  method: 'method',
  solver_status: 'solver status',
  cameras: 'cameras',
  videos: 'videos',
  diagnostics: 'diagnostic previews',
  grasp_success: 'grasp success',
  synthesis_ready: 'synthesis ready',
};

function metricRows(metrics) {
  if (!metrics || typeof metrics !== 'object') return '';
  return Object.entries(metrics).map(([key, value]) => {
    const text = typeof value === 'string' ? value
      : typeof value === 'number' ? String(value)
        : typeof value === 'boolean' ? (value ? 'true' : 'false')
          : JSON.stringify(value);
    return `<div class="hint"><b>${esc(METRIC_LABELS[key] || key)}:</b> ${esc(text)}</div>`;
  }).join('');
}

function acceptedMetrics(results) {
  return (results?.runs || []).filter(run =>
    run.bound && run.freshness?.state === 'current' && run.metrics);
}

function detailHTML(job, results, st) {
  const progress = job.progress || {};
  const artifacts = results?.artifacts || [];
  const runs = results?.runs || [];
  const boundMetrics = acceptedMetrics(results);
  const videos = artifacts.filter(a => /\.(mp4|webm|mov|mkv)$/i.test(a.name));
  const images = artifacts.filter(a => /\.(png|jpe?g|webp)$/i.test(a.name));
  const kinematic = boundMetrics
    .map(run => run.metrics?.accepted_kinematic_control)
    .find(value => typeof value === 'boolean');
  return `
    <div class="hint">
      <b>${esc((job.kind || '').replaceAll('_', ' '))}</b> · ${esc(st)} · lane ${esc(job.lane || '?')}<br>
      id ${esc(job.id)}<br>
      created ${esc(timeText(job.created_at))} · started ${esc(timeText(job.started_at))}
      · finished ${esc(timeText(job.finished_at))}<br>
      ${esc(jobProgressText(job))}
    </div>
    ${job.error ? `<div class="hint offline-error"><b>error:</b> ${esc(job.error)}</div>` : ''}
    ${results?.error ? `<div class="hint offline-error">results: ${esc(results.error)}</div>` : ''}
    ${boundMetrics.length
      ? `<div class="hint"><b>Run manifest metrics — server-reported.</b>
         FK tracking is compared with the designed target; physical execution and task success are separate.</div>
         ${boundMetrics.map(run => `<div class="hint"><b>${esc(run.stage)}/${esc(run.run_id)}</b></div>
           ${metricRows(run.metrics)}`).join('')}
         ${kinematic === true
    ? '<div class="hint"><b>Kinematic FCL report:</b> accepted for the current bound run. Physical execution and task success remain unverified.</div>'
    : kinematic === false
      ? '<div class="hint offline-error"><b>Kinematic FCL report:</b> rejected for the current bound run.</div>'
      : ''}`
      : (job.result ? `<div class="hint"><b>Job result</b> (no bound run metrics reported)</div>
         <pre class="offline-json">${esc(JSON.stringify(job.result, null, 2))}</pre>` : '')}
    ${progress && Object.keys(progress).length ? jsonBlock('Progress detail', progress) : ''}
    ${runs.length ? `<div class="hint"><b>Runs</b></div>
      ${runs.map(run => `<div class="hint">${esc(run.stage)}/${esc(run.run_id)} ·
        ${run.bound ? 'bound' : 'not bound'} · ${esc(run.freshness?.state || '')}
        ${(run.freshness?.reasons || []).length ? '<br>' + esc((run.freshness.reasons || []).join('; ')) : ''}</div>`).join('')}` : ''}
    ${videos.length ? `<div class="hint"><b>Batch video</b> — verified MP4 artifacts, native timing.</div>
      ${videos.map(video => `<div class="hint">${esc(video.name)}</div>
        <video class="offline-video" controls preload="metadata" src="${escAttr(video.download)}"></video>`).join('')}` : ''}
    ${!videos.length && images.length ? `<div class="hint"><b>Batch image artifact</b> — final backend output.</div>
      <img class="offline-preview-img" alt="batch preview" src="${escAttr(images[0].download)}">` : ''}
    ${artifacts.length ? `<div class="hint"><b>Artifacts</b> (current, job-bound outputs only)</div>
      ${artifacts.map(a => `<div class="hint"><a href="${escAttr(a.download)}">${esc(a.name)}</a>
        · ${Math.round((a.bytes || 0) / 1024)} KiB · ${esc((a.sha256 || '').slice(0, 12))}</div>`).join('')}` : ''}
    <div class="offline-actions">
      ${st === 'queued' || st === 'running' ? `<button data-act="cancel" data-id="${escAttr(job.id)}">Cancel</button>` : ''}
      ${CAN_RETRY.has(st) ? `<button data-act="retry" data-id="${escAttr(job.id)}">Retry</button>` : ''}
      <button data-action="toggleJobs">Open global jobs</button>
    </div>`;
}

// ── lifecycle ────────────────────────────────────────────────────────────

export async function mount(view) {
  root = document.createElement('div');
  root.className = 'offline-tab';
  root.innerHTML = shell();
  view.appendChild(root);
  attachShell();
  // Detail-panel actions use the same handlers as queue rows.
  el('detail').addEventListener('click', event => {
    const button = event.target.closest('[data-act]');
    if (!button) return;
    if (button.dataset.act === 'cancel') cancelJob(button.dataset.id).catch(showError);
    else if (button.dataset.act === 'retry') retryJob(button.dataset.id).catch(showError);
  });
  renderForm();
  try {
    const saved = savedState();
    state.dataset = saved.dataset || '';
    state.savedEpisode = saved.episode || '';
    state.selectedJob = saved.job || null;
    await loadMethods();
    if (saved.operation && [...el('operation').options].some(o => o.value === saved.operation)) {
      el('operation').value = saved.operation;
    }
    await loadDatasets();
    await refreshJobs();
  } catch (err) {
    showError(err);
  }
  clearInterval(timer);
  timer = setInterval(() => {
    if (root && state.episode) refreshJobs().catch(() => { /* transient */ });
  }, 2000);
}

export function unmount() {
  clearInterval(timer);
  timer = 0;
  root = null;
  state.selectedJob = null;
}
