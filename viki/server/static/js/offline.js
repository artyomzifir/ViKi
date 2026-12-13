// Offline tab — drives the durable offline workflows exposed by
// /api/offline: articulated retarget, photographic recipe, photographic
// render and trajectory export. The form builds the same canonical request
// the CLI produces; the server normalizes it, pins inputs and enqueues a job.
// No stage algorithm runs in the browser or in the FastAPI process.
import { api, log } from './core.js';
import { esc, prettyId } from './episodes.js';

const OPERATIONS = [
  'articulated_retarget',
  'mask_track',
  'camera_plate',
  'background_restore',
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
  savedDataset: '',
  episodes: [],
  prompt: null,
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
function operationCameraIds(op) {
  const seen = new Set(cameraIds());
  for (const list of [state.options?.mask_runs, state.options?.prompt_runs,
    state.options?.camera_plate_runs]) {
    for (const run of list || []) if (run.camera_id) seen.add(String(run.camera_id));
  }
  for (const preset of state.options?.normalization_presets || []) {
    if (preset.operation !== op) continue;
    const id = op === 'camera_plate' ? preset.config?.camera_id : preset.config?.camera;
    if (id) seen.add(String(id));
  }
  return [...seen];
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
  state.episodes = episodes || [];
  const sel = el('episode');
  sel.innerHTML = (episodes || []).map(ep =>
    `<option value="${escAttr(ep.id)}">${esc(episodeLabel(ep))}</option>`).join('');
  if (!sel.options.length) {
    el('episode').innerHTML = '<option value="">no episodes</option>';
    el('ep-meta').textContent = 'This dataset has no episodes.';
    clearDetail();
    return;
  }
  sel.value = [...sel.options].some(o => o.value === state.savedEpisode)
    ? state.savedEpisode : sel.options[0].value;
  await selectEpisode();
}

const EMPTY_DETAIL = 'Completed jobs show validation metrics, tracking metrics and artifact links.';

// Drop the shown job and render the empty result panel. Bumping the generation
// also invalidates any in-flight detail request so it cannot repaint the box.
function clearDetail() {
  state.selectedJob = null;
  state.detailSig = '';
  state.detailGeneration += 1;
  state.detailBusy = false;
  const box = el('detail');
  if (box) box.innerHTML = `<div class="hint">${EMPTY_DETAIL}</div>`;
}

async function selectEpisode() {
  const id = el('episode').value;
  clearError();
  state.episodes = state.episodes.length
    ? state.episodes : (await api('GET', `/api/datasets/${encodeURIComponent(state.dataset)}/episodes`)).episodes || [];
  state.episode = state.episodes.find(ep => ep.id === id) || null;
  if (!state.episode) { clearDetail(); return; }
  // A bare episode id is not unique across datasets: switching dataset back to
  // the same id is a different episode, so its old job/detail must not survive.
  const sameEpisode = state.savedEpisode === id && state.savedDataset === state.dataset;
  state.savedEpisode = id;
  state.savedDataset = state.dataset;
  if (!sameEpisode) clearDetail();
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
  state.prompt = null;
  clearError();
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
  else if (op === 'mask_track') box.innerHTML = maskTrackForm();
  else if (op === 'camera_plate') box.innerHTML = cameraPlateForm();
  else if (op === 'background_restore') box.innerHTML = backgroundRestoreForm();
  else if (op === 'photographic_recipe') box.innerHTML = recipeForm();
  else if (op === 'photographic_render') box.innerHTML = renderRenderForm();
  else if (op === 'trajectory_export') box.innerHTML = exportForm();
  else box.innerHTML = '<div class="empty-state"><h2>Unsupported operation</h2></div>';
  wireForm();
}

function sourceEpisodeOptions() {
  const current = state.episode?.path || state.episode?.id || '';
  const rows = (state.episodes || []).filter(ep => ep.path && ep.path !== current);
  return emptyOption('— this episode —')
    + rows.map(ep => `<option value="${escAttr(ep.path)}">${esc(episodeLabel(ep))}</option>`).join('');
}

function maskRunsForCamera(camera, stage = 'mask') {
  const rows = state.options?.[stage === 'plate' ? 'camera_plate_runs' : 'mask_runs'] || [];
  return rows.filter(run => !camera || !run.camera_id || String(run.camera_id) === String(camera));
}

function runChoices(rows, label = '— select a revision —') {
  return emptyOption(label) + rows.map(run => {
    const stateText = run.freshness?.state || run.state || '';
    const invalid = run.state !== 'done'
      || (run.freshness?.state && run.freshness.state !== 'current');
    return `<option value="${escAttr(run.run_id)}" ${invalid ? 'disabled' : ''}>
      ${esc(run.run_id)}${run.camera_id ? ' · ' + esc(run.camera_id) : ''}
      ${stateText ? ' · ' + esc(stateText) : ''}${invalid ? ' · unavailable' : ''}</option>`;
  }).join('');
}

// ── mask tracking ────────────────────────────────────────────────────────

function maskTrackForm() {
  const presetMode = (state.options?.normalization_presets || [])
    .some(p => p.operation === 'mask_track' && p.config?.seed_revision);
  return `
    <div class="calib-sec-title">Camera mask tracking · typed request</div>
    ${section('Camera & source', `
      ${presetSelect('mask_track')}
      <div class="cfg-row"><label>Camera</label><select data-role="mask-camera" data-cfg="camera">${options(operationCameraIds('mask_track'), null, c => c)}</select></div>
      <div class="cfg-row"><label>Source episode</label><select data-role="mask-source" data-cfg="source_episode">${sourceEpisodeOptions()}</select></div>
      <div class="hint">Use a provided capture when the masks belong to another recording.</div>`)}
    ${section('Roles', `
      ${textField('person_ids', 'person IDs', 'e.g. 1', 'Positive integer IDs, comma separated; each must be annotated.')}
      ${textField('object_ids', 'object IDs', 'e.g. 2', 'Optional; the union must exactly cover annotated prompts.')}`)}
    ${section('Seed', `
      <div class="cfg-row"><label>Seed</label><select data-role="seed-mode">
        <option value="revision" ${presetMode ? 'selected' : ''}>existing camera_masks revision</option>
        <option value="canvas" ${presetMode ? '' : 'selected'}>new frame-0 annotation</option>
      </select></div>
      <div data-role="seed-revision-box">
        <div class="cfg-row"><label>Revision</label><select data-cfg="seed_revision" data-role="seed-revision">
          ${runChoices(maskRunsForCamera(currentMaskCamera()))}
        </select></div>
        <div class="hint">Revision and prompts are mutually exclusive.</div>
      </div>
      ${textField('prompts_json', 'prompt seed path', 'saved by the canvas editor', 'Filled by Save prompts; presets may supply a current seed.')}
      <div class="cfg-row"><label>Provenance</label><input data-cfg="provenance" value="manual_annotation"></div>
      <div class="hint">Required by the server parser; recorded verbatim.</div>
      ${numberField('max_width', 'max width', '640', '1', 'Server default is 640; frames are decoded at this width.')}`, true)}
    ${section('Frame-0 annotation', `
      <div class="cfg-row"><label>Camera frame</label>
        <button data-role="load-frame">Load frame 0</button></div>
      <div class="hint" data-role="frame-meta">Load the decoded frame before drawing; coordinates bind to its SHA-256.</div>
      <div class="offline-canvas-wrap" data-role="canvas-wrap" hidden>
        <canvas data-role="prompt-canvas"></canvas>
        <div class="hint" data-role="prompt-tools">
          <span class="cfg-row"><label>Bind to</label>
            <select data-role="prompt-role"><option value="person">person</option><option value="object">object</option></select>
            <input type="number" data-role="prompt-id" min="1" step="1" placeholder="ID"></span>
          <span class="cfg-row"><label>Tool</label>
            <select data-role="prompt-tool"><option value="box">box</option>
              <option value="positive">positive point</option><option value="negative">negative point</option></select></span>
          <button data-role="prompt-undo">Undo</button><button data-role="prompt-clear">Clear</button>
        </div>
        <div class="hint" data-role="prompt-list"></div>
        <button class="primary" data-role="save-prompts">Save immutable prompts</button>
        <div class="hint" data-role="prompt-saved"></div>
      </div>
      <div class="hint">The browser only stores typed coordinates; SAM runs on the GPU worker.</div>`)}
    ${section('Optional server defaults', `
      ${textField('checkpoint', 'checkpoint path', 'server registry default')}
      ${textField('checkpoint_sha256', 'checkpoint SHA-256', 'server registry default')}
      ${textField('model', 'model', 'server registry default')}
      ${textField('propagation_profile', 'propagation profile', 'server registry default')}
      <div class="hint">Leave empty to use the pinned registry entry. This UI never chooses weights.</div>`, true)}`;
}

function currentMaskCamera() {
  return root?.querySelector('[data-role="mask-camera"]')?.value || '';
}

// ── camera plate ─────────────────────────────────────────────────────────

function cameraPlateForm() {
  return `
    <div class="calib-sec-title">Camera plate · typed request</div>
    ${section('Camera & masks', `
      ${presetSelect('camera_plate')}
      <div class="cfg-row"><label>Camera</label><select data-role="plate-camera" data-cfg="camera_id">${options(operationCameraIds('camera_plate'), null, c => c)}</select></div>
      <div class="cfg-row"><label>Camera episode</label><select data-cfg="camera_episode" data-role="plate-source">${sourceEpisodeOptions()}</select></div>
      <div class="cfg-row"><label>Masks revision</label><select data-cfg="camera_masks_run" data-role="plate-masks">
        ${runChoices(maskRunsForCamera(currentPlateCamera()))}
      </select></div>
      ${textField('person_ids', 'person IDs', 'empty = every person role', 'Optional restriction of the selected mask revision.')}`, true)}
    ${section('Provided object geometry (optional)', `
      ${textAreaField('object_meshes', 'object meshes', 'id=path per line', 'Supplied meshes only; no estimation runs here.')}
      ${textField('object_tracks', 'object tracks', 'workspace path to tracks')}
      ${textField('object_ids', 'object IDs', 'comma-separated')}
      ${textAreaField('object_track_provenance', 'track provenance', 'id=text per line, or one JSON value', 'Recorded with the plate, never interpreted.')}`, true)}
    ${section('Server defaults', `
      ${numberField('person_mask_dilation_px', 'person dilation, px', '', '1', 'Leave empty for the server default.')}
      ${numberField('object_hull_dilation_px', 'object hull dilation, px', '', '1', 'Leave empty for the server default.')}
      ${numberField('max_width', 'max width', '', '1', 'Leave empty for the server default.')}`, true)}`;
}

function currentPlateCamera() {
  return root?.querySelector('[data-role="plate-camera"]')?.value || '';
}

function textAreaField(key, label, placeholder = '', hint = '') {
  return row(label, `<textarea data-cfg="${key}" rows="3" placeholder="${escAttr(placeholder)}"></textarea>`, hint);
}

// ── background restore ───────────────────────────────────────────────────

function backgroundRestoreForm() {
  const backend = capability('background_restore');
  const gpu = state.health?.gpu;
  const available = backend ? `${esc(backend.status)} · ${esc(backend.lane)} lane` : 'not advertised';
  return `
    <div class="calib-sec-title">Background restoration · typed request</div>
    ${section('Plate & layers', `
      ${presetSelect('background_restore')}
      <div class="cfg-row"><label>Camera plate run</label><select data-role="plate-run">
        ${runChoices(maskRunsForCamera('', 'plate'), '— choose a camera_plate run —')}
      </select></div>
      ${textField('layers_dir', 'layers directory', 'plate run directory', 'Workspace-relative or absolute; prefilled from the chosen plate run.')}
      <div class="hint">The plate run supplies layers.json, plate.png, holes.png and measured depth.</div>`, true)}
    ${section('Backend', `
      <div class="cfg-row"><label>Backend</label><select data-cfg="backend" data-role="restore-backend">
        <option value="">— select —</option>
        <option value="lama">lama</option><option value="migan">migan</option><option value="flux_klein">flux_klein</option>
      </select></div>
      <div class="hint">Registry availability: ${available}. GPU worker:
        <span style="color:${gpu?.online ? 'var(--green)' : 'var(--red)'}">${gpu ? (gpu.online ? 'online' : 'offline') : 'unknown'}</span>.
        Missing weights fail preflight explicitly; there is no fallback backend.</div>
      ${textField('model_dir', 'model directory', 'models/reconstruction', 'Typed path; empty uses the server default.')}
      <div class="hint">Weights are local and pinned by the server; this UI invents no URLs or hashes.</div>`)}
    ${section('Optional revisions', `
      <div class="cfg-row"><label>Initial background</label><select data-cfg="initial_background_run">
        ${runChoices(state.options?.background_runs || [], '— none —')}
      </select></div>
      ${textField('edit_mask', 'edit mask path', 'workspace path to an edit mask PNG', 'Optional manual edit mask.')}`, true)}`;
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
  const maskCamera = root.querySelector('[data-role="mask-camera"]');
  if (maskCamera) {
    maskCamera.addEventListener('change', () => {
      const prompts = cfgEl('prompts_json');
      if (prompts) prompts.value = '';
      syncMaskRevisionChoices();
      resetPromptState();
    });
    syncMaskRevisionChoices();
    syncSeedMode();
  }
  const seedMode = root.querySelector('[data-role="seed-mode"]');
  if (seedMode) seedMode.addEventListener('change', syncSeedMode);
  const maskSource = root.querySelector('[data-role="mask-source"]');
  if (maskSource) maskSource.addEventListener('change', () => {
    const prompts = cfgEl('prompts_json');
    if (prompts) prompts.value = '';
    refreshSourceCameraChoices('mask').catch(showError);
  });
  const plateSource = root.querySelector('[data-role="plate-source"]');
  if (plateSource) plateSource.addEventListener('change', () => {
    refreshSourceCameraChoices('plate').catch(showError);
  });
  const loadFrame = root.querySelector('[data-role="load-frame"]');
  if (loadFrame) loadFrame.addEventListener('click', () => loadPromptFrame().catch(showError));
  const savePrompts = root.querySelector('[data-role="save-prompts"]');
  if (savePrompts) savePrompts.addEventListener('click', () => savePromptsRun().catch(showError));
  const undo = root.querySelector('[data-role="prompt-undo"]');
  if (undo) undo.addEventListener('click', undoPrompt);
  const clear = root.querySelector('[data-role="prompt-clear"]');
  if (clear) clear.addEventListener('click', clearPrompts);
  const canvas = root.querySelector('[data-role="prompt-canvas"]');
  if (canvas) attachCanvas(canvas);
  const plateCamera = root.querySelector('[data-role="plate-camera"]');
  if (plateCamera) {
    plateCamera.addEventListener('change', syncPlateMaskChoices);
    syncPlateMaskChoices();
  }
  const plateRun = root.querySelector('[data-role="plate-run"]');
  if (plateRun) plateRun.addEventListener('change', () => {
    const layers = cfgEl('layers_dir');
    if (layers && plateRun.value && state.episode) {
      layers.value = `${state.episode.path || state.episode.id}/intermediates/runs/camera_plate/${plateRun.value}`;
    }
  });
}

async function refreshSourceCameraChoices(kind) {
  const sourceSelect = root.querySelector(`[data-role="${kind}-source"]`);
  const cameraSelect = root.querySelector(`[data-role="${kind}-camera"]`);
  if (!cameraSelect) return;
  const source = sourceSelect?.value;
  const current = cameraSelect.value;
  const ids = new Set(operationCameraIds(kind === 'mask' ? 'mask_track' : 'camera_plate'));
  if (source) {
    const data = await api('GET', `/api/offline/options?episode=${encodeURIComponent(source)}`);
    for (const row of data.captured_cameras || []) {
      const id = typeof row === 'string' ? row : row.id || row.camera_id;
      if (id) ids.add(String(id));
    }
    for (const id of data.camera_ids || []) ids.add(String(id));
  }
  cameraSelect.innerHTML = options([...ids], null, camera => camera);
  if ([...cameraSelect.options].some(option => option.value === current)) cameraSelect.value = current;
  if (kind === 'mask') {
    syncMaskRevisionChoices();
    resetPromptState();
  } else {
    syncPlateMaskChoices();
  }
  clearError();
}

function syncMaskRevisionChoices() {
  const select = cfgEl('seed_revision');
  if (!select) return;
  const selected = select.value;
  select.innerHTML = runChoices(maskRunsForCamera(currentMaskCamera()));
  if (!selected) return;
  if ([...select.options].some(option => option.value === selected)) select.value = selected;
  else select.insertAdjacentHTML('beforeend',
    `<option value="${escAttr(selected)}" selected>${esc(selected)} · preset</option>`);
}

function syncPlateMaskChoices() {
  const select = cfgEl('camera_masks_run');
  if (!select) return;
  const selected = select.value;
  select.innerHTML = runChoices(maskRunsForCamera(currentPlateCamera()));
  if (!selected) return;
  if ([...select.options].some(option => option.value === selected)) select.value = selected;
  else select.insertAdjacentHTML('beforeend',
    `<option value="${escAttr(selected)}" selected>${esc(selected)} · preset</option>`);
}

function syncSeedMode() {
  const mode = root.querySelector('[data-role="seed-mode"]')?.value || 'canvas';
  const revision = root.querySelector('[data-role="seed-revision-box"]');
  const canvasWrap = root.querySelector('[data-role="canvas-wrap"]');
  if (revision) revision.hidden = mode !== 'revision';
  if (canvasWrap) canvasWrap.hidden = mode !== 'canvas';
  const prompts = cfgEl('prompts_json');
  if (prompts) prompts.disabled = mode !== 'canvas';
  const seed = cfgEl('seed_revision');
  if (seed) seed.disabled = mode !== 'revision';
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
    if (key === 'object_meshes') {
      const rows = Array.isArray(value) ? value
        : value && typeof value === 'object' ? Object.entries(value) : [];
      const area = root.querySelector('[data-cfg="object_meshes"]');
      if (area) area.value = rows.map(row => `${row[0]}=${row[1]}`).join('\n');
      continue;
    }
    if (key === 'object_track_provenance') {
      const area = root.querySelector('[data-cfg="object_track_provenance"]');
      if (area) area.value = typeof value === 'object' && value
        ? Object.entries(value).map(([name, text]) => `${name}=${text}`).join('\n')
        : String(value ?? '');
      continue;
    }
    if (key === 'initial_background') {
      const select = root.querySelector('[data-cfg="initial_background_run"]');
      if (select) {
        if (![...select.options].some(option => option.value === String(value))) {
          select.insertAdjacentHTML('beforeend', `<option value="${escAttr(value)}">${esc(value)}</option>`);
        }
        select.value = value ?? '';
      }
      continue;
    }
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
        node.value = (value && typeof value === 'object') ? JSON.stringify(value) : (value ?? '');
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
  if ('seed_revision' in config && config.seed_revision) {
    const mode = root.querySelector('[data-role="seed-mode"]');
    if (mode) mode.value = 'revision';
  }
  if ('prompts_json' in config && config.prompts_json) {
    const mode = root.querySelector('[data-role="seed-mode"]');
    if (mode) mode.value = 'canvas';
  }
  if (root.querySelector('[data-role="mask-camera"]')) {
    syncMaskRevisionChoices();
    syncSeedMode();
    if (root.querySelector('[data-role="mask-source"]')?.value) {
      refreshSourceCameraChoices('mask').catch(showError);
    }
  }
  if (root.querySelector('[data-role="plate-camera"]')) {
    syncPlateMaskChoices();
    if (root.querySelector('[data-role="plate-source"]')?.value) {
      refreshSourceCameraChoices('plate').catch(showError);
    }
  }
  log('preset applied to the typed form', 'ok');
}

// ── frame-0 canvas (typed coordinates only; no SAM in the browser) ───────

function parseIds(text, name) {
  const ids = String(text || '').split(',').map(part => part.trim()).filter(Boolean)
    .map(part => Number(part));
  if (ids.some(id => !Number.isInteger(id) || id < 1)) {
    throw new Error(`${name} must be positive integer IDs.`);
  }
  if (new Set(ids).size !== ids.length) throw new Error(`${name} contains duplicate IDs.`);
  return ids;
}

function parseLines(text, name) {
  const rows = String(text || '').split('\n').map(line => line.trim()).filter(Boolean);
  return rows.map(line => {
    const at = line.indexOf('=');
    if (at <= 0 || !line.slice(at + 1).trim()) {
      throw new Error(`${name} lines must be name=value.`);
    }
    return [line.slice(0, at).trim(), line.slice(at + 1).trim()];
  });
}

function provenanceValue() {
  const text = value('provenance') || 'manual_annotation';
  if (/^[\[{]/.test(text)) {
    try { return JSON.parse(text); }
    catch { throw new Error('provenance looks like JSON but cannot be parsed.'); }
  }
  return text;
}

function declaredRoles() {
  const persons = parseIds(value('person_ids'), 'person_ids');
  const objects = parseIds(value('object_ids'), 'object_ids');
  const overlap = persons.filter(id => objects.includes(id));
  if (overlap.length) throw new Error(`IDs ${overlap.join(', ')} cannot be both person and object.`);
  return { persons, objects };
}

function resetPromptState() {
  state.prompt = null;
  const meta = root?.querySelector('[data-role="frame-meta"]');
  if (meta) meta.textContent = 'Load the decoded frame before drawing; coordinates bind to its SHA-256.';
  const list = root?.querySelector('[data-role="prompt-list"]');
  if (list) list.textContent = '';
  const saved = root?.querySelector('[data-role="prompt-saved"]');
  if (saved) saved.textContent = '';
  const canvas = root?.querySelector('[data-role="prompt-canvas"]');
  if (canvas) {
    canvas.width = 1;
    canvas.height = 1;
  }
}

async function loadPromptFrame() {
  const camera = currentMaskCamera();
  if (!camera) throw new Error('Select a camera first.');
  const source = root.querySelector('[data-role="mask-source"]')?.value
    || state.episode.path || state.episode.id;
  const width = Number(value('max_width') || 640);
  const query = `episode=${encodeURIComponent(source)}&camera=${encodeURIComponent(camera)}&max_width=${width}`;
  const meta = await api('GET', `/api/offline/prompt-frame/meta?${query}`);
  if (!meta?.width || !meta?.height || !meta?.first_rgb_sha256) {
    throw new Error('Prompt frame metadata is incomplete.');
  }
  const image = new Image();
  image.src = `/api/offline/prompt-frame?${query}`;
  await new Promise((resolve, reject) => {
    image.onload = resolve;
    image.onerror = () => reject(new Error('Cannot decode the prompt frame preview.'));
  });
  const canvas = root.querySelector('[data-role="prompt-canvas"]');
  canvas.width = meta.width;
  canvas.height = meta.height;
  state.prompt = { meta, image, annotations: {}, history: [] };
  drawPromptCanvas();
  const box = root.querySelector('[data-role="frame-meta"]');
  box.innerHTML = `frame ${meta.frame} · ${meta.width}×${meta.height} · ${meta.frames} frames
    · max_width ${meta.max_width}<br>first_rgb_sha256 <code>${esc(meta.first_rgb_sha256.slice(0, 16))}…</code>`;
  renderPromptList();
  clearError();
}

function drawPromptCanvas() {
  const canvas = root.querySelector('[data-role="prompt-canvas"]');
  if (!canvas || !state.prompt) return;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(state.prompt.image, 0, 0, canvas.width, canvas.height);
  const roles = { person: new Set(), object: new Set() };
  try {
    const declared = declaredRoles();
    declared.persons.forEach(id => roles.person.add(id));
    declared.objects.forEach(id => roles.object.add(id));
  } catch { /* incomplete role text is reported on save */ }
  for (const [key, item] of Object.entries(state.prompt.annotations)) {
    const id = Number(key);
    const color = roles.object.has(id) ? '#f59e0b' : '#22c55e';
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;
    if (item.box) {
      const [x1, y1, x2, y2] = item.box;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
    item.points.forEach((point, index) => {
      ctx.beginPath();
      ctx.arc(point[0], point[1], 3, 0, Math.PI * 2);
      ctx.fill();
      if (item.labels[index] === 0) {
        ctx.strokeStyle = '#fff';
        ctx.beginPath();
        ctx.arc(point[0], point[1], 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.strokeStyle = color;
      }
    });
    ctx.fillStyle = '#fff';
    ctx.fillText(String(id), (item.box?.[0] ?? item.points[0]?.[0] ?? 0) + 3,
      (item.box?.[1] ?? item.points[0]?.[1] ?? 0) + 12);
  }
}

function activeBinding() {
  const role = root.querySelector('[data-role="prompt-role"]')?.value || 'person';
  const id = Number(root.querySelector('[data-role="prompt-id"]')?.value);
  if (!Number.isInteger(id) || id < 1) throw new Error('Enter a positive ID to bind annotations.');
  const declared = declaredRoles();
  const list = role === 'object' ? declared.objects : declared.persons;
  if (!list.includes(id)) throw new Error(`ID ${id} is not declared in ${role}_ids.`);
  return id;
}

function annotationFor(id) {
  const key = String(id);
  if (!state.prompt.annotations[key]) {
    state.prompt.annotations[key] = { points: [], labels: [] };
  }
  return state.prompt.annotations[key];
}

function canvasPixel(event, canvas) {
  const rect = canvas.getBoundingClientRect();
  const x = Math.min(canvas.width - 1, Math.max(0,
    Math.floor((event.clientX - rect.left) * canvas.width / rect.width)));
  const y = Math.min(canvas.height - 1, Math.max(0,
    Math.floor((event.clientY - rect.top) * canvas.height / rect.height)));
  return [x, y];
}

function attachCanvas(canvas) {
  let origin = null;
  canvas.addEventListener('pointerdown', event => {
    if (!state.prompt) return;
    const tool = root.querySelector('[data-role="prompt-tool"]')?.value || 'box';
    if (tool !== 'box') return;
    origin = canvasPixel(event, canvas);
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointerup', event => {
    if (!state.prompt || !origin) return;
    const end = canvasPixel(event, canvas);
    const box = [Math.min(origin[0], end[0]), Math.min(origin[1], end[1]),
      Math.max(origin[0], end[0]), Math.max(origin[1], end[1])];
    origin = null;
    if (box[2] <= box[0] || box[3] <= box[1]) return;
    try {
      const id = activeBinding();
      const item = annotationFor(id);
      item.box = box;
      state.prompt.history.push({ id, kind: 'box' });
      drawPromptCanvas();
      renderPromptList();
      clearError();
    } catch (err) { showError(err); }
  });
  canvas.addEventListener('click', event => {
    if (!state.prompt) return;
    const tool = root.querySelector('[data-role="prompt-tool"]')?.value || 'box';
    if (tool === 'box') return;
    try {
      const id = activeBinding();
      const point = canvasPixel(event, canvas);
      const item = annotationFor(id);
      item.points.push(point);
      item.labels.push(tool === 'positive' ? 1 : 0);
      state.prompt.history.push({ id, kind: 'point' });
      drawPromptCanvas();
      renderPromptList();
      clearError();
    } catch (err) { showError(err); }
  });
}

function undoPrompt() {
  const last = state.prompt?.history.pop();
  if (!last) return;
  const item = state.prompt.annotations[String(last.id)];
  if (!item) return;
  if (last.kind === 'box') delete item.box;
  else {
    item.points.pop();
    item.labels.pop();
  }
  if (!item.box && !item.points.length) delete state.prompt.annotations[String(last.id)];
  drawPromptCanvas();
  renderPromptList();
}

function clearPrompts() {
  if (!state.prompt) return;
  state.prompt.annotations = {};
  state.prompt.history = [];
  drawPromptCanvas();
  renderPromptList();
}

function renderPromptList() {
  const box = root.querySelector('[data-role="prompt-list"]');
  if (!box) return;
  if (!state.prompt) { box.textContent = ''; return; }
  const rows = Object.entries(state.prompt.annotations).map(([id, item]) =>
    `${id}: ${item.box ? 'box' : ''}${item.box && item.points.length ? ' + ' : ''}`
    + `${item.points.length ? item.points.length + ' point(s)' : ''}`).filter(Boolean);
  box.innerHTML = rows.length ? rows.map(row => esc(row)).join('<br>')
    : 'no annotations yet';
}

async function savePromptsRun() {
  if (!state.prompt?.meta) throw new Error('Load the frame before saving prompts.');
  const declared = declaredRoles();
  if (!declared.persons.length) throw new Error('person_ids is required.');
  const ordered = [...declared.persons, ...declared.objects];
  const prompts = {};
  for (const id of ordered) {
    const item = state.prompt.annotations[String(id)];
    if (!item || (!item.box && !item.points.length)) {
      throw new Error(`Prompt ID ${id} needs a box or points.`);
    }
    const valueItem = { label: declared.persons.includes(id) ? 'person' : 'object' };
    if (item.box) valueItem.box = item.box;
    if (item.points.length) {
      valueItem.points = item.points;
      valueItem.labels = item.labels;
    }
    prompts[String(id)] = valueItem;
  }
  const source = root.querySelector('[data-role="mask-source"]')?.value || null;
  const data = await api('POST', '/api/offline/prompts', {
    episode: state.episode.path || state.episode.id,
    camera: currentMaskCamera(),
    person_ids: declared.persons,
    object_ids: declared.objects,
    prompts,
    source_episode: source,
    max_width: state.prompt.meta.max_width,
    provenance: provenanceValue(),
    first_rgb_sha256: state.prompt.meta.first_rgb_sha256,
  });
  const field = cfgEl('prompts_json');
  if (field) field.value = data.prompts_json;
  const saved = root.querySelector('[data-role="prompt-saved"]');
  if (saved) {
    saved.innerHTML = `saved prompt run <code>${esc(data.run_id)}</code> ·
      <code>${esc(data.prompts_json)}</code>`;
  }
  clearError();
  log('prompt seed saved', 'ok');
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
  if (op === 'mask_track') {
    const camera = currentMaskCamera();
    if (!camera) throw new Error('Select a camera to track.');
    const { persons, objects } = declaredRoles();
    if (!persons.length) throw new Error('person_ids is required.');
    const mode = root.querySelector('[data-role="seed-mode"]')?.value || 'canvas';
    const config = {
      camera,
      person_ids: persons,
      object_ids: objects,
      provenance: provenanceValue(),
    };
    const source = root.querySelector('[data-role="mask-source"]')?.value;
    if (source) config.source_episode = source;
    const width = value('max_width');
    if (width !== '') {
      const parsed = Number(width);
      if (!Number.isInteger(parsed) || parsed < 1 || parsed > 640) {
        throw new Error('max_width must be an integer in 1..640.');
      }
      config.max_width = parsed;
    }
    if (mode === 'revision') {
      const seed = value('seed_revision');
      if (!seed) throw new Error('Select an existing camera_masks revision.');
      config.seed_revision = seed;
    } else {
      const prompts = value('prompts_json');
      if (!prompts) throw new Error('Save the frame-0 prompts before queueing.');
      config.prompts_json = prompts;
      if (state.prompt?.meta?.max_width) config.max_width = state.prompt.meta.max_width;
    }
    for (const key of ['checkpoint', 'checkpoint_sha256', 'model', 'propagation_profile']) {
      if (value(key)) config[key] = value(key);
    }
    body.config = config;
    return body;
  }
  if (op === 'camera_plate') {
    const camera = root.querySelector('[data-role="plate-camera"]')?.value;
    const masks = value('camera_masks_run');
    if (!camera) throw new Error('Select a camera.');
    if (!masks) throw new Error('Select the camera_masks revision.');
    const config = { camera_id: camera, camera_masks_run: masks };
    const source = value('camera_episode');
    if (source) config.camera_episode = source;
    const persons = parseIds(value('person_ids'), 'person_ids');
    if (persons.length) config.person_ids = persons;
    const meshes = parseLines(value('object_meshes'), 'object_meshes');
    if (meshes.length) config.object_meshes = meshes;
    if (value('object_tracks')) config.object_tracks = value('object_tracks');
    const objectIds = listValue('object_ids');
    if (objectIds) config.object_ids = objectIds;
    const provenance = parseLines(value('object_track_provenance'), 'object_track_provenance');
    if (provenance.length) config.object_track_provenance = Object.fromEntries(provenance);
    for (const key of ['person_mask_dilation_px', 'object_hull_dilation_px', 'max_width']) {
      if (value(key) !== '') config[key] = Number(value(key));
    }
    body.config = config;
    return body;
  }
  if (op === 'background_restore') {
    const layers = value('layers_dir');
    const backend = value('backend');
    if (!layers) throw new Error('Choose a camera_plate run or enter layers_dir.');
    if (!backend) throw new Error('Select a restoration backend.');
    const config = { layers_dir: layers, backend };
    if (value('model_dir')) config.model_dir = value('model_dir');
    if (value('initial_background_run')) config.initial_background_run = value('initial_background_run');
    if (value('edit_mask')) config.edit_mask = value('edit_mask');
    body.config = config;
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

function clearError() {
  const box = el('error');
  if (box) box.innerHTML = '';
}

async function preflight() {
  const body = buildRequest();
  setBusy(true);
  clearError();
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
      · lane ${esc(req.lane || '')} · ${(req.inputs || []).length} pinned inputs
      · ${(req.upstream || []).length} upstream runs</div>
    <details class="offline-advanced"><summary>Advanced · full normalized JSON</summary>
      <pre class="offline-json">${esc(JSON.stringify(req, null, 2))}</pre>
    </details>
    <div class="hint">Read-only. Edit the typed fields above to change the request.</div>`;
  const old = container.querySelector('.offline-preview');
  if (old) old.remove();
  container.prepend(block);
}

async function submit() {
  const body = buildRequest();
  setBusy(true);
  try {
    clearError();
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
  if (jobState(job) === 'done') return 'completed';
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
    ${!videos.length && images.length ? `<div class="hint"><b>Output preview</b></div>
      <img class="offline-preview-img" alt="output preview" src="${escAttr(images[0].download)}">` : ''}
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
    state.savedDataset = state.dataset;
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
