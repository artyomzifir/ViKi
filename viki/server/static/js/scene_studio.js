// Scene preparation over recorded data. Expensive work belongs to scene-worker.
import { api, log, sessionGet as getSession, sessionPatch as patchSession } from './core.js';
import { createStudioViewport } from './studio3d.js';

let root = null, timer = null, generation = 0, selected = null;
let viewport = null, virtualCameras = [], loadedRun = null, viewLoad = 0;
let currentScene = null, workerCapabilities = {}, workerOnline = false, watchingJobId = null;
let currentMotion = null, motionLoad = 0, playTimer = null;
let objectAssets = [], objectTracks = [], currentObject = null, objectLoad = 0;
const key = 'scene-studio-v1';
const storageKey = 'viki.scene-studio.selection';
function sessionGet(name, fallback) {
  const current = getSession(name, null);
  if (current) return current;
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) || 'null');
    return saved && typeof saved === 'object' && !Array.isArray(saved) ? saved : fallback;
  } catch { return fallback; }
}
function sessionPatch(name, patch) {
  const next = patchSession(name, { ...sessionGet(name, {}), ...patch });
  try { localStorage.setItem(storageKey, JSON.stringify(next)); } catch { /* private storage may be disabled */ }
  return next;
}
const el = name => root?.querySelector(`[data-role="${name}"]`);
const query = params => new URLSearchParams(params).toString();

function error(e) {
  if (el('status')) el('status').textContent = e.message || String(e);
  log(`Scene Studio: ${e.message || e}`, 'error');
}

export function mount(view) {
  generation++;
  root = document.createElement('div');
  root.className = 'scene-studio-tab';
  root.innerHTML = `
    <aside class="scene-controls">
      <section class="calib-sec">
        <div class="calib-sec-title">Scene Studio</div>
        <label>Dataset<select data-role="dataset"></select></label>
        <label>Recording<select data-role="episode"></select></label>
        <button data-role="inspect">Inspect recording</button>
        <div class="hint" data-role="inspection">Choose a recorded episode.</div>
      </section>
      <section class="calib-sec">
        <div class="calib-sec-title">Reconstruction inputs</div>
        <label>Frames per camera · 0 = all<input data-role="frames" type="number" min="0" max="10000000" value="24"></label>
        <label>Maximum image width<input data-role="width" type="number" min="32" max="4096" value="640"></label>
        <label>Seed voxel size, m<input data-role="voxel" type="number" min="0.0001" max="1" step="0.001" value="0.01"></label>
        <button class="primary" data-role="prepare" disabled>Prepare RGB-D</button>
        <div class="hint">Uses measured depth and recorded camera calibration. The original recording is preserved.</div>
      </section>
      <section class="calib-sec">
        <div class="calib-sec-title">Saved runs</div>
        <select data-role="runs"></select>
        <div class="hint" data-role="run-info">No run selected.</div>
        <a data-role="download" hidden>Download initial geometry</a>
      </section>
      <section class="calib-sec">
        <div class="calib-sec-title">Background reconstruction</div>
        <label>Hidden background colour<select data-role="restoration"><option value="lama">Neural restoration · LaMa</option><option value="migan">MI-GAN · mask inpainting</option><option value="flux_klein">FLUX.2 Klein 4B · object removal</option><option value="telea">Interpolation baseline</option></select></label>
        <label>Person mask<select data-role="person-backend"><option value="sam2">Semantic prompts + SAM 2.1</option><option value="deeplab">Semantic baseline</option></select></label>
        <button data-role="clean" disabled>Remove person and moving foreground</button>
        <label>Optimization steps<input data-role="iterations" type="number" min="1" value="30000"></label>
        <label>Representation<select data-role="backend"><option value="3dgs">3D Gaussian Splatting</option><option value="2dgs">2D Gaussian Splatting · surfaces</option></select></label>
        <label>Gaussian population<select data-role="population"><option value="adaptive">Adaptive · GPU memory budget</option><option value="fixed">Fixed baseline</option></select></label>
        <label>Measured depth loss weight<input data-role="depth-weight" type="number" min="0.001" max="10" step="0.05" value="0.3"></label>
        <button class="primary" data-role="train" disabled>Train Gaussian background</button>
        <a data-role="evaluation" hidden target="_blank" rel="noopener">Evaluation results</a>
        <a data-role="heldout-evaluation" hidden target="_blank" rel="noopener">Reserved-camera evaluation</a>
        <div class="hint" data-role="heldout-summary"></div>
        <div class="hint" data-role="training-hint">Select prepared RGB-D inputs to clean the background.</div>
      </section>
      <section class="calib-sec">
        <div class="calib-sec-title">Object assets</div>
        <label>Recorded object<select data-role="object-id"></select></label>
        <button data-role="build-object" disabled>Reconstruct measured surface</button>
        <label>Saved object asset<select data-role="object-assets"></select></label>
        <button data-role="object-background" disabled>Rebuild background without object</button>
        <button data-role="load-object" disabled>Preview object motion</button>
        <label>Object frame<input data-role="object-frame" type="range" min="0" max="0" value="0" disabled></label>
        <div class="hint" data-role="object-info">Object tracks and surface assets will appear here.</div>
        <div class="hint" data-role="object-time"></div>
        <a data-role="object-download" hidden>Download observed object mesh</a>
      </section>
      <section class="calib-sec">
        <div class="calib-sec-title">Robot motion</div>
        <select data-role="plan"></select>
        <button data-role="load-plan" disabled>Preview selected plan</button>
        <label>Plan frame<input data-role="plan-frame" type="range" min="0" max="0" value="0" disabled></label>
        <button data-role="play-plan" disabled>Play</button>
        <div class="hint" data-role="motion-info">Load a trained background to compose a saved plan.</div>
        <div class="hint">Archived robot and gripper poses. Object motion, contact shadows and final render validation are pending.</div>
      </section>
      <section class="calib-sec">
        <div class="calib-sec-title">Virtual recording cameras</div>
        <button data-role="capture" disabled>Add current view</button>
        <button data-role="orbit-view">Orbit view</button>
        <div data-role="virtual-cameras" class="hint">Load prepared geometry first.</div>
        <label>Exposure, EV<input data-role="exposure" type="number" min="-8" max="8" step="0.25" value="0"></label>
        <button data-role="save-recipe" disabled>Save scene draft</button>
        <select data-role="recipes"></select>
        <button data-role="restore-recipe">Restore selected draft</button>
        <div class="hint" data-role="recipe-status">Camera drafts are versioned separately from reconstruction inputs.</div>
      </section>
    </aside>
    <section class="scene-content">
      <div class="scene-viewport" data-role="viewport"></div>
      <div class="hint" data-role="asset-caption">Metric depth initialization · untrained · original foreground retained</div>
      <div class="scene-toolbar">
        <label>Camera<select data-role="camera"></select></label>
        <label>Frame<input data-role="frame" type="number" min="0" value="0"></label>
        <button data-role="preview">Load frame</button>
      </div>
      <div class="scene-previews">
        <figure><figcaption>Recorded RGB</figcaption><img data-role="rgb" alt="Recorded RGB preview"></figure>
        <figure><figcaption>Measured depth · invalid pixels black</figcaption><img data-role="depth" alt="Registered measured depth preview"></figure>
      </div>
      <div class="scene-previews" data-role="asset-previews" hidden>
        <figure><figcaption data-role="asset-preview-label">Prepared background</figcaption><img data-role="asset-rgb" alt="Background reconstruction preview"></figure>
        <figure data-role="mask-figure"><figcaption>Excluded foreground</figcaption><img data-role="asset-mask" alt="Neural and temporal foreground mask"></figure>
      </div>
      <div class="calib-sec-title">Preparation status</div>
      <div data-role="worker" class="hint"></div>
      <pre data-role="status">Waiting for a recording.</pre>
      <div data-role="jobs" class="scene-jobs"></div>
    </section>`;
  view.append(root);
  try { viewport = createStudioViewport(el('viewport')); } catch (e) { error(e); }
  const saved = sessionGet(key, {});
  watchingJobId = saved.jobId || null;
  for (const field of ['frames', 'width', 'voxel']) {
    if (saved[field]) el(field).value = saved[field];
    el(field).addEventListener('change', () => sessionPatch(key, { [field]: el(field).value }));
  }
  el('dataset').addEventListener('change', () => loadEpisodes().catch(error));
  el('episode').addEventListener('change', () => inspect().catch(error));
  el('inspect').addEventListener('click', () => inspect().catch(error));
  el('preview').addEventListener('click', preview);
  el('camera').addEventListener('change', preview);
  el('prepare').addEventListener('click', () => prepare().catch(error));
  el('runs').addEventListener('change', () => showRun().catch(error));
  el('clean').addEventListener('click', () => enqueueStage('clean').catch(error));
  el('train').addEventListener('click', () => enqueueStage('train').catch(error));
  el('build-object').addEventListener('click', () => buildObject().catch(error));
  el('object-assets').addEventListener('change', () => { resetObject(); syncObjectControls(); });
  el('object-background').addEventListener('click', () => rebuildObjectBackground().catch(error));
  el('load-object').addEventListener('click', () => loadObject().catch(error));
  el('object-frame').addEventListener('input', () => {
    if (!currentObject || currentMotion) return;
    showObjectTime(currentObject.motion.timestamps_us[Number(el('object-frame').value)]);
  });
  el('load-plan').addEventListener('click', () => loadMotion().catch(error));
  el('plan').addEventListener('change', resetMotion);
  el('plan-frame').addEventListener('input', showMotionFrame);
  el('play-plan').addEventListener('click', playMotion);
  el('capture').addEventListener('click', () => {
    virtualCameras.push(viewport.captureCamera(`view_${Date.now()}`));
    renderCameras();
  });
  el('exposure').addEventListener('input', () => viewport?.setExposure(Number(el('exposure').value)));
  el('orbit-view').addEventListener('click', () => viewport?.orbitView());
  el('save-recipe').addEventListener('click', () => saveRecipe().catch(error));
  el('restore-recipe').addEventListener('click', () => restoreRecipe().catch(error));
  loadDatasets().catch(error);
  poll().catch(error);
  timer = setInterval(() => poll().catch(error), 2000);
}

export function unmount() {
  generation++;
  clearInterval(timer);
  resetMotion();
  resetObject();
  viewport?.dispose();
  viewport = null;
  loadedRun = null;
  currentScene = null;
  viewLoad++;
  root = null;
  selected = null;
}

function options(select, items, value, label) {
  select.replaceChildren(...items.map(item => new Option(label(item), value(item))));
}

async function loadDatasets() {
  const token = generation;
  const result = await api('GET', '/api/datasets');
  if (!root || token !== generation) return;
  options(el('dataset'), result.datasets, d => d.name, d => d.name);
  const previous = sessionGet(key, {}).dataset;
  if (result.datasets.some(d => d.name === previous)) el('dataset').value = previous;
  await loadEpisodes();
}

async function loadEpisodes() {
  const dataset = el('dataset').value, token = ++generation;
  sessionPatch(key, { dataset });
  const result = await api('GET', `/api/datasets/${encodeURIComponent(dataset)}/episodes`);
  if (!root || token !== generation) return;
  options(el('episode'), result.episodes.filter(e => e.has?.raw), e => e.path, e => e.id);
  const previous = sessionGet(key, {}).episode;
  if ([...el('episode').options].some(o => o.value === previous)) el('episode').value = previous;
  await inspect();
}

async function inspect() {
  const episode = el('episode').value, token = ++generation;
  selected = episode || null;
  loadedRun = null;
  currentScene = null;
  resetMotion();
  resetObject();
  objectAssets = []; objectTracks = [];
  el('object-assets').replaceChildren(); el('object-id').replaceChildren();
  syncTrainingControls();
  virtualCameras = [];
  el('prepare').disabled = true;
  if (!selected) { el('inspection').textContent = 'No recorded episodes in this dataset.'; return; }
  sessionPatch(key, { episode });
  el('status').textContent = 'Inspecting recorded RGB-D…';
  const result = await api('GET', `/api/scene-studio/inspect?${query({ episode })}`);
  if (!root || token !== generation) return;
  options(el('camera'), result.cameras, c => c.id, c => `${c.id} · ${c.frames} frames`);
  el('inspection').textContent = `${result.cameras.length} cameras · ${result.coordinate_frame} · measured depth in metres`;
  el('status').textContent = JSON.stringify(result, null, 2);
  el('prepare').disabled = !result.ready;
  el('frame').value = 0;
  el('frame').max = Math.max(0, (result.cameras[0]?.frames || 1)-1);
  preview();
  await loadRuns();
  await loadRecipes();
  await loadPlans();
  await loadObjects();
}

function preview() {
  if (!root || !selected || !el('camera').value) return;
  const params = { episode: selected, camera: el('camera').value, frame: el('frame').value };
  for (const channel of ['rgb', 'depth']) {
    const img = el(channel);
    img.onerror = () => { if (root) el('status').textContent = 'This frame could not be loaded. Check its camera, frame number and calibration.'; };
    img.src = `/api/scene-studio/preview?${query({ ...params, channel })}`;
  }
}

async function prepare() {
  if (!selected) return;
  const result = await api('POST', '/api/scene-studio/prepare', {
    episode: selected, max_frames: Number(el('frames').value),
    seed_every: Number(el('frames').value) === 0 ? 30 : 1,
    max_width: Number(el('width').value), voxel_m: Number(el('voxel').value),
  });
  if (!root) return;
  el('status').textContent = `Preparation queued: ${result.id}`;
  watchingJobId = result.id;
  sessionPatch(key, { jobId: result.id });
  await poll();
}

async function loadRuns(preferred) {
  if (!selected) return;
  const episode = selected, token = generation;
  const result = await api('GET', `/api/scene-studio/runs?${query({ episode })}`);
  if (!root || token !== generation || episode !== selected) return;
  const old = preferred || el('runs').value;
  options(el('runs'), result.runs.filter(r => r.state === 'done'), r => r.run_id, r => `${r.stage || 'reconstruction'} · ${r.run_id} · ${r.freshness.state}`);
  if ([...el('runs').options].some(o => o.value === old)) el('runs').value = old;
  await showRun();
}

async function showRun() {
  const run = el('runs').value, episode = selected, token = generation;
  el('download').hidden = !run;
  if (!run) { el('run-info').textContent = 'No completed reconstruction input runs.'; return; }
  const base = `/api/scene-studio/artifacts/${encodeURIComponent(run)}/`;
  const result = await api('GET', `${base}scene.json?${query({ episode })}`);
  if (!root || token !== generation || run !== el('runs').value) return;
  currentScene = result;
  loadHeldoutEvaluation().catch(error);
  if (result.object_run_id && [...el('object-assets').options].some(o => o.value === result.object_run_id)) el('object-assets').value = result.object_run_id;
  const kind = result.metrics.asset_kind;
  const trained = !!result.metrics.trained_gaussians;
  el('load-plan').disabled = !trained || !el('plan').value;
  el('run-info').textContent = trained
    ? `${result.metrics.final_gaussians ?? result.metrics.seed_points} optimized Gaussians · ${result.metrics.iterations} steps · measured depth supervision`
    : `${result.metrics.observations} RGB-D observations · ${result.metrics.seed_points} seed points · ${kind === 'foreground_filtered_rgbd' ? 'foreground masks and temporal completion applied' : 'initialization; foreground retained'}`;
  el('asset-caption').textContent = trained ? `Trained ${result.metrics.backend || '3dgs'} background${result.metrics.backend === '2dgs' ? ' · approximate thin-splat web preview' : ''} · inspect validation renders`
    : kind === 'foreground_filtered_rgbd' ? 'Filtered RGB-D initialization · Gaussian training pending'
    : 'Metric depth initialization · untrained · original foreground retained';
  el('download').href = `${base}${trained ? 'gaussians.ply' : 'seed.ply'}?${query({ episode })}`;
  el('download').download = trained ? 'gaussians.ply' : 'seed.ply';
  el('download').textContent = trained ? 'Download trained Gaussians' : 'Download seed geometry';
  el('evaluation').hidden = !trained;
  el('evaluation').href = `${base}evaluation.json?${query({ episode })}`;
  syncTrainingControls();
  syncObjectControls();
  el('asset-previews').hidden = kind === 'measured_rgbd_initialization';
  el('mask-figure').hidden = trained;
  if (kind === 'foreground_filtered_rgbd') {
    const c = result.cameras[0].id;
    el('asset-preview-label').textContent = `Background target · ${result.metrics.restoration} · measured depth preserved`;
    el('asset-rgb').src = `${base}previews/${encodeURIComponent(c)}.jpg?${query({ episode })}`;
    el('asset-mask').src = `${base}previews/${encodeURIComponent(c)}-masks.jpg?${query({ episode })}`;
  } else if (trained) {
    const evaluation = await api('GET', `${base}evaluation.json?${query({ episode })}`);
    if (!root || token !== generation || run !== el('runs').value) return;
    const sample = evaluation.frames.find(f => f.split === 'temporal_holdout') || evaluation.frames[0];
    if (sample) {
      el('asset-preview-label').textContent = `${sample.split} · ${sample.camera} · frame ${sample.frame} · depth RMSE ${sample.depth_rmse_observed_m == null ? 'unknown' : (sample.depth_rmse_observed_m*1000).toFixed(1)+' mm'} (observed pixels)`;
      el('asset-rgb').src = `${base}previews/${sample.split}-${encodeURIComponent(sample.camera)}-${String(sample.frame).padStart(6,'0')}.jpg?${query({ episode })}`;
    }
  }
  el('capture').disabled = !viewport;
  el('save-recipe').disabled = !viewport;
  if (viewport && loadedRun !== run) {
    resetMotion();
    resetObject();
    loadedRun = run;
    virtualCameras = structuredClone(result.cameras);
    renderCameras();
    const loadId = ++viewLoad;
    const isGaussian = !!result.gaussian_seed;
    try {
      await viewport.load(`${base}${isGaussian ? result.gaussian_seed : 'seed.ply'}?${query({ episode })}`, result.bounds, { gaussian: isGaussian });
    } catch (e) {
      if (root && loadId === viewLoad) { loadedRun = null; error(e); }
    }
  }
  syncAssetCaption();
}

function syncAssetCaption() {
  if (!root || !currentScene?.metrics?.trained_gaussians) return;
  const motion = currentMotion && currentObject ? 'recorded robot/object motion'
    : currentMotion ? 'archived robot motion' : currentObject ? 'recorded object motion' : 'robot/object composition pending';
  el('asset-caption').textContent = `Trained background · ${motion} · contact, lighting and final render validation pending`;
}

function syncTrainingControls() {
  if (!root) return;
  const kind = currentScene?.metrics?.asset_kind;
  el('clean').disabled = kind !== 'measured_rgbd_initialization' || !workerOnline || !workerCapabilities.neural_masks;
  el('train').disabled = kind !== 'foreground_filtered_rgbd' || !workerOnline || !workerCapabilities.gaussian_training;
  el('training-hint').textContent = !workerOnline ? 'The background preparation worker is offline.'
    : !workerCapabilities.neural_masks ? 'This worker supports RGB-D preparation; neural reconstruction is unavailable.'
    : kind === 'measured_rgbd_initialization' ? 'Remove foreground before background training.'
    : kind === 'foreground_filtered_rgbd' ? 'Ready for depth-supervised Gaussian training.'
    : kind === 'trained_gaussians' ? 'Background trained. Inspect validation renders before composing robot motion.'
    : 'Select a completed preparation run.';
}

function resetObject() {
  objectLoad++; currentObject = null;
  viewport?.loadObject(null);
  if (!root) return;
  el('object-frame').disabled = true;
  el('object-time').textContent = '';
  syncAssetCaption();
}

function syncObjectControls() {
  if (!root) return;
  const kind = currentScene?.metrics?.asset_kind;
  const asset = objectAssets.find(a => a.run_id === el('object-assets').value);
  const current = asset?.freshness.state === 'current';
  el('build-object').disabled = !workerOnline || !objectTracks.length || !['foreground_filtered_rgbd','trained_gaussians'].includes(kind);
  el('object-background').disabled = !workerOnline || !workerCapabilities.neural_masks || !current;
  el('load-object').disabled = !viewport || kind !== 'trained_gaussians' || !current || currentScene.object_run_id !== asset.run_id;
  el('object-download').hidden = !asset;
  if (asset) {
    el('object-download').href = `/api/scene-studio/object-assets/${asset.run_id}/object.ply?${query({episode:selected})}`;
    const prior = /oracle|reference/i.test(JSON.stringify(asset.prior_provenance)) ? 'reference/oracle-assisted prior' : 'supplied pose prior';
    el('object-info').textContent = `${asset.metrics.vertices} measured vertices · ${asset.metrics.triangles} triangles · ${prior} · open surface. ${currentScene?.object_run_id === asset.run_id ? 'Background excludes this object.' : 'Rebuild the background without this object, then train it.'}`;
  } else el('object-info').textContent = objectTracks.length ? 'Select an object and reconstruct its surface from measured RGB-D.' : 'Object models/tracks are needed from scene perception or supplied data.';
}

async function loadObjects(preferred) {
  const episode = selected, token = generation;
  if (!episode) return;
  const data = await api('GET', `/api/scene-studio/objects?${query({episode})}`);
  if (!root || token !== generation || episode !== selected) return;
  objectAssets = data.assets; objectTracks = data.tracks.objects;
  options(el('object-id'), objectTracks, o => o.object_id, o => `${o.object_id} · ${o.label} · confidence ${o.median_confidence.toFixed(2)}`);
  const previous = preferred || currentScene?.object_run_id || el('object-assets').value;
  options(el('object-assets'), objectAssets, a => a.run_id, a => `${a.object_id} · ${a.run_id} · ${a.freshness.state}`);
  if ([...el('object-assets').options].some(o => o.value === previous)) el('object-assets').value = previous;
  syncObjectControls();
}

async function buildObject() {
  const job = await api('POST','/api/scene-studio/objects',{episode:selected,source_run_id:el('runs').value,object_id:Number(el('object-id').value)});
  watchingJobId = job.id; sessionPatch(key,{jobId:job.id});
  el('status').textContent = `Object reconstruction queued: ${job.id}`;
  await poll();
}

async function rebuildObjectBackground() {
  const asset = objectAssets.find(a => a.run_id === el('object-assets').value);
  if (!asset) return;
  const job = await api('POST','/api/scene-studio/clean',{episode:selected,source_run_id:asset.prepared_run_id,
    object_run_id:asset.run_id,inpaint_backend:el('restoration').value});
  watchingJobId = job.id; sessionPatch(key,{jobId:job.id});
  el('status').textContent = `Object-free background queued: ${job.id}`;
  await poll();
}

async function loadObject(runId = el('object-assets').value) {
  resetObject();
  if (!runId || currentScene?.object_run_id !== runId) throw new Error('Train a background prepared without this object before composition.');
  const episode = selected, token = generation, load = objectLoad;
  const data = await api('GET', `/api/scene-studio/object-assets/${runId}/motion?${query({episode})}`);
  if (!root || token !== generation || load !== objectLoad) return;
  await viewport?.loadObject(`/api/scene-studio/object-assets/${runId}/object.ply?${query({episode})}`,data);
  if (!root || token !== generation || load !== objectLoad) return;
  currentObject = {runId,motion:data};
  syncAssetCaption();
  el('object-assets').value = runId;
  el('object-frame').max = data.timestamps_us.length-1;
  el('object-frame').disabled = !!currentMotion;
  showObjectTime(currentMotion ? currentMotion.timestamps_us[Number(el('plan-frame').value)] : data.timestamps_us[0]);
}

function showObjectTime(stamp) {
  if (!currentObject || !root) return;
  const data = currentObject.motion, index = data.timestamps_us.indexOf(stamp);
  const visible = viewport?.setObjectTimestamp(stamp);
  if (index >= 0) el('object-frame').value = index;
  el('object-time').textContent = index < 0 ? 'No exact object timestamp; object hidden.'
    : `Object ${data.object_id} · ${index+1}/${data.timestamps_us.length} · confidence ${data.confidence[index].toFixed(2)} · ${visible ? 'recorded pose' : 'uncertain pose; hidden'}`;
}

function resetMotion() {
  motionLoad++;
  clearInterval(playTimer); playTimer = null;
  currentMotion = null;
  viewport?.loadRobot(null);
  if (!root) return;
  el('plan-frame').disabled = true;
  el('play-plan').disabled = true;
  el('play-plan').textContent = 'Play';
  el('motion-info').textContent = 'Load a trained background to compose a saved plan.';
  el('object-frame').disabled = !currentObject;
  syncAssetCaption();
}

async function loadPlans() {
  const episode = selected, token = generation;
  const result = await api('GET', `/api/scene-studio/plans?${query({episode})}`);
  if (!root || token !== generation || selected !== episode) return;
  const plans = result.plans.filter(p => p.run_id && p.state === 'current');
  options(el('plan'), plans, p => p.run_id, p => `${p.plan_id} · ${p.run_id}`);
  el('load-plan').disabled = !plans.length || !currentScene?.metrics?.trained_gaussians;
}

async function loadMotion(planId = el('plan').value) {
  resetMotion();
  if (!planId || !selected || !currentScene?.metrics?.trained_gaussians) return;
  const episode = selected, run = el('runs').value, token = generation, load = motionLoad;
  el('motion-info').textContent = 'Loading archived robot assembly…';
  const data = await api('GET', `/api/scene-studio/motion?${query({episode,reconstruction_run_id:run,plan_id:planId})}`);
  if (!root || token !== generation || load !== motionLoad || selected !== episode || run !== el('runs').value) return;
  await viewport?.loadRobot(data);
  if (!root || token !== generation || load !== motionLoad) return;
  currentMotion = data;
  el('plan').value = data.plan_run_id;
  el('plan-frame').max = data.q.length-1;
  el('plan-frame').value = 0;
  el('plan-frame').disabled = false;
  el('play-plan').disabled = false;
  el('object-frame').disabled = true;
  syncAssetCaption();
  showMotionFrame();
}

function showMotionFrame() {
  if (!currentMotion || !root) return;
  const index = Number(el('plan-frame').value);
  viewport?.setRobotFrame(index);
  const seconds = (currentMotion.timestamps_us[index]-currentMotion.timestamps_us[0])/1e6;
  showObjectTime(currentMotion.timestamps_us[index]);
  const rmse = currentMotion.tracking_metrics?.position_rmse_mm;
  const tracking = Number.isFinite(rmse) ? ` · palm/TCP tracking RMS ${rmse.toFixed(1)} mm` : '';
  el('motion-info').textContent = `${currentMotion.robot_key} + ${currentMotion.gripper_model} · ${index+1}/${currentMotion.q.length} · ${seconds.toFixed(3)} s · ${currentMotion.solver_status || 'unknown'}${tracking}`;
}

function playMotion() {
  if (playTimer) { clearInterval(playTimer); playTimer = null; el('play-plan').textContent = 'Play'; return; }
  if (!currentMotion) return;
  const index = Number(el('plan-frame').value), stamps = currentMotion.timestamps_us;
  const started = performance.now(), offset = index === stamps.length-1 ? 0 : (stamps[index]-stamps[0])/1000;
  el('play-plan').textContent = 'Pause';
  playTimer = setInterval(() => {
    const elapsed = (performance.now()-started+offset)*1000+stamps[0];
    let frame = 0;
    while (frame+1 < stamps.length && stamps[frame+1] <= elapsed) frame++;
    el('plan-frame').value = frame;
    showMotionFrame();
    if (frame === stamps.length-1) { clearInterval(playTimer); playTimer = null; el('play-plan').textContent = 'Play'; }
  }, 1000/30);
}

async function loadHeldoutEvaluation() {
  el('heldout-evaluation').hidden = true;
  el('heldout-summary').textContent = '';
  if (!currentScene?.metrics?.trained_gaussians) return;
  const episode = selected, run = currentScene.run_id;
  const result = await api('GET', `/api/scene-studio/evaluations?${query({episode})}`);
  if (!root || selected !== episode || currentScene?.run_id !== run) return;
  const found = result.evaluations.find(r => r.training_run_id === run && r.state === 'done');
  if (!found) { el('heldout-summary').textContent = 'Reserved camera: evaluation pending.'; return; }
  const m = found.metrics;
  el('heldout-evaluation').hidden = false;
  el('heldout-evaluation').href = `/api/scene-studio/artifacts/${encodeURIComponent(found.run_id)}/evaluation.json?${query({episode})}`;
  const psnr = Number.isFinite(m.psnr_background_db) ? m.psnr_background_db.toFixed(2) : 'n/a';
  const depth = Number.isFinite(m.depth_rmse_background_m) ? (1000*m.depth_rmse_background_m).toFixed(1) : 'n/a';
  const role = m.heldout_used_for_model_selection ? 'development validation' : 'reserved-camera test';
  el('heldout-summary').textContent = `${role} · ${m.frames} frames · background PSNR ${psnr} dB · measured-depth RMSE ${depth} mm · ${found.freshness.state}. Estimated foreground is excluded.`;
}

async function enqueueStage(action) {
  if (!selected || !currentScene) return;
  const body = { episode: selected, source_run_id: el('runs').value };
  if (action === 'train') {
    body.iterations = Number(el('iterations').value);
    body.depth_weight = Number(el('depth-weight').value);
    body.backend = el('backend').value;
    body.adaptive = body.backend === '2dgs' || el('population').value === 'adaptive';
    body.sh_degree = body.adaptive ? 3 : 1;
    body.max_gaussians = body.adaptive ? 1000000 : 150000;
  } else {
    body.inpaint_backend = el('restoration').value;
    body.person_backend = el('person-backend').value;
    body.semantic_objects = false;
    body.seed_max_points = 1000000;
    body.seed_every = Number(el('frames').value) === 0 ? 30 : 1;
  }
  const job = await api('POST', `/api/scene-studio/${action}`, body);
  if (!root) return;
  watchingJobId = job.id;
  sessionPatch(key, { jobId: job.id });
  el('status').textContent = `${action === 'clean' ? 'Background cleaning' : 'Gaussian training'} queued: ${job.id}`;
  await poll();
}

function renderCameras() {
  if (!root) return;
  viewport?.showCameras(virtualCameras);
  el('virtual-cameras').replaceChildren(...virtualCameras.map(c => {
    const row = document.createElement('div');
    row.className = 'scene-job';
    const label = document.createElement('span');
    label.textContent = `${c.id} · ${c.width}×${c.height}`;
    const remove = document.createElement('button');
    const show = document.createElement('button');
    show.textContent = 'View';
    show.onclick = () => viewport?.viewCamera(c);
    remove.textContent = 'Remove';
    remove.onclick = () => { virtualCameras = virtualCameras.filter(v => v.id !== c.id); renderCameras(); };
    row.append(label, show, remove);
    return row;
  }));
}

async function saveRecipe() {
  const episode = selected, token = generation;
  const recipe = await api('POST', '/api/scene-studio/recipes', {
    episode, reconstruction_run_id: el('runs').value,
    cameras: virtualCameras, exposure_ev: Number(el('exposure').value),
    plan_id: currentMotion?.plan_run_id || null,
    object_run_id: currentObject?.runId || null,
  });
  if (!root || token !== generation) return;
  await loadRecipes(recipe.run_id);
  el('recipe-status').textContent = `Saved draft ${recipe.run_id}. ${recipe.object_run_id ? 'Object track pinned. Contact and final rendering validation pending.' : recipe.plan_run_id ? 'Robot motion pinned. Object composition and final rendering pending.' : 'Robot composition pending.'}`;
}

async function loadRecipes(preferred) {
  const episode = selected, token = generation;
  if (!episode) return;
  const result = await api('GET', `/api/scene-studio/recipes?${query({ episode })}`);
  if (!root || token !== generation) return;
  options(el('recipes'), result.recipes, r => r.run_id, r => `${r.run_id} · ${r.freshness.state}`);
  if (preferred) el('recipes').value = preferred;
}

async function restoreRecipe() {
  const episode = selected, id = el('recipes').value, token = generation;
  if (!episode || !id) return;
  const result = await api('GET', `/api/scene-studio/recipes?${query({ episode })}`);
  if (!root || token !== generation) return;
  const recipe = result.recipes.find(r => r.run_id === id);
  if (!recipe) return;
  el('runs').value = recipe.reconstruction_run_id;
  if (el('runs').value !== recipe.reconstruction_run_id) throw new Error('The draft references unavailable reconstruction inputs.');
  await showRun();
  if (!root || token !== generation) return;
  virtualCameras = structuredClone(recipe.cameras);
  el('exposure').value = recipe.appearance.exposure_ev;
  viewport?.setExposure(recipe.appearance.exposure_ev);
  renderCameras();
  if (recipe.plan_run_id) await loadMotion(recipe.plan_run_id);
  if (recipe.object_run_id) await loadObject(recipe.object_run_id);
  el('recipe-status').textContent = `Restored draft ${id} · ${recipe.freshness.state}`;
}

async function poll() {
  const episode = selected, token = generation;
  const result = await api('GET', `/api/scene-studio/jobs${episode ? `?${query({ episode })}` : ''}`);
  if (!root || token !== generation || episode !== selected) return;
  workerOnline = result.worker.online;
  workerCapabilities = result.worker.capabilities || {};
  syncTrainingControls();
  syncObjectControls();
  el('worker').textContent = result.worker.online ? 'Preparation worker online' : 'Preparation worker is offline. Queued requests are saved.';
  const previous = el('jobs').dataset.signature;
  const signature = JSON.stringify(result.jobs.map(j => [j.id, j.state, j.progress]));
  if (signature === previous) return;
  el('jobs').dataset.signature = signature;
  el('jobs').replaceChildren(...result.jobs.slice(0, 12).map(j => {
    const row = document.createElement('div');
    row.className = 'scene-job';
    const text = document.createElement('span');
    const phase = j.progress.stage || j.kind;
    const download = phase.includes('download') && j.progress.download_bytes
      ? ` · ${(j.progress.download_bytes/1048576).toFixed(0)} MB${j.progress.download_total_bytes ? ` / ${(j.progress.download_total_bytes/1048576).toFixed(0)} MB` : ''}` : '';
    text.textContent = `${j.state} · ${phase} ${j.progress.frame ?? ''}/${j.progress.total ?? ''}${download}${j.error ? ` · ${j.error.slice(0,220)}${j.error.length > 220 ? '…' : ''}` : ''}`;
    row.append(text);
    if (['queued', 'running'].includes(j.state)) {
      const cancel = document.createElement('button');
      cancel.textContent = j.cancel_requested ? 'Cancelling…' : 'Cancel';
      cancel.disabled = j.cancel_requested;
      cancel.onclick = () => api('POST', `/api/scene-studio/jobs/${j.id}/cancel`).then(poll).catch(error);
      row.append(cancel);
    }
    return row;
  }));
  const watched = result.jobs.find(j => j.id === watchingJobId);
  if (watched && ['done','error','cancelled','interrupted'].includes(watched.state)) {
    watchingJobId = null;
    sessionPatch(key, { jobId: null });
    if (episode && watched.state === 'done') {
      if (watched.kind === 'scene_objects') await loadObjects(watched.result.run_id);
      else { await loadRuns(watched.result.run_id); await loadObjects(); }
    }
  } else if (episode && result.jobs.some(j => j.state === 'done')) await loadRuns();
}
