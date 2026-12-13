# Архитектура и контракты ViKi

Практическая карта: слои, правила зависимостей, артефакты на диске, DTO в памяти,
точные схемы `.npz`/`.h5`, провенанс и точки расширения.

Документ собран по коду (файлы и строки указаны), а не по README. Если код и этот
документ расходятся — прав код; обновляйте таблицу вместе с изменением схемы.

---

## 1. Закон зависимостей

```
contracts.py  ←  любая стадия (импорт DTO/Protocol/ключей схем)
     ↑
package A  ──импортирует только публичный __init__──►  package B
     ✗  внутренние модули соседа импортировать нельзя
```

- `viki/contracts.py` — **единственный** общий модуль. Зависит только от `numpy`
  (и `cv2` внутри одного property). Из `viki.*` не импортирует ничего.
- Листовая зависимость: `render/` — только `contracts` + numpy/cv2/matplotlib,
  поэтому тестируется без железа.
- `server/` зависит от всех, **от него не зависит никто**.
- Внутри сервера иерархия строго сверху вниз:
  `routes/` → `deps.py` → `streams.py` → `render/` → `config.py`.
- Стадии не вызывают друг друга напрямую «по цепочке», кроме оркестраторов
  (`perception/run.py`, `cli.py:_cmd_run`, серверный `jobs.py`).

Проверка правила: `grep -rn "from viki\.\(cameras\|perception\|prepare\|retarget\)\.\w" viki/`
не должен находить импортов внутренностей соседей вне их пакета.

---

## 2. Карта пакетов

| Пакет | Роль | Публичный вход (`__init__`) |
|---|---|---|
| `cameras/` | единственный, кто трогает SDK камер | `CameraBackend`, `CameraManager`, `MultiCameraSync`, `Frame`, `SyncedFrameGroup` |
| `calibration/` | интринсики/экстринсики, пресеты, фон | `background_depth` (+ внутренние `CalibrationManager`) |
| `perception/` | `raw/` → `rec.npz`, облако, сегментация, object models, hand fit | `extract` нет в `__init__`; экспортируются DTO, `HandPoseBackend`, `load_backend`, `scene_*`, `build_object_models`, `generate_auto_prompts` |
| `prepare/` | `rec.npz` → `cln.npz` | `PreparationPipeline`, `estimate_fps`, `object_relative` |
| `retarget/` | `cln.npz` → `plan.h5` | `RetargetConfig`, `retarget_episode`, `retarget_prerequisite_errors`, plans/archive/adapters/robots/grippers |
| `replay/` | `plan.h5` → `replay.h5` (dry-run) | `replay_episode`, `RobotDriver`, `DryRunDriver`, `screen`, `Verdict` |
| `export/` | `episodes/*` → `datasets/*` | `export_trajectories`, `export_dataset` |
| `benchmark/` | импорт HO-Cap + оценка | `ImportResult`, `import_sequence`, `render_report`, `evaluate_episode` |
| `render/` | чистая пиксельная работа | `DepthColorizer`, `DepthStabilizer`, `Undistorter`, `mjpeg_chunk`, `placeholder` |
| `server/` | транспорт FastAPI, очередь задач | — |

Кросс-пакетные модули: `contracts.py`, `config.py`, `episode.py`, `runs.py`,
`dsp.py`, `gripper.py`, `labeling.py`, `datasets.py`, `object_centric.py`, `cli.py`.

---

## 3. Артефактная цепочка

```mermaid
flowchart LR
    R[raw/] -->|extract| REC[rec.npz]
    R -->|cloud| CLOUD[cloud/]
    R -->|segment| SEG[intermediates/segmentation/<br/>masks]
    SEG -->|object| OM[object_models.npz]
    REC -->|prepare| CLN[cln.npz]
    CLN -->|retarget| PLAN[intermediates/runs/retarget/<br/>run_id/plan.h5]
    OM -->|retarget: object_grasp| PLAN
    PLAN -->|replay| REP[replay.h5]
    OM + CLN + PLAN -->|object-relative| OR[object_relative.npz]
    PLAN -->|export| DS[datasets/<name>/]
```

`raw/` пишется один раз и не перезаписывается. Каждая следующая стадия кладёт
**новый** артефакт рядом. `status.json` фиксирует, что именно уже посчитано.

### 3.1 Дерево эпизода

```
episodes/<id>/
  meta.json                 task / hand / cameras / capture window / labels
  status.json               stages.<stage> = {done, at, ...}
  plans.json                {"schema":"viki_plans_v1","active":<run_id>,"plans":{...}}
  manifest.json             хэши extrinsics/world_anchor/background + verdict калибровки
  raw/                      см. §4.1
  rec.npz                   см. §5.1
  cln.npz                   см. §5.2
  cloud/                    <i:06d>.bin + meta.json  (только для viewer)
  intermediates/
    segmentation/
      auto_prompts.json
      sam2.1_hiera_small/   masks_*.npz, poses, object_models.npz
    prepare/<run_name>/     чекпойнты observed/filled/smoothed/hand_fit
    runs/<stage>/<run_id>/  manifest.json, plan.h5, replay.h5, object_relative.npz
  plan.h5, replay.h5        legacy-алиасы активного прогона (если есть)
```

`Episode` (`contracts.py:430`) — это **типизированный view на этот каталог**:
`rec_npz`, `cln_npz`, `plan_h5`, `replay_h5`, `cloud_dir`, `segmentation_dir`,
`object_models_npz`, `object_relative_npz`, `intermediates_dir`.

---

## 4. Стадии: функция → вход → выход

### 4.0 Запись (`cameras`)

```python
SceneRecorder(manager: CameraManager, *, dataset=None, episodes_dir=None, meta=None)
SceneRecorder.record(seconds: float, fps: int = 15, stop_event=None) -> Episode
```

Внутри: `CameraManager` (по daemon-потоку на камеру, ring buffer) →
`MultiCameraSync.get_synced_frame() -> SyncedFrameGroup | None` →
`MultiCameraSync.record(duration_s, on_group) -> list[SyncedFrameGroup]` →
писательский поток (`SceneRecorder._writer_loop`).

`CameraBackend` (`cameras/base.py:29`, ABC):

```python
start(); stop(); get_frame() -> Frame; device_id; is_running; config
project_color_to_depth(u, v, z) -> (u,v) | None
deproject_2d_to_3d(u, v, depth) -> np.ndarray
get_raw_calibration() -> bytes | None
```

### 4.1 `raw/` — что именно пишется

| Файл | Содержимое |
|---|---|
| `<dev>.mp4` | цвет, `mp4v`, BGR |
| `<dev>_depth/<i:06d>.npy` | `uint16` мм, H×W, **только реальная глубина** |
| `timestamps.json` | список строк, см. ниже |
| `timestamps.jsonl` | crash-sidecar, те же строки построчно |
| `sync_stats.json` | статистика синхронизации |
| `intrinsics.json` | `{dev: {"color": {fx,fy,cx,cy,width,height,dist_coeffs} | None, "depth": ... | None, "source": "sdk"|"none"}}` |
| `extrinsics.json` | `{dev: {"rvec": [3], "tvec": [3]}}` — поза в **rig-фрейме** (референс-камера) |
| `world_anchor.json` | `T_world_display` (rig → инсталляционный фрейм), опционально |
| `validation_report.json` | отчёт валидации калибровки, копия на момент записи |
| `<dev>_k4a_calib.bin` | сырой k4a blob (Kinect) |
| `<dev>_rs_calib.json` | интринсики потоков + depth→color экстринсик (RealSense) |

Строка `timestamps.json` (пишется в `SceneRecorder._save`, `record.py:169`):

```json
{"sync_us": <int>, "offsets_us": {dev: <int>}, "device_timestamps_us": {dev: <int>}}
```

`sync_us` — тик host-монотонного времени, `offsets_us[dev] = frame.host_timestamp_us - sync_us`.

### 4.2 `extract` → `rec.npz`

```python
extract_episode(ep, *, model=None, backend=None, hand="right", track_lm=None,
                min_confidence=None, tracking_confidence=None,
                depth_radius_px=None, depth_radius_mrad=None,
                save_observations=None, profile=None, flip=False, report=None) -> str
```

Читает: `raw/*.mp4`, `<dev>_depth/*.npy`, `intrinsics.json`, `extrinsics.json`,
`timestamps.json`, `meta.json`, калибровочный blob/пресет.
Пишет: `rec.npz` и (по умолчанию) `raw/observations.npz` + `raw/observations_meta.json`.

Внутри: `PreparedFrame` → `HandPoseBackend.predict(...) -> HandDetection` →
`Landmarks3D` → `SkeletonFrame` → `write_rec(...)`.

Бэкенды (`perception/backends/`): `mediapipe`, `rtmpose`, `mmpose_heatmap`,
`yolo`, `hamer` (stub). Реестр: `backends/registry.py:MODELS`, выбор — `load_backend(model_id)`.

### 4.3 `observations` и `joints3d` (мультивью)

`perception/observations.py`:

```
raw/observations.npz  schema=1
  camera_id (N,) <U32, frame_index (N,) int32, host_timestamp_us (N,) int64,
  uv (N,21,2) f32, lm_score (N,21) f32, lm_score_per_pt (N,) bool,
  depth_m (N,21) f32, depth_valid (N,21) bool, depth_spread_m (N,21) f32
raw/observations_meta.json  {schema, cameras: {dev: {K, dist, T_wc, image_size, calib_id}}, sampler}
```

`perception/triangulate.py`:

```python
triangulate_episode(raw: Path, *, write=True, cfg: TriConfig | None = None) -> dict
```

Пишет `raw/joints3d.npz`: `schema=1, timestamps (T,) int64, xyz (T,21,3) f32,
quality (T,21), n_views (T,21), ray_deg (T,21), reproj_px (T,21), cameras (C,)`.
Плюс `raw/joints3d_summary.json`. Это **вход** для `prepare` при
`fusion_mode="triangulate"`; `rec.npz` остаётся legacy-базой для A/B.

### 4.4 `prepare` → `cln.npz`

```python
prepare_episode(ep, window_length=7, polyorder=2, interp_max_gap=None,
                report=None, profile=None, triangulation=None) -> str
PreparationPipeline.smooth_recording(filename, window_length=7, polyorder=2)
    -> (out_path: str, smoothed_points: np.ndarray[T,L,3])
```

Читает: `rec.npz`, опционально `raw/joints3d.npz`, `raw/observations*.json`.
Пишет: `cln.npz`; чекпойнты — в `intermediates/prepare/<run_name>/`;
при включённом `hand_fit` — дописывает `hand_fit_*` через `refine_cln`.

Профиль (`perception/profiles.py`) — **код-овнешний и неизменяемый** набор ручек:
`PerceptionProfile` (frozen dataclass). Добавлять новый профиль, а не править
существующий. Базовый: `stable-fused-hand-v4`.

### 4.5 `cloud` / `segment` / `object`

```python
build_cloud(ep, stride=None, *, voxel=None, bbox=None, max_points=None,
            bg_subtract=None, bg_tol_mm=None, edge_filter=None, ...) -> str
segment_episode(ep, prompts, *, checkpoint="models/sam2/sam2.1_hiera_small.pt", chunk_frames=100, ...)
lift_segmented_episode(...)          # masks -> semantic cloud
build_object_models_episode(...)     # semantic cloud -> object_models.npz
scene_perception_episode(ep, opts: ScenePerceptionOpts)
```

Форматы:

- `cloud/<i:06d>.bin`: `int32 n` + `n*3 float32 xyz` + `n*3 uint8 rgb` (`<` little-endian).
- `cloud/meta.json`: `n_frames`, `fps`, `bounds [xmin,ymin,zmin,xmax,ymax,zmax]`,
  `voxel`, `stride`, `cameras`, флаги фильтров, `per_frame_points`.
- `intermediates/segmentation/sam2.1_hiera_small/<i:06d>.npz`:
  `schema="viki_semantic_cloud_v1"`, `xyz f32 (N,3)`, `rgb u8 (N,3)`,
  `instance_id i32 (N,)`, `label_code u8 (N,)`, `source_camera u8 (N,)`.
- `semantic_tracks.npz`: `schema`, `object_ids`, `object_labels`, `point_count (T,O)`,
  `centroid_world (T,O,3)`, `visible_dimensions_world (T,O,3)`, `voxel_m`, `stride`.
- `object_models.npz`: `schema="viki_object_models_v2"`, `source_schema`,
  `object_ids`, `object_labels`, `model_offsets`, `model_xyz_object`,
  `model_support`, `model_kind`, `translation_world (T,O,3)`,
  `rotation_world_object (T,O,3,3)`, `rotation_information`, `track_confidence_raw`,
  `track_confidence`, `contact (T,O)`, `frame_count`.

### 4.6 `retarget` → `plan.h5`

```python
retarget_episode(ep: Episode, robot: str | None = None, *, options=None,
                 report=None, log=None, plan_id: str | None = None) -> str
config_from_options(robot=None, options=None) -> RetargetConfig
retarget_prerequisite_errors(ep, cfg) -> list[str]
```

Читает: `cln.npz`, `meta.json`, URDF/`robot_descriptions` из `models/`,
опционально `object_models.npz` (при `object_grasp`).
Пишет: **новый неизменяемый прогон** `intermediates/runs/retarget/<run_id>/plan.h5`
и `manifest.json`; регистрирует `plan_id` в `plans.json`, делает его активным.

Внутри: `load_targets() -> RetargetTargets` → `solver.solve_trajectory(...) ->
BatchResult` → `write_hdf5_archive(path, values)`.

`RetargetConfig` (`retarget/run.py:61`) — frozen dataclass: робот/база/стол,
`hand_to_ee_*`, гриппер, adapter, `pose_source` (`landmarks|hand_fit`),
object-grasp параметры, `approach_sec`, веса `BatchWeights`, опции `BatchOptions`.

`ArticulatedRetargetConfig` (`contracts.py`) — frozen pre-solve DTO for the two
articulated methods: `method`, `assembly_urdf`, `fitting_urdf`,
`base_position` (XYZ world metres, required), `base_rpy_deg` (zeros),
`object_tracks_path` (optional; native when `None`, then
`object_pose_provenance` is required), `object_ids`, `min_object_confidence`
(0.5), `prefix_control`/`prefix_report`/`prefix_sha256` and `initial_q`.
`shadow-verified-continuation-v1` requires all three prefix fields and rejects
`initial_q`; `shadow-anatomical-object-v1` is prefix-free and forbids them.
Constructor validation rejects bools in numeric fields, non-finite values, wrong
shapes, unknown methods and duplicate object IDs; it never rewrites files. File
paths are normalised lexically against the module-derived workspace root
(`/app` in Docker), not the CWD. `viki.retarget.config_from_articulated_options`
adds JSON-key/required-field checks;
`list_retarget_methods`/`retarget_method_info` register legacy `default` plus
both articulated methods as `experimental`, CPU lane, with R2 acceptance still
pending. Solver weights and clearance thresholds are intentionally not
configurable.

`RetargetTargets` — `timestamps (T,)`, `position_rig (T,3)`,
`rotation_rig (T,3,3)`, `confidence (T,)`, `valid (T,)`,
`gripper_opening (T,)`, `fps`, `pose_source`, `position_anchor`.

`CommandTimeline` (`contracts.py`) — explicit source→action correspondence for
multi-joint commands: `source_timestamps_us`, `action_timestamps_us`,
`source_frame_indices`. All three are aligned, non-empty, strictly increasing
int64 arrays; frame indices are non-negative. `__post_init__` calls
`validate_command_timeline`, rejects bool/fractional input without truncation,
checks int64 fit, and stores immutable copies, so historical source times are
never silently replaced by retimed action times. `viki.retarget.timing`
(`retime_commands`, `command_velocity_margin`) is the canonical retiming API:
it validates integer increasing timestamps, finite `NxD` commands and positive
finite per-column limits before conversion, keeps the 1.02 reserve and whole
microseconds, uses each actual segment `Δt` for every channel, and rejects
int64 duration/span overflow. `experiments/shadow_timing.py` only re-exports it.

`control_plan_archive(control, *, urdf_path, coordinate_frame, source_metadata)`
(`retarget/control_archive.py`) — сериализатор уже сохранённого и внешне
проверенного управления, не решатель: без IK, оптимизации, sequential-baseline
и шаблона гриппера. Он проверяет выровненные конечные массивы, уникальные имена
(ровно шесть `normalize_robot("ur10")` + 24 объявленных сустава кисти/запястья
Shadow), корректные SO(3), оба такта через `CommandTimeline` и наличие vendor
URDF; считает FK через `PinocchioKinematics` (ленивые импорты) для placements,
точек звеньев, визуалов и достигнутой `rh_palm`; делит команды **по именам**;
переводит цели из базы робота в объявленный мир ровно один раз. `timestamps`
остаётся тактом действий, производные — по фактическим относительным временам
действий. Скалярное раскрытие и `omega` — NaN с явным `scalar_opening`
статусом; baseline отсутствует явно (`available: false`); `solver_status =
"imported_control"`, `hardware_ready`/`physical_success` — false, унаследованные
проверки помечены `imported_control`. `PLAN_V10_KEYS = (*PLAN_KEYS,
"source_timestamps_us", "source_frame_indices")` аддитивен: писатели v9 не
меняются. В v10 `adapter_translation_m`/`adapter_rpy_deg` — фактическая
фиксированная цепочка vendor URDF `tool0 -> rh_forearm` (общий резолвер
`retarget.urdf_frames.fixed_link_transform`; без fixed-цепочки сериализация
падает, нулевой адаптер не изобретается). Позы/ошибки мира и робота
(`robot_joint_placements_calibration`, `link_positions_calibration`,
`target_*`/`achieved_*_calibration`, `target_position_robot`,
`position_error_m`, `orientation_error_rad`) в v10 хранятся в float64; команды
`q`/`gripper_command`/производные — float32, такты — int64. `T_calibration_rig`
в v10 — identity placeholder, не измеренное выравнивание:
`config_json`/`metrics_json` объявляют `rig_alignment_available = false`, а
`synthesis.load_plan_motion` отклоняет преобразование `calibration_base -> rig`
для v10 без явного `rig_alignment_available = true`; same-world и legacy v9
правила не меняются.

`retarget/import_control.py` (`import_control_episode`) — публичная операция
импорта: до создания run проверяются plan_id, SHA-256 control, отчёт
(`accepted_kinematic_control`, названный мир, `source_sha256` = hash `cln.npz`,
frames/строки/`source_timestamps`), хэши доступных `source_inputs` и mesh-файлы
vendor URDF; затем `control_plan_archive` пишет immutable schema-v10 `plan.h5`
(`viki_plan_hdf5_v10`), run завершается, и только после этого регистрируется
named plan. Отчёт остаётся унаследованным внешним свидетельством, не новой
сертификацией; `human_pose_source=unknown` не переименовывается в `hand_fit`.

`plan.h5` — плоский HDF5, `schema="viki_trajectory_hdf5_v1"`, ключи — `PLAN_KEYS`
(`contracts.py:551`); для v10 — `PLAN_V10_KEYS`. Главные группы:

| группа | ключи |
|---|---|
| время | `timestamps (T,)` (такт действий, µs), `fps`, `dt`, `schema_version`, `coordinate_frame`; v10 добавляет `source_timestamps_us (T,)` и `source_frame_indices (T,)` |
| робот | `robot`, `robot_key`, `ee_frame`, `joint_names_json`, `q (T,nq)`, `q_approach (A,nq)` |
| геометрия сцены | `link_edges`, `link_groups_json`, `point_groups_json`, `robot_visuals_json`, `link_positions_calibration`, `robot_joint_placements_calibration` |
| база | `T_calibration_rig`, `base_position_calibration`, `base_rpy_deg_calibration` |
| цель/факт | `target_position_calibration (T,3)`, `target_rotation_calibration (T,3,3)`, `achieved_*`, `position_error_m (T,)`, `orientation_error_rad (T,)` |
| гриппер | `gripper_model`, `gripper_tcp_frame`, `gripper_drive_joint`, `gripper_command_names_json`, `gripper_command`, `gripper_closed`, `gripper_opening`, `gripper_opening_m`, `gripper_joint_position` |
| адаптер | `adapter_kind`, `adapter_translation_m`, `adapter_rpy_deg`, `adapter_radius_m` |
| baseline | `sequential_baseline_*` |
| прочее | `omega (T,)`, `solver_status`, `config_json`, `metrics_json`, `source_pose` |

### 4.7 `replay` → `replay.h5`

```python
replay_episode(ep: Episode, *, driver="dryrun", plan_id=None) -> str
screen(q: np.ndarray, robot: str) -> Verdict
```

Читает `plan.h5` (активный или указанный `plan_id`), прогоняет `RobotDriver.execute(
q_execute, gripper_execute, dt) -> ExecutionLog` и пишет `replay.h5` рядом с планом.

**Legacy v9 (`REPLAY_KEYS`, `contracts.py:1418`), только v9-планы:**
`q_attained (T,nq)`, `gripper_attained (T,)`, `controller_residual (T,)`,
`verdict ∈ {pass,reject,dry-run,unverified}`, `rejection_cause`,
`resolve_attempts`, `robot`, `dt`. `q_attained`/`gripper_attained` — legacy-имена
dry-run копий; `controller_residual` под dry-run — NaN.

**Native v10 replay** (`REPLAY_V10_KEYS`, `contracts.py:1436`; пишется только для
schema-10 планов, старые писатели v9 не меняются): `archive_schema_version = 2`
(`REPLAY_SCHEMA_VERSION`), полная матрица команд `command_matrix (T,D)` —
arm-колонки первыми, затем именованные hand-колонки, порядок и dtype плана
сохраняются; `command_names_json` задаёт порядок колонок; отдельно
`arm_command (T,nq)` (копия `q`) и `hand_command (T,C)` (копия
`gripper_command`), `joint_names_json`, `hand_command_names_json`,
`command_dtype`. Такты — точные: `timestamps (T,)` int64 (такт действий,
авторитетный), `source_timestamps_us (T,)` int64 (такт записи),
`source_frame_indices`, `dt` + `dt_semantics` — только справочный номинальный
rate, никогда не такт. Писатель проверяет набор ключей ровно равным
`REPLAY_V10_KEYS` (missing/unexpected → ошибка). URDF-позиция/скорость
проверяются по каждому **фактическому** интервалу между `timestamps`.
`controller_residual` — NaN, `resolve_attempts = 0`, `copies_of_plan = true`,
`physical_unverified = true`, `kinematic_report_json` — скопированный из плана
принятый отчёт. Это **оффлайн-эхо плана**: контроллер не запускался, реального
исполнения на роботе, физического или task-success здесь нет и утверждать его
нельзя.

### 4.8 `object-relative`

```python
build_object_relative_episode(ep: Episode, *, plan_id=None) -> Path
```

Пишет `intermediates/runs/retarget/<run_id>/object_relative.npz`:
для каждого объекта `inv(T_rig_object) @ T_rig_hand/T_rig_TCP` (по кадрам),
плюс `plan`-поля, использованные для расчёта. Требует совпадения timestamps
`cln.npz` и `plan.h5` кадр-в-кадр.

### 4.9 `label` и `export`

```python
labeling.load_labels(ep) -> EpisodeLabels
labeling.save_labels(ep, labels) -> None
labeling.validate_labels(labels, n_frames, *, for_export=False) -> None

export_trajectories(episode_ids, out_dir, *, name=None, plan_id=None,
                    synthesis_run_id=None) -> str
export_dataset(episode_ids, out_dir, *, fps=15, plan_id=None) -> str   # нужен lerobot
```

`export_trajectories` (`numpy`-only):

```
<out>/dataset.json
<out>/episodes/<id>/trajectory.npz     _PLAN_ARRAYS (см. ниже)
<out>/episodes/<id>/meta.json          провенанс эпизода
<out>/episodes/<id>/provenance/*.json  манифесты всех upstream-стадий
<out>/episodes/<id>/object_models.npz  если был object stage
<out>/episodes/<id>/object_relative.npz
```

Массив `trajectory.npz` (schema v6): `timestamps` (исходный такт действий),
`q`, `joint_velocity`, `joint_acceleration`, `joint_names`,
`gripper_command`, `gripper_command_names`, `gripper_opening`,
`gripper_opening_m`, `gripper_joint_position`, `omega`,
`target_position_calibration`, `target_rotation_calibration`,
`achieved_position_calibration`, `achieved_rotation_calibration`,
`position_error_m`, `orientation_error_rad`, `q_approach` (не покадровый).
Для v10 также копируются `source_timestamps_us` и `source_frame_indices`.
`joint_names`/`gripper_command_names` — unicode-массивы, читаемые с
`allow_pickle=False`; те же имена и порядок колонок записаны в `meta.json`.
Команды — выборочные setpoint-ы в такт `timestamps`; строка `t` удерживается
до `timestamps[t+1]`, последняя терминальна, и это не фиксированный шаг 1/30 с.
`imported_control` не подменяется landmark-треком; human track копируется только
для явных `hand_fit`/`landmarks` и выравнивается по `source_frame_indices`.

Опциональный `synthesis_run_id` (`export/trajectory.py`, `export/rgb.py`) добавляет
к схеме 6 восемь опциональных RGB-каналов; существующие массивы не меняются.
Рядом публикуются `cameras` JSON и `object_motion` NPZ — они следуют
**исходному** такту записи, а не уточнённому такту действий. Все файлы бандла
закреплены SHA-256, запись идёт в staging-дерево и публикуется **атомарно**
(`os.rename` каталога в `_publish`); уже существующий выход не перезаписывается
(`FileExistsError`), а устаревшая/отменённая работа проверяется до публикации.
Это гарантирует, что потребитель никогда не увидит частично записанный датасет.

`export_dataset` требует `retarget` + `replay` без `reject`, непустой `task` в labels.

---

## 5. Схемы `.npz` в памяти

### 5.1 `rec.npz` — `REC_KEYS`

| ключ | форма | смысл |
|---|---|---|
| `device_ids` | `(N,) <U…` | камера каждой строки |
| `timestamps` | `(N,) int64` | host-монотонные µs |
| `points` | `(N,21,3) f32` | мировые XYZ, метры |
| `landmark_ids` | `(21,) int` | какие LM реально отслеживались |
| `confidence` | `(N,21) f32` | вес на landmark (paper §3.5 eq. 2) |

### 5.2 `cln.npz` — `CLN_KEYS` + опциональные

Обязательные: `timestamps (T,)`, `positions (T,3)`, `rotations (T,3,3)`,
`valid (T,)`, `omega (T,)`, `gripper (T,) f32` (0 закрыт .. 1 открыт),
`coordinate_frame`, `raw_points`, `smoothed_points`, `landmark_ids`.

Опциональные (`CLN_OPTIONAL_KEYS`): `landmark_confidence`, `observed_points`,
`filled_points`, `observed_mask`, `interpolated_mask`, `perception_fuse_mode`,
`fused_interpolation`, `fused_extrapolate_edges`, `checkpoint_stage`,
`checkpoint_params_json`, `T_world_obj`, `T_obj_hand`,
`hand_fit_positions`, `hand_fit_rotations`, `hand_fit_joint_angles`,
`hand_fit_model_nq`, `hand_fit_capsules`, `hand_fit_capsule_radii`,
`hand_fit_metrics_json`.

Выбор источника позы — `cln_pose_keys(files, source) -> (position_key, rotation_key)`:
`source="hand_fit"` берётся только если оба `hand_fit_*` реально есть, иначе
тихий откат на `positions/rotations`.

Публичный читатель геометрии кисти — `perception/__init__`:
`load_hand_geometry(ep)` и `hand_geometry_from_clean(clean)`. Модель руки
(`HandParams`, Pinocchio) остаётся внутренней и импортируется лениво. DTO
`HandGeometryTrack` берёт world-позу из `hand_fit_positions/rotations`, часы и
`valid`/`coordinate_frame` из `cln.npz`, а `joints_palm_m` считает FK по
сохранённым `hand_fit_joint_angles` после обнуления free-flyer
(`q[:3]=0`, `q[3:7]=[0,0,0,1]`). Это ровно вход `shadow_hand_fit`, без обратных
поворотов и переинтерпретации осей. `hand_fit_model_nq` обязан быть целым и
совпадать с `nq` восстановленной модели. Чтение ничего не пишет.

---

## 6. DTO в памяти (`contracts.py`)

| Класс | Назначение | Ключевые поля |
|---|---|---|
| `LM(IntEnum)` | 21 landmark MediaPipe | `WRIST=0 … PINKY_TIP=20`, `HAND_LM_COUNT=21` |
| `CameraIntrinsics` | SDK-интринсики потока | `fx,fy,cx,cy,width,height,dist_coeffs`; `.matrix` |
| `Frame` | кадр одной камеры | `color HxWx3 u8 BGR`, `depth HxW u16 mm`, `timestamp_us`, `device_id`, `aligned_depth`, `host_timestamp_us`, `*_intrinsics` |
| `SyncedFrameGroup` | кадры всех камер на одном тике | `frames: dict[dev,Frame]`, `sync_timestamp_us`, `offsets_us` |
| `DepthProjector(Protocol)` | минимум для лифта в 3-D | `project_color_to_depth(u,v,z)` |
| `BoardParameters` / `ArucoBoardParameters` | физика доски | `board_size`, `square_size`, `marker_size`, `aruco_dict` |
| `CalibrationSample` / `ArucoCalibrationSample` | наблюдение доски | `frame`, `corners`, `resolution`, `board_params`, `c_ids` |
| `CalibrationIntrinsics` | решённые интринсики | `fx..`, `.camera_matrix` |
| `CalibrationExtrinsics` | поза доски к камере | `rvec`, `tvec` → `.transform_matrix` (camera→board) |
| `PreparedFrame` | кадр под бэкенд | `rgb RGB`, `depth_m f32 (0→NaN)`, `depth_K`, `device_id`, `timestamp_us`, `base_depth_m` |
| `HandDetection` | пиксельный выход бэкенда | `points {LM:(u,v)}`, `lm_z_rel (21,)`, `confidence`, `lm_score (21,)` |
| `Landmarks3D` | 3-D точки камеры | `points {LM:(3,)}`, `weights` |
| `EndEffectorPose` | поза кисти в мире | `position`, `R_world_palm`, `rpy_deg`, `valid` |
| `SkeletonFrame` | 3-D скелет камеры | `points {LM: world XYZ}`, `end_effector` |
| `DepthDebug`, `PipelineResult` | диагностика/агрегат | — |
| `HandGeometryTrack(frozen)` | neutralised fitted hand + world wrist | `timestamps_us`, `joint_names` (LM order), `joints_palm_m (T,21,3)`, `palm_positions_world`, `palm_rotations_world`, `valid`, `coordinate_frame`, `provenance` |
| `GripperState(frozen)` | состояние гриппера | `closed`, `width 0..1`, `confidence` |
| `Segment`, `EpisodeLabels` | разметка | `start/end/label`; `task`, `hand`, `outcome`, `notes` |
| `Episode(frozen)` | view на каталог | пути-свойства (см. §3.1) |

Плюс константы схем: `REC_KEYS`, `CLN_KEYS`, `CLN_OPTIONAL_KEYS`, `PLAN_KEYS`,
`REPLAY_KEYS`. Writer/reader обязаны сверяться с ними — расхождение падает громко.

---

## 7. Провенанс: `runs.py` + `status.json`

Каждая оффлайн-стадия оборачивается в `recording(ep, stage, inputs=..., dependencies=[...])`:

```python
with recording(ep, "prepare", config={...}, inputs=[ep.rec_npz],
               dependencies=["extract"]) as run:
    ...
    run.complete(outputs)
```

- Манифест: `intermediates/runs/<stage>/<run_id>/manifest.json`
  (`schema="viki_run_v1"`), содержит `inputs`, `outputs`, `config`,
  `dependencies`, `code` (sha256 всех `.py` + git commit/dirty), версии пакетов,
  копию исходников в `_code/<sha>.tar.gz`.
- `artifact(ep, path)` — `file`/`directory`/`json_fields`/`missing` + sha256.
- `freshness(ep, stage, run_id) -> {"state": current|stale, "reasons": [...]}` —
  пересчёт по сохранённым входам/выходам и родительским манифестам.
- `episode.mark_stage / clear_stage / stage_done` пишут `status.json`;
  для `retarget/object_relative/replay` статус лежит в каталоге активного плана.

Инвалидация: изменился upstream-артефакт → `stage_done` вернёт `False`
(через `freshness`), и стадию надо перезапустить. Ничего не «переписывается
задним числом».

---

## 8. Конфигурация

- `data/default_configuration.json` — трекается, 157 ключей.
- `data/user_configuration.json` — локальный, gitignored, копируется при первом
  запуске.
- `viki/config.py` при импорте читает **user**-файл и `globals().update(...)`.
  Плюс явный `load() -> Config` (frozen, overlay defaults).
- Новая ручка = ключ в default + аннотация в `config.py` + локальное значение.
  Runtime-изменения — через `/api/config` + `/api/restart`.

Важно: `from viki.config import X` — это чтение **на момент импорта**. Код,
которому нужны свежие значения, принимает `Config` или читает
`viki.config.load()`.

---

## 9. Сервер

```
routes/ (тонкие обработчики)
  → deps.py     get_manager(request) -> CameraManager, get_calibrator -> CalibrationManager
  → streams.py  camera_stream(), marked_camera_stream() — опрос + тайминг
  → render/     чистые пиксели
  → config.py   константы
```

- `app.py` строит долгоживущие объекты в `lifespan` и кладёт на `app.state`.
- `jobs.py` — FIFO-очередь, один worker на `lane` (`default`, `cloud`, …).
  `jobs.submit(kind, fn, *, episode=None, queued=True, lane="default") -> job_id`;
  `fn` получает `report(**progress)` и `log(msg)`; `cancel(job_id)`.
- Роутеры: `/api/cameras`, `/api/calibration`, `/api/record`, `/api/skeleton`
  (live-превью, не стадия), `/api/pipeline` (extract/prepare/cloud/jobs),
  `/api/episodes`, `/api/datasets`, `/api/export`, `/api/label`, `/api/models`,
  `/api/system`.

Типичный обработчик стадии: проверить эпизод → `jobs.submit("extract", _job,
episode=ep.id)` → вернуть `job_id`; работа идёт в фоне, прогресс — через
`jobs.get(job_id)`.

---

## 10. Точки расширения

| Что | Как | Где |
|---|---|---|
| новая hand-pose модель | реализовать `HandPoseBackend`, добавить в `MODELS`, `load_backend` | `perception/backends/` |
| новая perception-рецептура | **новый** `PerceptionProfile` в `_PROFILES` | `perception/profiles.py` |
| новый робот | `RobotConfig` + `normalize_robot`, URDF через `robot_descriptions` | `retarget/robots.py`, `models/` |
| новый гриппер | `Gripper`, `ToolGripperConfig`, `normalize_gripper` | `retarget/grippers.py`, `viki/gripper.py` |
| новый адаптер кисть→TCP | `GripperAdapter`, `CylinderGripperAdapter` как образец | `retarget/adapters.py` |
| новый IK-солвер | `Kinematics(Protocol)` + `solve_trajectory` | `retarget/solver.py` |
| новый формат экспорта | отдельный writer рядом с `trajectory.py` | `export/` |
| новый внешний датасет | импортёр по образцу `benchmark/hocap.py` | `benchmark/` |

---

## 11. Куда идти при изменении

| Задача | Файлы |
|---|---|
| «кисть неверной стороны» | `extract_episode(flip=..., hand=...)`, `perception/hand_angles.py` (`compute_end_effector_pose`) |
| «плохие landmark’и» | `profiles.py`, `triangulate.py`, `prepare/fuse.py`, `dsp.py` |
| «дрожит траектория» | `prepare/run.py`, `dsp.py`, `profiles.py` (`sg_window*`, `interp_max_gap*`) |
| «IK не достаёт / бьётся о стол» | `retarget/run.py:RetargetConfig`, `solver.py`, `obstacles.py` |
| «гриппер закрывается не так» | `viki/gripper.py`, `retarget/grippers.py`, `adapters.py` |
| «неверная база робота» | `T_calibration_rig`, `base_*_calibration`, `world_anchor.json` |
| «экспорт не проходит» | `export/run.py:_eligible`, `labeling.py`, `replay` verdict |
| «артефакт устарел» | `runs.py:freshness`, `episode.py:stage_done/clear_stage` |

---

## 12. Минимальные проверки при изменении контракта

1. Грепнуть ключ по `contracts.py` + writer + reader (три места, не два).
2. Прогнать `docker compose run --rm test` — там есть round-trip тесты схем.
3. Для нового артефакта — добавить ключи в `*_KEYS` и `assert set(...) == set(KEYS)`
   у writer’а (образцы: `recorder.write_rec`, `replay/run.py`).
4. Не менять форму существующего массива «на месте»: добавьте новый ключ и
   оставьте старый читаемым — иначе исторические датасеты перестанут грузиться.

## 13. Поздние оффлайн-контракты (2026-12)

Раздел добавляет **только** то, чего нет в §5–§9; DTO, схема v10 и траектория
уже описаны выше. Скоуп — общий/оффлайн API (`workflows.py`, `jobs.py`,
`job_resources.py`, `perception/prompts.py`, `perception/masks.py`,
`reconstruction/`), а не устаревшие серверный preview и hardware-очереди.

### 13.1 Запрос `viki_offline_request_v1`

`viki/workflows.py:SCHEMA` — канонический запрос, общий для CLI, Python и web.
Поля (`_REQUEST_KEYS`): `schema`, `kind`, `episode`, `lane`, `plan`
(`{requested, run_id}`), `config`, `inputs`, `upstream`, `details`,
`dependencies`, `fingerprint`. `kind` ограничен `RESERVED_KINDS`; `lane` ∈
`cpu|gpu` (`_OPTION_KEYS` — `plan_id`, `lane`).

Алиасы разрешаются **до** постановки в очередь: `plan.requested` — имя/алиас
плана, `plan.run_id` — конкретный прогон. После `_resolve_plan` идентичность
входа — это конкретный `run_id` (пины `plan:manifest` + `plan:plan_h5`), а имя
плана остаётся информационным алиасом: переключение активного плана не должно
инвалидировать уже поставленную работу.

### 13.2 Нейтральные `jobs.py` / `job_resources.py`

`jobs.py` не зависит от `server/`: durable-записи задач, состояние
`{queued,running,finalizing,interrupted,error,cancelled}` (терминальные —
`interrupted/error/cancelled`). `job_resources.ResourceAdmission` — общие
OS-CPU/GPU-lane блокировки и резервирования по памяти/потокам: lane считается
живым только пока foreign OS worker-lock это доказывает, устаревшие записи
вычищаются (`_reconcile`). `resources.scene_gpu_lease()` — нейтральная
**реентерабельная** GPU-аренда, общая для CLI-render и worker-пути.

Worker повторяет preflight перед исполнением и проверяет отмену **до** принятия
и публикации результата (`finalizing` защищает уже начатую публикацию от
ложной метки `cancelled`). `retry` создаёт **новый** id (`attempt_from`
указывает на исходный), а `interrupted`-попытки сохраняются в журнале, а не
перезаписываются.

### 13.3 Промпты и маски камер

`perception/prompts.py`: схема `viki_camera_prompts_v1`
(`CAMERA_PROMPTS_SCHEMA`) — неизменяемый seed кадрa 0, привязанный к съёмке:
первый RGB hash (`expected_first_rgb_sha256`), исходный такт
(`sync_us`, строго возрастающий), `K`, `T`/мир, объявленные роли и границы
(`role` bound, координаты в декодированном кадре при `max_width ≤ 640`).
`perception/masks.py`: схема `viki_camera_masks_v1` (`CAMERA_MASKS_SCHEMA`),
NPZ-файл содержит ровно `{"ids","masks"}` — `ids (N,) int64` и
`masks (N,H,W) bool`. Роли `person`/`object` объявляются явно (`roles`,
`person_ids`, `object_ids`), и их **качество не проверяется** этой схемой:
схема подтверждает идентичность и провенанс, но не корректность маски.

### 13.4 Фотопластина, восстановление и рецепт

`reconstruction/camera_plate.py` публикует immutable run:
`plate.png` (временная медиана по наблюдённым пикселям), `holes.png`
(255 = не наблюдалось/объект удалён), `depth.npz` (`depth_m`, `valid` —
**измеренная** глубина, неизвестное остаётся NaN), `camera.json` (калибровка,
регистрация и оба такта), `layers.json` (пины, политика). Предоставленные mesh и
tracks только **удаляют** пиксели из плана маски и никогда не оценивают позу
объекта или контакт.

`reconstruction/inpainting.py` — восстановление **только RGB** с защитой
наблюдённых пикселей (`photographic.py`: support = пиксель наблюдался хотя бы в
одном кадре). Фотографический рецепт независим от Gaussian-обучения и
использует **один текущий background на камеру** плюс предоставленные mesh и
такты; он не заявляет независимый held-out результат, и кадры 0/4/6 RGB в нём
не используются как независимая проверка. Поздние детали стадий — в README
`viki/reconstruction/`, `viki/synthesis/` и `viki/export/` и в их acceptance-
условиях; дополнительные точные ключи NPZ здесь не изобретаются.

### Full-rig reconstruction and articulated experiments (2026-11-23)

- `ScenePreparationConfig.max_frames=0` means all frames; `seed_every` changes
  only initial cloud accumulation. The preparation DAG reads raw RGB-D and
  calibration, independently of CLN/hand refinement.
- `SceneCleaningConfig.person_backend` selects semantic baseline or automatic
  SAM2 boundary refinement. `semantic_objects=false` preserves stationary props.
  All fit-time temporal statistics are spatially tiled with a dilation halo;
  working camera stacks are memory-mapped and removed before publication.
- `GaussianTrainingConfig.adaptive` enables clone/split/prune with a measured CUDA
  budget. In that mode `max_gaussians` limits initialization only. Measured static
  fit support is projected into unknown training pixels before generated RGB;
  support kind 6 denotes this projection and is excluded from observed-depth GT.
- `scene_eval` is a separate immutable downstream run. Its source model is frozen,
  camera sets must be disjoint, every reserved frame is evaluated, and estimated
  test foreground masks affect evaluation only. Its masked recorded-background
  metrics do not certify person-free GT, robot composition or grasp success.
- The optional solver `reference_trajectory` has shape `(T,nq)` and supplies a
  per-frame joint prior. The default posture objective remains unchanged when it
  is absent. The Shadow experiment jointly solves six UR10 and twenty finger
  coordinates; THJ3/LFJ5 stay neutral. Plan `q` remains `(T,6)`, while
  `gripper_command` is `(T,22)` with explicit ordered joint names. Archived visual
  placements include all articulated bodies. Two-jaw width/single-drive fields
  are NaN and cannot be interpreted as Shadow actuation.
- Parallel collision sweeps preserve the configured geometry/pair policy and use
  private Pinocchio data in forked CPU processes. Final Shadow feasibility is
  checked serially under the repository's original per-unit tolerances.
- Optional `collision_buffer_m` / `floor_buffer_m` strengthen optimization
  barriers; nonlinear backtracking preserves half the attained internal reserve
  to permit curvature corrections while always retaining physical nonpenetration.
  Final physical-check tolerances are independent. Solver termination uses the
  unscaled proposed QP step; a rejected large step is `stalled`.
- `ScenePlanMotion.tracking_metrics` and `solver_status` retain archived plan
  quality in both API and recipe. Preview visibility and completed calculation
  status do not certify grasp success or trajectory fidelity.
