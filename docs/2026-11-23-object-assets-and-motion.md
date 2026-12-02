# Отдельный предмет и записанное движение в Scene Studio

Дата: 23 ноября 2026. Ветка `4dgs`, рабочие изменения без отдельного коммита.
Продолжение [реконструкции сцены](2026-11-23-neural-scene-reconstruction.md) и
[плана реализации](2026-11-22-scene-preparation-implementation-plan.md).

## Реализованный проход

`existing object models + original RGB-D + person masks → scene-objects →
scene-clean --object-run → scene-train → scene-recipe --plan --object-run`.

- `viki/perception/object_tracks.py`: публичное чтение/проверка существующих
  object poses, confidence, contact и canonical support с recorded µs clock.
- `viki/reconstruction/objects.py`: сборка цветной наблюдённой поверхности в
  системе предмета. Исходный model используется как пространственный prior;
  его вершины не копируются в реконструированную геометрию.
- `viki/reconstruction/clean.py`: исключение выбранного объекта по его
  проецируемому envelope, затем completion реальными наблюдениями/LaMa.
- `viki/synthesis/recipes.py`: exact object/scene/plan dependencies, сохранение
  object motion, проверка миров/времени и геометрическая диагностика.
- Scene Studio: выбор объекта/asset, сборка, пересборка фона, загрузка mesh,
  просмотр движения, общий timestamp slider с роботом, save/restore.

Новые CLI/API доступны в package README. `scene-runs` теперь перечисляет также
object assets. Исходные записи, существующие object models, планы и baselines
не перезаписываются. Каждый расчёт создаёт новую версию.

## Контракт и фильтрация

`RecordedObjectTrack` содержит object ID/label, named world, timestamps в µs,
`T_world_object`, confidence/contact, локальный support prior и provenance.
Проверяются SE(3), размеры массивов, confidence и совпадение clocks. Known-stale
object models отклоняются; legacy с неизвестной provenance явно сохраняет этот
статус. Отсутствующие tracks требуют существующего perception pipeline: новый
этап не оценивает их с нуля и пока не запускает prerequisite автоматически.

Для каждого training observation:

1. Используются original rectified RGB и measured depth из preparation run.
2. Точки переводятся camera → recording world → object frame.
3. Отбор ограничен расстоянием до supplied surface prior; person pixels,
   контактные кадры и confidence ниже порога исключаются. Boundary erosion и
   metric triangle-edge limit отсекают смешанные depth samples/мосты.
4. Наблюдения объединяются voxel averaging. Temporal support считает разные
   исходные моменты, а не количество камер на одном кадре. Треугольники
   сохраняют только наблюдённые локальные связи RGB-D grid.

Результат `intermediates/runs/scene_objects/<run_id>/`:

| Файл | Содержание |
|---|---|
| `objects.json` | ID, world, source/prepared run, support bounds, metrics, provenance, limitations |
| `object.ply` | binary coloured triangle surface в object frame, метры |
| `surface.npz` | `xyz_object (N,3)`, `rgb (N,3)`, `faces (F,3)`, `frame_support (N,)` |
| `tracks.npz` | `timestamps_us (T,) i64`, `T_world_object (T,4,4)`, confidence, valid, contact |
| `evaluation.json` | used/skipped observations, pixels, residual to supplied prior |
| `previews/*.jpg` | RGB-D selection на исходных изображениях |
| `manifest.json` | input/output/code/environment fingerprints и pinned dependencies |

Mesh открыт: невидимые поверхности не достраиваются. Это не watertight collision
model, не восстановленная BRDF и не доказательство точности object pose.
Рабочий набор/число точек ограничены; превышение выдаёт ошибку с предложением
изменить voxel/frame sampling, а не молча обрезает объект.

## Исключение объекта из фона

Новый clean run фиксирует object asset. Его envelope покрывает supplied prior и
всю принятую измеренную поверхность с correspondence margin. Envelope
проецируется в каждую камеру по object pose; measured поверхности перед ним
не приписываются предмету. Маска консервативна, это не semantic mask GT.

Ненадёжная object pose не сертифицирует ни одного object-free пикселя этого
observation: completion использует другие reference frames. Неизвестный depth
остаётся NaN с нулевым весом; LaMa генерирует только RGB. Далее gsplat обучается
на новом clean run. Тот же object asset ID сохраняется в trained scene.

Recipe отклоняет попытку наложить asset на фон, который не был подготовлен с
его исключением. Это проверка согласованности входов; отсутствие остаточных
пиксельных ghosts дополнительно требует визуальной/геометрической оценки.

## Движение и валидность

Object asset и background должны иметь один world. Каждый timestamp выбранного
плана должен точно существовать в track; extrapolation/приближённое сопоставление
не применяются. Preview скрывает неуверенные poses и показывает причину.

Предмет следует recorded object track независимо от robot plan. Renderer не
прикрепляет его к TCP, не исправляет IK и не объявляет grasp успешным. Recipe
копирует `object_motion.npz`, пишет `validation.json`, наследует ограничения
object asset и сохраняет `grasp_success=unverified`, `synthesis_ready=false`.
Если архив содержит achieved TCP, diagnostic оценивает расстояние до наблюдённой
поверхности. TCP может находиться внутри предмета; это не grasp error/success.

## Реальный HO-Cap эксперимент

Episode: `hocap_named_plans_20261122/g10_2_190`. Выбран ID 2, белый флакон
`G10_2`; другие предметы остаются статическими distractors. Источник — две камеры,
190 frames, `hocap_tag_1`; подготовлены 24 frames/camera, 640×480.

**Происхождение prior:** metadata исходного эпизода явно указывает published
oracle masks/reference-assisted initial pose и model geometry из полной
831-frame записи. Новый mesh построен из RGB-D текущего клипа, однако crop/poses
опираются на этот prior. Это не независимая оценка automatic object tracking.
RGB-D frames 98 исключены из surface fusion, но supplied prior не переоценивался
без них: это sample exclusion, а не независимый object holdout benchmark.
UI отмечает `reference/oracle-assisted prior`; исходные сведения сохранены.

Окончательные расчёты:

| Стадия | run ID | Результат |
|---|---|---|
| object asset | `20261123T145947-f864e3fb8423` | 1727 vertices, 2828 triangles, 7240 measured samples; job 2.74 s |
| clean | `20261123T145950-ba55f625d89a` | selected object envelope excluded; job 30.02 s |
| train | `20261123T150022-07fe83afbc0c` | 150000 Gaussians, 1500 steps; training 31.39 s, job 33.18 s |
| CLI recipe | `20261123T150206-16045b345954` | UR10/2F-140 + object asset + exact clocks |

Surface fusion использовала 16 из 46 training observations; остальные
исключены по contact/confidence. Contact отмечен на 128 из 190 frames.
Медиана per-observation residual к prior — 4.04 mm **после** selection gate
8 mm. Это усечённая self-consistency statistic, не accuracy и не внешний GT.

Track valid на 189/190 frames. На frame 52 confidence = 0.401: preview скрывает
объект; gaps не превращаются в неподтверждённое движение.

Проверка фона на temporal holdout frame 98 с тех же камер:

| Камера | RGB PSNR dB | RGB coverage | RMSE к measured depth, mm | Depth coverage |
|---|---:|---:|---:|---:|
| 105322251564 | 36.14 | 83.13% | 8.18 | 67.45% |
| 108222250342 | 35.36 | 77.62% | 6.43 | 65.82% |

Generated RGB и completed depth исключены из reference pixels. Изменение маски
меняет population проверяемых пикселей: сравнение этих цифр с прежним фоном не
является контролируемым доказательством улучшения качества. Novel cameras,
скрытые поверхности, contact и физический успех здесь не оценены.

Recipe UR10/2F-140 сохраняет TCP-to-observed-surface median 16.36 mm и maximum
359.86 mm по valid object poses на **всём** demonstration interval. В него входят
подход/разведение; эти числа не измеряют grasp error. Нужны отдельные
подтверждённые contact phases и contact geometry для следующей проверки хвата.

Локальные evidence: `data/scene_object_final_probe_20261123.json` и run artifacts.
Первые расчёты `20261123T144920-f67c8674f4a8` (object),
`20261123T145027-1609e2f94537` (clean), `20261123T145058-6b24d04fa752` (train)
сохранены в истории. Окончательный проход расширяет exclusion bounds на всю
принятую поверхность; canonical mesh/track при этом тот же.

## Проверки и остаток работы

Полный Docker pytest: 632 passed, 13 skipped. Unit tests проверяют:
measured surface вместо копии prior, sample exclusion, distinct-time support,
unknown depth, bad-pose masking, occluders/near plane, world/clock constraints,
защиту от overlay на несовместимый фон и staleness до recipe. `node --check` для
изменённых JS и `git diff --check` проходят. Реальный CLI и browser проверяют
загрузку обоих motion tracks, frame 52/90/189, camera view и recipe reload.
Browser save создал `20261123T150539-b085dc8095e1`; после reload восстановлены
тот же background/object/plan, включая low-confidence visibility policy.

Остаются независимое автоматическое получение/refinement masks и tracks без
reference/oracle prior, достройка невидимых поверхностей, contact/grasp проверка
и при необходимости новый retarget run, lighting/shadows/occlusion validation,
batch renderer и visual export. Текущий объектный preview не снимает эти gates.
