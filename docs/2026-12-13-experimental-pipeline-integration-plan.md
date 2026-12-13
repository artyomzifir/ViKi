# Перенос экспериментального конвейера в основной ViKi

Дата: 2026-12-13. Основание: аудит рабочего дерева на `da4f06f`.
Статус: **план реализации; перечисленные изменения ещё не реализованы**.

## 1. Цель и граница завершения

Перенести подтверждённые части экспериментального конвейера в публичные модули
ViKi, чтобы Python API, CLI и веб-интерфейс выполняли одни операции с одинаковой
конфигурацией, сохраняли одинаковую семантику результатов и использовали общий
учёт запусков. Завершением считать воспроизводимый путь:

```text
записанный RGB-D эпизод + калибровка + явно указанные внешние assets
  → hand/object perception
  → подготовленная траектория человека
  → именованный план UR10 + Shadow с полной артикуляцией
  → фон для каждой выбранной записанной камеры
  → рецепт композиции с конкретными версиями плана, фонов и объектов
  → RGB-видео на шкале времени команд
  → экспорт команд, изображений, калибровки и provenance
```

**Инфраструктурное требование пользователя:** ровно один поддерживаемый
`docker/Dockerfile` и ровно один `docker-compose.yml`. Несколько build targets,
образов и сервисов разрешены. Экспериментальные сервисы находятся в этом же
Compose и явно обозначены как экспериментальные.

Обязательный результат этой итерации — offline кинематический и визуальный
конвейер для записанных камер. Его завершение не означает физический успех
манипуляции, восстановление невидимой геометрии, проверенный новый ракурс или
готовность обучения policy. Предоставленные модели и треки объектов допустимы
как явно объявленный тип входа; их наличие не считается успехом perception.

Два независимых рубежа:

1. **R1 — воспроизведён эксперимент.** Сохранённый результат 3 декабря доступен
   через стандартные артефакты, CLI, веб и экспорт; перенесённый расчёт повторяет
   исходный протокол с его зависимостями и проверенным префиксом.
2. **R2 — принят основной функционал.** Тот же модульный путь рассчитывает
   полный эпизод без обязательного экспериментального префикса, работает на
   другой заранее выбранной записи и проходит сквозную приёмку. До R2 новый
   метод остаётся явно экспериментальным, даже если его код уже находится в `viki/`.

## 2. Основание и существующие разрывы

- Стадии, именованные планы, manifests запусков, reconstruction/synthesis API и
  durable scene worker уже существуют. Их расширяем, не заменяем новым фреймворком.
- Удачный полный прогон описан в
  [fixed-camera протоколе, раздел Complete four-object trajectory](2026-12-02-fixed-camera-removal-composition.md#complete-four-object-trajectory-2026-12-03):
  831 состояние, восемь камер, 11 проверенных видео, сохранённый префикс из
  190 состояний, длительность команд 29.305032 s вместо исходных 27.666390 s.
  Основная оркестрация расчёта и подготовки этих результатов находится в `scripts/`.
- Экспериментальный anatomical finger fit и ретайминг находятся в `experiments/`.
  Штатный `retarget-shadow` использует другой mapping и другой способ решения;
  наличие этой команды не означает интеграцию удачного декабрьского метода.
- Подготовка фонов содержит пути, номера камер, object IDs, число кадров и
  ссылки на вручную проверенные результаты конкретной записи. CUDA mesh renderer
  уже находится в `viki/synthesis/`, но его полный рабочий путь вызывается скриптом.
- Стандартный trajectory export не переносит `gripper_command` и имена его
  каналов; dry-run и LeRobot имеют ограничения скалярного захвата. Красивое видео
  сейчас не доказывает, что стандартный экспорт сохранил ту же руку.
- Очередь обычных веб-стадий хранится в памяти; отдельная scene-очередь — на диске.
  Их GPU-ограничения ещё не координируют все способы запуска, включая SAM.
- Сейчас есть три Dockerfile и два Compose-файла. Scene-образ зависит от сборки
  сервиса `web`, а experimental-образ — от заранее существующего `viki-sam2`.

Исторические отрицательные результаты сохраняются. В частности,
[full-rig audit](2026-11-23-full-rig-shadow-validation.md) и
[surface comparison](2026-12-02-surface-reconstruction-comparison.md) не становятся
положительной проверкой novel-view reconstruction после переноса кода.

## 3. Что переносим и куда

Имена новых файлов и API ниже — целевые, а не утверждение об их наличии сейчас.

| Источник | Решение | Целевое место и граница ответственности |
|---|---|---|
| `experiments/shadow_hand_fit.py`, `tesollo_hand_fit.py` | Перенести общее сопоставление фаланг; сохранить отдельные embodiment profiles | `retarget/hand_fit.py`, `retarget/hand_profiles.py`; геометрию человеческой руки получать через публичный API `perception` |
| `experiments/shadow_timing.py` | Перенести в обязательный путь многосуставных команд | `retarget/timing.py`: ретайминг и проверки по каждому фактическому интервалу |
| `scripts/retarget_full_shadow_control.py` | Разделить алгоритм, входные данные и запуск | `retarget/object_targets.py`, `retarget/framewise.py`, существующие `plans.py`/`archive.py`; новый метод в общем retarget API |
| `scripts/refine_full_shadow_clearance.py` | Включить ограниченное уточнение и повторную проверку в метод | `retarget/refinement.py`, `retarget/validation.py`; не отдельное редактирование готового файла |
| `scripts/probe_verified_shadow_migration.py` | Сохранить как regression-протокол; общие assembly/validation вынести | Публичный retarget API + fixture в `benchmark`; исторический источник не превращать в default |
| `scripts/prepare_fixed_camera_layers.py`, `prepare_rig_stack.py`, `refine_rig_backgrounds.py` | Разделить masks, plate/depth и восстановление RGB | `perception` — маски; `reconstruction/camera_background.py` — фон; `benchmark` — параметры конкретного опыта |
| `scripts/prepare_full_rig_stack.py`, `rig_stack_common.py` | Убрать отдельную логику short/full и чтение конкретных путей при импорте | `RecordedSceneReader`, contracts и сериализованный recipe/fixture manifest |
| `scripts/render_verified_rig_stack.py`, `render_verified_shadow_control.py` | Перенести batch orchestration, VFR encoding и проверку PTS | `synthesis/batch.py`, `synthesis/video.py`; диагностические коллажи — отдельный отчёт |
| `viki/synthesis/warp_mesh.py`, `warp_kernels.py`, `robot_layers.py` | Сохранить и оформить backend/API; отделить CAD loading от выбора renderer | `synthesis/mesh_assets.py` и renderer backends внутри `synthesis`; чистое смешивание пикселей остаётся в `render` |
| `viki/synthesis/composite.py`, `recipes.py`, `motion.py` | Обобщить существующий публичный путь | Типизированные photographic/GS recipes; независимость photographic recipe от обученной GS |
| `scripts/run_fixed_camera_*`, `run_camera_*`, `compose_fixed_camera_preview.py` | Убрать вычислительные дубли | Тонкие вызовы общего API либо архивные примеры с указанием замены |
| `scripts/run_hocap_*`, `build_hocap_*`, `score_scene_backends.py`, `compare_scene_backends.py` | Перенести переиспользуемый import/evaluation/report code | Публичный `benchmark`; batch-скрипты допускаются как короткие драйверы конфигураций |
| MuJoCo replay, pressure/weld/polishing, BC/SAC, диагностические viewers | Оставить экспериментальными | `experiments/`, сервис `sim` в едином Compose; результаты не участвуют в основном gate |

Shadow — обязательный первый embodiment. Tesollo сохраняется отдельным
экспериментальным профилем; поддержка второго embodiment не является условием R2.
GS сохраняет текущие возможности и экспериментальный статус качества нового
ракурса. TSDF, новые методы реконструкции и улучшение GS в эту миграцию не входят.

## 4. Архитектура и контракты

```text
CLI / HTTP routes
       ↓
viki.workflows: проверка запроса, разрешение зависимостей, dispatch
       ↓                       ↓
прямое выполнение       viki.jobs: durable queue → worker
       └───────────────┬───────┘
             публичные API стадий
                       ↓
       versioned runs + артефакты + validation
```

`viki/workflows.py` и `viki/jobs.py` — небольшие общие модули; основу очереди
перенести из существующего `SceneJobStore`. Не строить универсальный distributed
DAG engine. Hardware capture/preview остаётся в текущем server/cameras пути.
CPU/GPU workers выполняют offline-операции.

Стадии импортируют `contracts` и публичный `__init__` соседей. Ни одна стадия
не импортирует `server`, `scripts` или `experiments`. `render` не получает
Torch, Warp, Pinocchio, SDK или FastAPI. Внешние HO-Cap assets нормализуются
benchmark-адаптером в обычные contracts; внутри retarget/render нет ветки по HO-Cap ID.

### Обязательные изменения contracts

| Контракт | Обязательная семантика |
|---|---|
| `HandGeometryTrack` | Имена landmarks/сегментов, joints в palm-local frame, pose ладони, source timestamps, validity/confidence, named world, provenance. Вычисление из внутренней hand model принадлежит `perception` |
| `CommandTimeline` | `source_timestamps_us`, `action_timestamps_us`, `source_frame_indices`; int64 µs, возрастающий порядок, явное соответствие source → action. Для RGB каждой камеры — её frame indices/timestamps, validity и объявленная политика синхронизации. После ретайминга времена не подменяют друг друга |
| План многосуставного робота | `q` и имена суставов манипулятора; `gripper_command` и имена каналов кисти; единицы, URDF/assembly hashes, base transform, saved placements, method/profile/config, timeline |
| `CameraBackgroundConfig` / artifact | Camera ID, K, world pose, masks и их revisions, plate, edit region, measured depth + valid mask, происхождение наблюдённых/сгенерированных пикселей, restoration backend и hashes |
| `ObjectAsset` / tracks | Имена/IDs, meshes/textures и hashes, transform mesh→track, poses/confidence/validity, source clock, named world, `pose_provenance` и `geometry_provenance` |
| `SynthesisRecipe` | Backend/capabilities, pinned plan/background/object run IDs, cameras, timeline mapping, render/encoding configuration; revisions immutable |
| `OperationRequest` / `JobRecord` | Operation name/version, episode, нормализованный config, зафиксированные зависимости, lane/resources, job/run IDs, progress/error/cancel state |

Перед расширением DTO переиспользовать подходящие поля `RecordedObjectTrack`,
`ScenePlanMotion` и существующих manifests; не заводить второй несовместимый формат
для тех же данных. Точные схемы и правила чтения записать в
`docs/architecture_contracts.md` в той же задаче, что и код.

Схему `plan.h5` и export schema поднять явно. Старые артефакты читаются адаптером
совместимости; отсутствующие данные помечаются unknown или ограничивают операцию.
Не заполнять неизвестные finger commands скалярным Robotiq opening и не
перезаписывать protected baselines. Визуализация читает saved placements из
выбранного плана, без нового IK и повторного FK в renderer.

Разделить состояния: `execution_status`, `kinematic_validation`,
`visual_validation`, `task_success`. Завершение job не устанавливает последние
три в pass. Старый `synthesis_ready` сохранять консервативным до явной миграции
его семантики; кинематический visual bundle допускается с `task_success=unverified`.

## 5. Рабочие пакеты и критерии приёмки

### M0. Зафиксировать исходный результат и протокол сравнения

**Задача.** Создать regression manifests для проверенного 190-state control и
831-state full control. Зафиксировать hashes входов, исходников, URDF/meshes,
weights, config, окружения, reviewed backgrounds, команд и видео. Сохранить
историю происхождения префикса, включая использованную старую модель finger fit.
Артефакты оставить вне Git; в `benchmark` хранить описания fixtures и проверку
доступности, в `docs` — протокол и ссылки на локальные артефакты.

Разделить проверки: импорт существующего control без пересчёта; повторение
расчёта по исходному протоколу; новый расчёт без префикса. Для первых двух
заранее зафиксировать, какие массивы обязаны совпасть побитово, какие метрики
сравниваются с численным допуском и как сравниваются decoded RGB. Допуски вывести
из повторяемости неизменённого алгоритма и записать **до** проверки переноса.
Изменение порога требует нового протокола, а не правки ожидаемого результата.

**Готово, когда:** целостность исходного control проверяется одной командой;
пропажа/изменение входа даёт явный отказ; результаты теста не изменяют baseline.
Есть независимый валидатор сохранённых команд и encoded PTS. Хеш MP4 проверяет
целостность архива, но не используется как универсальный допуск для новой сборки encoder.

### M1. Свести сборку и запуск к одному Dockerfile и Compose

**Задача.** Выполнить спецификацию раздела 6. Перенести зависимости без изменения
версий алгоритмов. Отделить runtime от test targets. Убрать скрытые установки
пакетов в пользовательском HOME и зависимость от вручную подготовленных образов.

**Готово, когда:** все сервисы собираются по одному Compose без локальных образов
предыдущей ViKi-сборки; host Python не нужен; normal/GPU/experimental проверки
проходят в своих targets. Камеры и два независимых xHCI продолжают работать.

**Зависимость:** M0 — чтобы отличить изменение среды от изменения алгоритма.

### M2. Ввести общие contracts и совместимость артефактов

**Задача.** Реализовать contracts раздела 4, validators и adapters старых схем.
Расширить public perception API для геометрии руки; не экспортировать внутренний
`HandParams` как межстадийный контракт. Добавить importer проверенного control
в обычный named plan с полной историей происхождения и saved placements.
Импорт не считать новым вычислением алгоритма.

**Готово, когда:** импортированный 831-state control читается существующим
механизмом именованных планов; все 6 arm + 24 hand/wrist канала, порядок имён,
source/action времена и poses сохранены. Старые Robotiq/Shadow планы продолжают
читаться; некорректные имена, frame/world/time mismatches отвергаются.

**Зависимость:** M0; среда M1 нужна для окончательной приёмки.

### M3. Перенести anatomical/object-relative retarget и валидацию

**Задача.** Выделить последовательность: human geometry → finger fit → phase /
object-relative palm targets → framewise arm/wrist IK → bounded clearance
refinement → общий ретайминг → полная проверка сохранённых команд → named plan.

Сохранить в первом профиле исходные correspondence, длины сегментов, веса,
temporal regularizer, объектные фазы, монтаж, пороги и алгоритм ретайминга.
Перенос на full vendor assembly не должен незаметно менять источник finger fit.
Hardcoded G10 IDs, пути и интервалы перенести в fixture/config. Ручные остаточные
коррекции конкретного объекта не копировать автоматически на другие объекты.

Зарегистрировать отдельно:

- `shadow-verified-continuation-v1`: воспроизведение с обязательным pinned prefix;
  этот режим сохраняет экспериментальный префикс и его provenance.
- `shadow-anatomical-object-v1`: полный расчёт без такого префикса; до приёмки R2
  экспериментальный. Его результат измеряется заново.

Существующий `retarget-shadow` сохранить как совместимый entry point старого
метода; не менять его математический смысл под прежним именем. Новый метод
доступен через общий `retarget` API и явный `method/profile`.

Ретайминг проверяет скорость **всех** каналов по каждому `Δt`, включая границу
prefix/suffix. После refinement заново проверяются весь сохранённый float32
массив, floor/self-collision, pose errors и соседние временные интервалы.
Профиль с self-clearance 1 mm обозначается именно так; он не наследует гарантий
другого профиля с 5 mm. Framewise проверки не объявлять непрерывной collision
проверкой между кадрами или проверкой столкновений со всеми объектами сцены.

Для full-control профиля сохранить существующий gate: максимальная ошибка
положения ладони по всему пути ≤ 20 mm, во всех carry/lift интервалах ≤ 1.5 mm
и ориентации ≤ 1°; минимальные margins не ниже `-1e-7` в единицах соответствующей
проверки. Self-clearance — 1 mm; 3 mm floor reserve является параметром solve,
а не новой заявленной гарантией результата. Наряду с pass/fail публиковать
измеренные RMS/max и изменение относительно baseline: прохождение широкого
gate само по себе не доказывает сохранение прежнего качества.

**Готово для R1, когда:** исходный протокол повторяется в рамках M0, prefix
побитово неизменён, итог записан в стандартный `plan.h5`; неуспешная проверка
оставляет диагностический run, но не принятую версию плана.

**Готово для R2, когда:** полный расчёт без prefix проходит объявленные gates
на исходной и второй заранее выбранной записи. Различные camera IDs, длина
эпизода и object IDs не требуют редактирования Python. Если алгоритм не проходит
gates, это отдельная исследовательская задача, а не основание ослабить приёмку.

**Зависимость:** M2.

### M4. Оформить подготовку масок и фиксированного фона

**Задача.** Вынести prompt/mask operations в `perception`, temporal medoid RGB
plate, устойчивый measured depth и restoration — в `reconstruction`.
Переиспользовать публичный `RecordedSceneReader`; параметры camera IDs, ролей
объектов, mask dilation, depth consistency и table proxy вынести в config.
При переносе SAM сохранить режим propagation/chunking; его изменение требует
отдельного сравнения, поскольку оно может менять маски.

Reviewed mask/background принимается как явный versioned input. Специальные
ветки «камера 108» / «камера 117» заменить ссылками на конкретные revisions.
Поддержать начальный background и локальный edit mask без изменения наблюдённых
пикселей вне разрешённой области. Сохранить существующий публичный вызов
`restore_camera_background` через compatibility wrapper на время миграции.

**Готово, когда:** восемь фонов воспроизводятся по pinned inputs; measured depth
сохраняет validity и NaN, inpainting не создаёт измеренную глубину; provenance
различает наблюдённый RGB, восстановленный RGB и supplied geometry. Одна новая
камера обрабатывается конфигурацией. Отсутствие нужной маски/калибровки явно видно.

**Зависимость:** M2; GPU-среда M1.

### M5. Сделать recipe-driven batch rendering основным API

**Задача.** Ввести photographic recipe, который не требует обученной GS.
Recipe фиксирует named plan run, background run для каждой камеры, объектные
meshes/tracks, transforms, timeline, renderer и его настройки. Объектные poses
сопоставлять по source clock и затем переносить на action clock; после ретайминга
не искать объект по равенству action timestamps исходным recording timestamps.

Вынести общую CAD asset loading часть и оформить Warp backend с lazy imports.
Он использует единый visibility pass/BVH для робота и объектов. Table bounds,
shadow parameters, depth tolerance и supersampling фиксируются профилем.
Нет CUDA — явная неподдерживаемая capability, без скрытой подмены renderer.

`compose_camera_video` принимает выбранный фон, а не требует одновременно LaMa,
MI-GAN и FLUX. Сравнение backend-ов и подписанные коллажи остаются в benchmark;
датасетные RGB кадры не содержат диагностических надписей. Финальный preview
строится тем же backend, что batch; интерактивный WebGL preview помечается как
приближённый и не используется для оценки пиксельного совпадения.

**Готово, когда:** стандартный recipe даёт восемь видео + диагностические
композиции исходного протокола; каждое декодируется в 831 кадр с точными int64
action PTS, нормализованными к объявленному началу. Проверены frame order,
длительность последнего кадра, отсутствующие/дублированные кадры. Ошибка encoder
не оставляет completed run. Для нового эпизода число кадров не зашито в код.

Photographic backend допускает только соответствующие записанные камеры;
запрос произвольной новой камеры отклоняется. Pinned dependencies и staleness
проверяются до рендера. Повторный запуск не перезаписывает предыдущий run.

**Зависимость:** M2, M4; для стандартного движения — импорт M2 или расчёт M3.

### M6. Объединить исполнение CLI и веба

**Задача.** Перенести durable job store из synthesis в нейтральный модуль,
добавить offline operations M3–M5, export и существующие операции без дублирования
алгоритмов. CLI и HTTP используют один parser/validator эффективного config и
один dispatcher. До постановки в очередь имена зависимостей разрешаются в run IDs
и hashes; worker повторно проверяет их перед исполнением. Переключение active
plan после submit не меняет уже отправленную задачу.

Очередь различает CPU/GPU lanes, учитывает RAM/threads и общую GPU lease для SAM,
scene jobs, renderer и прямого CLI. Выполнение тяжёлого CPU solve отделено от
FastAPI; multiprocessing не запускается небезопасным fork из server threads.
Запись job атомарна; retry создаёт явный новый attempt, не второй скрытый accepted run.
Restart сверяет running jobs и manifests, оставляя interrupted, если завершение
не подтверждено. Resume optimizer, continuation и полный restart различаются.

Веб: выбор method/profile, планов и входных assets; редактирование/выбор масок;
выбор камер и recipe; запуск, progress/cancel, результаты проверок и экспорт.
Нет второй формулы phase detection, retiming или render defaults в JS/routes.
Объекты очереди создаются в lifespan и передаются через `deps.py`.
Старые experimental viewer branches `shadow_object`/`tesollo_object` переводятся
на обычные named plans через importer, затем удаляются из рабочего пути.

**Готово, когда:** одинаковый сериализованный запрос через Python, CLI direct,
CLI enqueue и HTTP даёт одинаковые inputs/config и эквивалентные артефакты по M0;
различия IDs и wall-clock metadata разрешены. Пройдены submit/restart/cancel/
retry/stale-input проверки. Веб не требует запуска скрипта в терминале.

**Зависимость:** базу queue/dispatch можно делать после M2; полная приёмка после M3–M5.

### M7. Исправить export и чтение полного действия

**Задача.** Расширить numpy-only trajectory bundle: arm/hand channel names,
команды всех суставов, source/action времена и frame mapping, transforms и
provenance. При выбранном synthesis run включать RGB assets и camera calibration
с точной привязкой к action clock. Без synthesis run обычный trajectory export
остаётся доступен. Явно описать state/command semantics и последний interval;
не называть следующий индекс командой «через 1/30 s» при переменном `Δt`.

Многоканальный dry-run должен копировать и проверять все команды. Исправить
scalar-only предположения там, где они мешают выбранному основному пути.
LeRobot не является обязательным gate этой итерации: неподдерживаемые
многоканальные/variable-rate наборы должны отклоняться с причиной. Его доведение
— отдельная задача с явным общим resampling изображений, joints и object poses,
а не молчаливой заменой timestamps на номинальный fps.

**Готово, когда:** независимый reader экспортированного bundle восстанавливает
те же 30 командных каналов Shadow assembly, их имена и порядок, все 831 времени,
соответствие RGB и transforms. Чтение не требует `experiments/`, исходной рабочей
директории или server. Регрессионный Robotiq export остаётся корректным.

**Зависимость:** M2; визуальный export после M5; UI после M6.

### M8. Убрать рабочие дубли и закрыть приёмку

**Задача.** После сравнения удалить из рабочего пути скриптовые реализации
перенесённых алгоритмов. Оставить короткие reproduction drivers и архивные
инструкции с указанием исторического commit. Добавить публичные benchmark APIs
для повторяемых метрик; сохранить raw reports, отрицательные результаты и
разделение supplied/oracle/perception inputs.

Обновить package README, корневой README, AGENTS, SETUP_GUIDE, contracts, math,
roadmap и paper/code divergences по фактическому состоянию. Historical reports
не переписывать как будто они получены новым кодом; добавить ссылки на повтор.

**Готово, когда:** gates раздела 7 пройдены, новых импортов `experiments`/`scripts`
из `viki` нет, запуск описанного сценария не требует ручной правки NPZ/JSON,
копирования промежуточных каталогов или `pip install` в контейнере.

**Зависимость:** M1–M7.

## 6. Спецификация единого Docker

### Targets одного `docker/Dockerfile`

```text
base / dependency build stages
  └─ runtime                camera SDKs, core ViKi, ORT; без PyTorch
       ├─ test              runtime + pytest/dev dependencies
       └─ gpu-runtime       CUDA toolkit, Torch/SAM, GS, restoration, Warp
            ├─ gpu-test     GPU smoke/integration tests
            └─ experimental MuJoCo/Gymnasium/SB3 и experiment dependencies
```

`runtime` не означает «запрет CUDA»: существующий ONNX Runtime CUDA и необходимые
camera SDK библиотеки сохраняются. `experimental` наследует stage того же
Dockerfile, а не внешний локальный тег `viki-sam2`. Runtime targets не наследуют
pytest target. Heavy imports остаются lazy.

| Сервис в едином Compose | Target | Профиль | Назначение |
|---|---|---|---|
| `web` | `runtime` | default | API, UI, hardware preview/capture |
| `cpu-worker` | `runtime` | default | Offline CPU operations, включая retarget |
| `scene-worker` | `gpu-runtime` | default | Общая GPU lane: SAM, background, GS, render |
| `cli` | `runtime` | `tools` | CPU direct commands и submit любых jobs |
| `scene-gpu` | `gpu-runtime` | `tools` | Прямой GPU CLI с той же lease |
| `sam2` | `gpu-runtime` | `tools` | Совместимый CLI entry point; отдельный стек зависимостей не нужен |
| `terminal` | `runtime` | `tools` | Отладочная оболочка |
| `test` | `test` | `tools` | Полный hardware-independent pytest suite |
| `test-gpu` | `gpu-test` | `tools` | Реальные CUDA/backend smoke и integration checks |
| `sim` | `experimental` | `experimental` | Экспериментальные MuJoCo/BC/SAC скрипты |
| `test-experiments` | `experimental` | `experimental` | Проверка загрузки и smoke экспериментального окружения |

Для `sim`/`test-experiments` задать `profiles: [experimental]`, Compose label
`org.viki.status: experimental` и соответствующий комментарий/README. Эти
сервисы не стартуют при обычном `up`. Сервис `scene-worker` обслуживает и принятые,
и экспериментальные backend-ы; статус метода хранится в registry/capabilities и
показывается в UI, а не выводится из того, что он использует GPU.

### Обязательные изменения сборки

1. Объединить `docker/Dockerfile.scene` и `experiments/Dockerfile` в stages
   основного файла; после переноса удалить эти два файла и
   `docker-compose.experiments.yml`. Все действующие инструкции используют
   обычный `docker compose`, без обязательного второго `-f`.
2. Убрать `additional_contexts: service:web` и `FROM` с локальным ViKi image tag.
   Сборочный граф выражается внутренними stages единственного Dockerfile.
3. Зафиксировать реально проверенные runtime/GPU/experimental зависимости в
   constraints/lock-файлах. На этой миграции не обновлять заодно Torch/CUDA/SAM/
   Warp/Pinocchio; текущие заявленные GPU anchors — CUDA 12.8, Torch 2.8.0,
   torchvision 0.23.0, gsplat 1.5.3, Warp 1.10.1 и pinned SAM commit из Dockerfile.
   Сверить их с окружением baseline, включая пользовательские site-packages.
4. Все обязательные Python/system dependencies устанавливать при build.
   После устранения скрытых зависимостей задать `PYTHONNOUSERSITE=1`.
   Проверять зависимости и imports; особенность `rtmlib`/headless OpenCV оформить
   явно, не устанавливать конфликтующие OpenCV distributions ради metadata check.
5. Исключить recordings, model weights, caches и outputs из build context через
   `.dockerignore`; `data/default_configuration.json` оставить доступным, если
   он нужен сборке. Runtime данные и модели подключать volumes. Весам и meshes
   нужны manifest/hash и preflight availability, а не включение в image.
6. Общие mounts/env описать anchors; hardware grants сохранить у требующих их
   сервисов. Не менять рабочую двух-Kinect USB-топологию. Сохранить UID/GID,
   сигналы завершения, writable caches и проверенную GL конфигурацию K4A.
7. Ввести общий бюджет CPU/RAM и GPU concurrency для одновременно работающих
   web/workers. Не считать безопасными независимые максимумы каждого контейнера.
   Значения привязать к фактическому host; не копировать без проверки текущие
   противоречивые комментарии о 15 GiB RAM и лимит scene-worker 20g.

### Целевой запуск и проверка

Команды этого подраздела — интерфейс **после реализации**, не текущая инструкция:

```bash
docker compose build
docker compose up -d
docker compose run --rm cli --help
docker compose run --rm cli retarget <episode> --method shadow-anatomical-object-v1 --config-json <config.json> --enqueue
docker compose run --rm test
docker compose run --rm test-gpu
docker compose --profile experimental build sim test-experiments
docker compose --profile experimental run --rm sim experiments/<script>.py
docker compose --profile experimental run --rm test-experiments
```

В приёмке M1 дополнительно собрать все tool targets, выполнить `docker compose
config`, проверить отсутствие зависимости от ранее созданных образов в отдельном
builder/окружении. Не удалять рабочие образы или пользовательские данные ради
clean-build теста. GPU smoke должен реально выполнить ORT CUDA inference,
SAM inference, LaMa restoration, Warp render и GS kernel, а не только
`import torch`. Другие предлагаемые restoration backend-ы проверяются отдельно.
Недоступный backend показывается как
непроверенный; пропущенный тест не превращается в pass.

## 7. Итоговая приёмка: что означает «даёт тот же результат»

| Gate | Проверка | Условие завершения |
|---|---|---|
| G0 — baseline | M0 manifests и protected hashes | Исходные inputs/results неизменны, допуски объявлены до сравнения |
| G1 — contracts | Import/export/readback, старые schemas, negative cases | Все каналы, frames, units/worlds и оба времени сохранены; неизвестное не подделано |
| G2 — retarget R1 | Пinned prefix + full experiment protocol | Побитовые инварианты и исходные кинематические gates соблюдены; numerical deltas опубликованы |
| G3 — retarget R2 | Без prefix, две заранее выбранные записи | Нет специальных путей/IDs в коде; full-path проверки проходят либо метод остаётся experimental |
| G4 — изображения | Reference frames, masks/depth, visibility и decoded videos | Принятый профиль воспроизведён в рамках M0; каждый RGB соответствует action/source mapping |
| G5 — entry points | Python, direct CLI, queued CLI, HTTP | Одинаковые effective config/dependencies и эквивалентные результаты; UI просмотрен на реальном run |
| G6 — lifecycle | Restart, cancel, retry, stale inputs, resource conflict | Нет потерянных pending jobs, ложных completed/accepted результатов и обхода GPU lease |
| G7 — deployment | Build всех targets из единого Dockerfile/Compose | Нет ручной установки dependencies; basic/GPU/experimental проверки имеют отдельные отчёты |

После каждого изменения — полный Docker test suite по AGENTS; для затронутого JS
добавительно `node --check`. Тесты отделить на быстрые synthetic unit/contract,
GPU integration и реальные fixture regressions. Маленький synthetic e2e нужен
для многоканальности, variable-rate timestamps и export readback; настоящая
831-frame запись нужна для приёмки алгоритма, она не должна выполняться при
каждом запуске обычного pytest. Наличие файлов/успешный exit code недостаточны.

Замеры времени, peak RAM/VRAM, throughput и длительности stages выполнять после
фиксации алгоритма и среды. Отдельно измерять cold/warm model/cache, конфигурацию
потоков и hardware. Для hand/object качества сохранить coverage и различие между
внешним эталоном, oracle inputs и самосогласованностью; tracking RMS не называть
абсолютной точностью системы или вероятностью успешного захвата.

## 8. Порядок работ и ограничение объёма к диплому

Рекомендуемый порядок merge-пакетов:

1. **M0 → M1:** зафиксировать доказательную базу, объединить Docker без смены метода.
2. **M2 → M3/R1:** contracts, импорт, полноценный plan и повторение известного метода.
3. **M4 → M5:** формализованные backgrounds и batch rendering по recipe.
4. **M6 + M7:** общий запуск, веб-путь и полный dataset export; базу M6 и
   невизуальную часть M7 можно разрабатывать после M2.
5. **M3/R2 → M8:** новый prefix-free прогон, вторая запись, итоговые проверки,
   документация и замеры. Prefix-free проверку начинать сразу после M3/R1,
   чтобы не обнаружить проблему алгоритма в конце UI-работ.

Это перенос алгоритмов и форматов, а не только уборка интерфейса. Календарный
срок зависит прежде всего от R2: сохранённый качественный результат содержит
проверенный и ранее отредактированный prefix. Принципиально нельзя обещать такой
же результат на новой записи только на основании успешной упаковки R1.

Для завершения текста диплома в январе писать разделы метода/ограничений
параллельно с M0–M3 и зафиксировать дату прекращения функциональных изменений
до финальных замеров. После R1 можно описывать воспроизводимый эксперимент;
заявление о принятом общем функционале требует R2. Если R2 выявляет новую
исследовательскую проблему, честная граница дипломного результата — R1 с явно
указанными входами и ограничениями, а не понижение требований задним числом.

Не включать в обязательный январский объём: физический replay/успешный хват,
RL/BC training, доведение Tesollo, новый GS/TSDF метод, произвольные novel views,
relighting и полную LeRobot-интеграцию. Эти направления сохраняют experimental
сервисы и отдельные протоколы; они не блокируют завершение основного
кинематического и визуального результата.

## 9. Реестр задач реализации

| Задача | Статус | Проверка |
|---|---|---|
| M2a/M3 — общий `CommandTimeline` и `retarget/timing.py` | код, DTO, compatibility re-export и regression cases добавлены | ожидает функциональную приёмку root: импорт публичного API, behaviors variable-rate/overflow/immutability, затем полный suite один раз при финальной интеграции |

Не запускать полный suite в задаче переноса: Gooses не выполняет полные тесты,
функциональную приёмку и однократный финальный прогон выполняет root/Codex.
Этот реестр фиксирует, что implementation task завершена, но не заменяет
приёмку M2a/M3.
