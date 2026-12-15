# План реализации Scene Preparation в ViKi

Дата: 22 ноября 2026. Статус: план реализации, код этих этапов ещё не добавлен.
Основание: [обзор статей и стека](2026-11-22-scene-preparation-literature-and-stack.md), [текущие контракты](architecture_contracts.md), [named plans и manifests](2026-11-22-named-plans-and-run-provenance.md).

## Принятые требования

1. Продукт работает как с записями реальных ригов, так и с уже скачанными датасетами, включая HO-Cap. Возможность досъёмки не является обязательным условием.
2. Измеренный depth — основной источник метрической геометрии: registration, initialization, dense depth supervision, proxy/collision geometry. Backend без реального использования доступной глубины не становится основным.
3. Маски, нормали, чистый фон, текстуры, полные meshes и другие производные вычисляются внутри продукта либо принимаются готовыми. Их отсутствие не требует от пользователя вручную собирать внешнюю цепочку.
4. Нейросетевое восстановление допустимо как штатная часть подготовки: segmentation, temporal inpainting, depth/normal completion, texture restoration, completion скрытых поверхностей. Выбор методов определяется качеством и ресурсами; исходные записи сохраняются.
5. Three.js можно обновлять. Обновление делается вместе с addons/loaders и визуальной проверкой существующих Viewer/Extract/Retarget.
6. До экспорта должны существовать воспроизводимые assets, проверенная композиция движения, камеры и presets. Экспорт выбирает комбинации и получает готовые последовательности без повторного решения reconstruction/retarget.

## Результат для пользователя

После Retarget появляется Scene Studio: выбрать сцену и планы → автоматически подготовить assets → просмотреть действие с заменённым человеком → расставить камеры → настроить свет/цвет → сохранить вариант подготовки.

В Export выбираются планы, camera rigs, appearance presets и seeds. Показываются число запрошенных вариантов, уже готовые результаты и причины исключения несовместимых сочетаний. Рендер выбранных вариантов может выполняться при экспорте с кешированием; заранее перемножать и хранить все видео не обязательно.

## Стек и границы решения

| Задача | Начальное решение | Когда менять |
|---|---|---|
| Реконструкция | Depth-supervised Gaussian backend на Nerfstudio/gsplat; первый кандидат DN-Splatter | Если короткий smoke показывает несовместимость, недостаточную геометрию или неприемлемые ресурсы: минимальный dense-depth adapter Splatfacto вместо переключения на RGB-only |
| Вид сцены | Static GS background + отдельные rigid object assets + robot/gripper meshes | Neural nonrigid 4DGS только для объектов, которым действительно нужна деформация |
| Удаление человека | Существующий SAM-path + автоматические human prompts; первый кандидат temporal inpainting — ProPainter | Закрепить backend по smoke; более тяжёлый VOID проверять при недостаточном качестве основного |
| Web | Spark + обновлённый vendored Three.js | PlayCanvas остаётся запасным решением, не второй обязательной студией |
| Финальный render | Isaac Sim/Replicator с проверенным 3DGRUT → USD bridge | Если smoke не проходит: SuGaR GS-to-textured-mesh bridge и BlenderProc; сравнение качества до закрепления backend |
| Оркестрация | Существующие run manifests + отдельный процесс worker и файловое состояние | Без универсального workflow engine и распределённого кластера на первом этапе |

Перед долгим обучением нужно доказать совместимость полного короткого пути. Браузерный preview не является единственной проверкой возможности финального batch rendering.

## Этап 0. Зафиксировать входы и проверить технический проход

**Где:** небольшой эксперимент в `scripts/`, результаты в `data/`, протокол в `docs/`.

- Выбрать один HO-Cap эпизод с предметом и существующие UR/KUKA × две модели захвата. Успешность каждого плана проверять отдельно.
- Добавить второй вход: доступную запись реального рига, без требования новой съёмки. Если в ней нет пригодного действия/плана, сначала проверить input/reconstruction path; не объявлять полную end-to-end проверку.
- Зафиксировать frame/camera subsets для обучения и оценки. HO-Cap oracle masks/poses, если используются, отметить отдельно; затем повторить автоматическое получение производных.
- На маленьком фрагменте проверить dense measured depth в trainer: наличие ненулевого depth loss, его mask/units и влияние на геометрию.
- Получить тестовый Gaussian asset, совместить его с robot mesh, отрендерить несколько кадров и проверить поддерживаемые depth/labels.
- Проверить 3DGRUT → выбранная версия Isaac Sim: камеры, metric transform, color space, visibility, meshes вместе со splats. Если не работает, проверить mesh bridge до расширения кода.
- Измерить время и peak RAM/VRAM. Выбранные зависимости и версии закрепить в отдельных Docker-образах; не устанавливать их в основной web image.

**Готово, когда:** сохранён воспроизводимый короткий проход от записанного RGB-D до кадра робота в сцене и принято решение о backend. Записаны ограничения модальностей и ресурсов. Если нужна более мощная compute-машина, это видно здесь; artifacts и job specification остаются переносимыми.

## Этап 1. Единый recorded RGB-D reader и диагностика входа

**Где:** `viki/perception/recorded.py`, публичный экспорт в `viki/perception/__init__.py`; общие DTO в `viki/contracts.py`; адаптер реконструкции в `viki/reconstruction/inputs.py`.

Выделить из существующего cloud/segmentation-кода чтение кадров и camera/depth geometry. SDK-специфичные операции остаются в `cameras/` и доступны через публичный интерфейс. Новая стадия не импортирует `_camera_samples` или другие внутренности соседей. Перенос делается с сохранением нынешней геометрии cloud, без общего рефакторинга perception.

Reader выдаёт camera ID, timestamps/frame mapping, RGB, зарегистрированный depth в метрах, validity/confidence, intrinsics, distortion policy, world transforms и provenance. Не держит всю запись в RAM. Калибровку depth→color применяет явно; resize не подменяет registration.

Input inspection составляет capability report: какие камеры/каналы/калибровки/траектории есть, что можно восстановить автоматически и что неизвестно. Готовые masks/normals/meshes — ускорители, а не обязательные поля.

Если depth частично отсутствует, использовать другие виды/временные наблюдения и confidence-aware neural completion. Если depth отсутствует целиком, поддержать явно помеченную estimated-depth ветвь с привязкой масштаба к доступной геометрии/плану. Недостающие calibration/poses можно оценивать, но для вставки метрического робота нужен проверенный world alignment. Если данных для него нет, предоставить коррекцию в редакторе, а не придумывать масштаб.

**Готово, когда:** риг и HO-Cap дают одинаковые DTO; проверены проекции, units, coordinate transforms, пропуски кадров и отсутствие regressions текущего cloud/segmentation.

## Этап 2. Durable artifacts и запуск долгих стадий

**Где:** `viki/runs.py`, новые `viki/reconstruction/` и `viki/synthesis/`, `docker/`, `docker-compose.yml`, worker client в серверном DI.

- Схемы `ReconstructionAsset`, `SceneRecipe`, `CameraRig`, `AppearancePreset`, `SynthesisRequest`, `ValidationReport` объявить в contracts; тяжёлые зависимости туда не попадут.
- Reconstruction run пишет новые assets и manifest. Scene recipe фиксирует ссылки на конкретные версии assets/object tracks/plan runs.
- До начала работы сохранять job request и состояние; worker работает вне процесса FastAPI. Логи/checkpoints остаются после рестарта UI.
- Для первого варианта: один GPU-job одновременно; CPU-only операции можно совмещать по измеренному бюджету. Ограничить decoding/chunks, native threads и RAM.
- Поддержать повторное использование завершённых стадий, продолжение с поддержанного checkpoint и отмену на безопасных границах. Resume не заявлять там, где конкретный backend начинает заново.

Предлагаемый layout:

```text
episode/intermediates/runs/
  reconstruction/<run_id>/
    manifest.json
    inputs.json
    masks/ restored/ objects/
    background.ply
    proxy_mesh.*
    validation.json
  scene_prepare/<run_id>/
    manifest.json
    recipe.json
    previews/
    validation.json
  synthesis/<run_id>/
    manifest.json
    frames/ annotations/
```

Большие промежуточные данные можно удалять по явной cache policy после публикации результата. Canonical assets, recipe и необходимые зависимости сохраняются; web-compressed preview не заменяет исходный asset.

**Готово, когда:** короткая стадия переживает рестарт сервера, её состояние корректно сверяется с процессом, повторный запрос использует cache, ошибка не публикует частично готовую сцену.

## Этап 3. Автоматическая подготовка фона и предметов

**Где:** `viki/reconstruction/masks.py`, `restoration.py`, `objects.py`; используемые perception-операции вызываются через публичные API.

1. Найти человека целиком, руки и manipulable objects; протянуть маски по видео и согласовать между видами. Дать исправление prompts/masks в UI для сложных случаев.
   Если object tracks ещё не вычислены, запустить существующий scene/object pipeline через публичный API и получить их из записи. Готовые GT poses не являются обязательным входом; недостаточно уверенный трек требует refinement или коррекции.
2. Отделить static background от всех движущихся элементов. Использовать разные реальные наблюдения поверхности, если они есть.
3. Заполнить недостающий фон temporal inpainting и/или multi-view-guided completion. Сначала получить грубую depth-согласованную сцену, затем использовать её reprojections как дополнительные ограничения восстановления, если выбранный backend это поддерживает.
4. Строить canonical object assets по RGB-D и object tracks: обратным SE(3)-преобразованием объединять наблюдения одного предмета. Для невидимых сторон разрешить geometry/texture completion. Готовый mesh из датасета можно использовать, но он не обязателен.
5. Получить нормали из depth, исправить невалидные области; нейросетевые нормали и depth completion подключать с confidence.

Держать original RGB/depth и restored данные раздельно. Измеренные согласованные depth samples имеют приоритет; synthesized regions можно использовать для полноты/внешности с отдельным весом и источником. Детали, добавленные restoration, не должны разрушать силуэты, contact geometry и согласованность камер.

**Готово, когда:** на старом эпизоде без empty-scene scan автоматически получены подготовленные background observations и один отдельный object asset. Нет обязательного шага «снять фон» или «скачать готовую модель». Есть previews masks/completion и оценка согласованности видов.

## Этап 4. Depth-supervised реконструкция сцены

**Где:** `viki/reconstruction/backends/`, `run.py`, `geometry.py`, `evaluate.py`.

- Использовать известные camera poses и метрический масштаб; любые normalization transforms сохранять и обращать при композиции.
- Инициализировать Gaussians по отфильтрованному measured RGB-D; обучать RGB + dense depth + normal/geometric constraints в поддержанном backend.
- На пропусках использовать completed depth с отдельной confidence/mask; не заставлять модель объяснять sensor outliers.
- Получить static background GS и proxy mesh для visibility/shadows/collision. У object assets отдельно хранить visual geometry и contact geometry.
- При необходимости делать restoration/refinement-проход, проверяя его на held-out видах и измеренном depth.
- Выпускать web preview asset и validation/coverage report вместе с canonical asset.

**Готово, когда:** в reconstruction действительно используется depth; фон не содержит ghosts человека; object asset отделён; качество на holdout сохранено в отчёте. Улучшение картинки не оценивается только по обучающим кадрам.

## Этап 5. Композиция готового плана

**Где:** `viki/synthesis/scene.py`, `motion.py`, `validation.py`.

- Scene recipe связывает фон, object assets, object trajectories и выбранные named plan runs.
- Robot/gripper visuals анимируются по сохранённым joints/placements; проверяются base transform, mounting, mimic joints, units и временная шкала.
- Вставить материал робота, согласовать exposure/WB с фоном, настроить proxy/shadow-catching surfaces.
- Проверить кадры подхода, контакта, переноса и отпускания: visibility, взаимные пересечения, grasp/track consistency.
- Планы с разными роботами/захватами могут иметь разные valid intervals и object trajectories. Изменение внешности не должно скрывать невалидную кинематику. Автокоррекция движения, если потребуется, сохраняется как новый план; renderer не исправляет joints незаметно.

**Готово, когда:** исходный человек заменён роботом на всём выбранном клипе, изображение соответствует экспортируемому robot state, предмет не телепортируется, front/behind occlusion проверены. Кинематическая согласованность и физический успех остаются разными метриками.

Это первая законченная функциональная поставка: CLI может получить клип из готовой записи и плана, даже до полного редактора.

## Этап 6. Three.js и Scene Studio

**Где:** `viki/server/static/js/vendor/`, `scene3d.js`, новый `scene_studio.js`, `index.html`, отдельные routes/deps.

- Обновить Three.js и все используемые addons/loaders согласованно, закрепить локальные версии, подключить Spark. Сохранить no-build frontend.
- Проверить текущие cloud/skeleton/object/robot layers, camera frusta, grid, orbit, picking, timeline, resize и загрузку STL/OBJ/Collada на существующих эпизодах.
- Добавить выбор scene/assets/plans и timeline. Редактирование создаёт draft recipe; сохранённые revision остаются неизменными.
- Камеры: gizmo, look-at, intrinsics/resolution, пресеты, static/orbit trajectories, wrist-camera attachment. Несколько камер могут образовывать один синхронный rig.
- Свет/внешность: исходный calibrated preset, lights/HDRI, материалы, exposure/WB/tone mapping и диапазоны вариаций. Полученные значения обязаны сохраняться в recipe.
- Быстрый web view даёт навигацию; финальное preview из batch backend показывает реальный результат выбранных света и материалов. Неподдержанный параметр не должен существовать как неработающая ручка.

**Готово, когда:** после перезагрузки страницы восстановлены камеры, настройки, план и точный revision сцены; существующий Viewer работает; итоговое preview использует тот же recipe, что экспорт.

## Этап 7. Управляемые варианты и массовый синтез

**Где:** `viki/synthesis/cameras.py`, `appearance.py`, `render.py`, renderer adapter выбранного backend.

- Отделить calibration, appearance augmentation и relighting в данных recipe. Пользователь может свободно пользоваться neural restoration; происхождение отражается в manifest без обязательных ручных подтверждений.
- В режиме согласованного исходного света подобрать материалы/свет robot foreground и contact shadows. Для полного изменения света использовать поддержанный mesh/PBR или relightable backend; обычный GS не выдавать за восстановленную BRDF.
- Seeds и randomization по умолчанию фиксировать на последовательность. Движущиеся камеры и свет задаются явными time functions; цвет не мерцает случайно каждый кадр.
- На каждый кадр выпускать RGB и поддержанные depth/instance masks/camera matrices, robot states и timestamps. GS expected depth и mesh z-depth не смешивать без указанной convention/validity.
- Валидировать combinations, выполнять jobs чанками, публиковать завершённые outputs атомарно, кешировать по полному набору входов.

**Готово, когда:** несколько видов и два appearance presets воспроизводимы по recipe/seed, annotations соответствуют RGB, повторный запуск использует cache, ошибка одной комбинации не портит остальные.

## Этап 8. Export и приёмка продукта

**Где:** `viki/export/`, `viki/server/static/js/export.js`, API export и package README.

- Добавить выбор scene revision, нескольких plan runs, camera rigs, appearance presets и seeds.
- Рассчитать requested/accepted/cached/pending combinations. Отдельно показать число исходных demonstrations и observation variants.
- Для multiview sample сохранить несколько синхронных streams; single-view copies сохраняют общий source ID. Train/test splitting группируется по исходным episodes/scenes.
- Зафиксировать action convention и alignment: изображения `t`, robot state `t`, действие по схеме датасета. Каждая последовательность хранит источник, recipe и render run.
- Первый полноценный выход: versioned self-contained visual trajectory bundle. LeRobot интегрировать после него; один LeRobot dataset объединяет совместимый embodiment/action schema.
- Документировать CLI, UI, ресурсы, supported inputs/modalities и реальные ограничения; добавить протокол измерений в `docs/`.

**Приёмка:** один HO-Cap эпизод, прошедшие валидацию UR/KUKA × два grippers, три camera rigs и два appearance presets. При четырёх пригодных планах — 24 запрошенных варианта до фильтрации. Отдельный проход на записи реального рига. Повторить с автоматически вычисленными masks/derivatives, а не только с oracle assets.

Проверки включают весь pytest через Docker, `node --check` затронутого JS, browser regression Three.js и настоящий end-to-end render. Unit tests концентрируются на units/poses/timing, depth validity, recipe versioning, plan isolation, cache invalidation и RGB/labels correspondence. Качество reconstruction проверяется сохранённым экспериментом, а не тестом, повторяющим реализацию.

## Порядок поставок

1. **Техническая основа:** короткий smoke + reader + durable worker/artifacts (0–2).
2. **Полный узкий проход:** автоматические производные → depth reconstruction → робот в сцене → CLI clip (3–5).
3. **Редактируемая подготовка:** обновлённый Viewer и Scene Studio с сохраняемыми камерами/светом (6).
4. **Фабрика данных:** варианты, batch synthesis, export и проверка двух типов источников (7–8).

Первой задачей реализации будет этап 0 вместе с минимальным reader из этапа 1. Оценку сроков и ресурсов дать по его измерениям; не закладывать неподтверждённую скорость внешних research pipelines в обещания продукта.
