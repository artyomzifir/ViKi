# Scene Studio: первый работающий этап

Дата: 22 ноября 2026. Ветка `4dgs`. Продолжение
[плана реализации](2026-11-22-scene-preparation-implementation-plan.md).

## Что работает

- Публичный `RecordedSceneReader`: streaming RGB-D, timestamps, калибровка,
  depth→color registration, исправление distortion, z-buffer, метрические units,
  validity и корректировка intrinsics при resize. Пропуски depth остаются NaN;
  неизвестная registration не заменяется resize или угаданным transform.
- `scene-inspect`: capabilities и диагностика камеры/глубины.
- `scene-prepare`: выборка кадров, зарегистрированные RGB-D observations,
  bounded voxel seed cloud, стандартный Gaussian PLY для предпросмотра начальных
  primitives, previews и provenance. Есть cache matching inputs/config/code/env
  и `--force`. Это **инициализация**, не обученная реконструкция.
- `scene-worker`: отдельный Compose-процесс, файловая очередь, атомарные статусы,
  один worker на очередь, cancellation на progress boundaries, heartbeat.
  Завершённые результаты и очередь сохраняются при рестарте веба.
- `scene-runs`, `scene-recipe`: история подготовки и неизменяемые camera/exposure
  drafts. Draft ссылается на точный reconstruction run, а не его активный alias.
  Изменение исходников данных обнаруживается и в зависимом draft.
- Новый API `/api/scene-studio` и вкладка **Scene Studio** после Retarget.
  Во вкладке есть RGB/depth previews, 3D, camera frusta, добавление текущего вида
  в virtual camera rig, удаление камер, exposure, сохранение и восстановление
  draft. Выбранная запись сохраняется между перезагрузками страницы.
- Three.js обновлён r160 → r180 вместе с loaders/addons; Spark 2.4.0 поставляется
  локально. Лицензии и hashes источников в `static/js/vendor/`.
- Object-relative принимает общий `hocap_tag_1` без rig→calibration anchor и
  отвергает HO-Cap plan в другой системе координат. Добавлены явные
  `world_coordinate_frame` и `T_world_object`; `T_rig_object` оставлен как legacy
  alias, его frame определяется новым metadata.

## Границы этого этапа

Фон ещё содержит демонстратора и движущиеся предметы. Начальные Gaussian scale
и opacity фиксированы; RGB/depth training не выполнялся. Artifacts явно содержат
`human_removed=false`, `trained_gaussians=false`, `synthesis_ready=false`.
Camera recipes сохраняются как `draft`.

Не реализованы neural segmentation/restoration, depth-supervised обучение,
канонические visual object assets, robot composition, полноценный relighting,
массовый visual export и LeRobot image streams. Нет resume нейронного checkpoint
и общего GPU-budget с SAM. Эти части остаются следующими этапами плана;
проверка полного RGB-D → обученная сцена → robot render пока не закончена.

## Реальные проверки

HO-Cap: `data/datasets/hocap_named_plans_20261122/g10_2_190`, камеры
`105322251564` и `108222250342`, доступно 190 кадров. Сэмплировалось четыре кадра
на камеру, max width 320, stride 4, voxel 0.01 m, cap 40 000 points.

Результат рабочего queue run:

- job `eb63f76a8fab44aab551d8893bbe409f`, state `done`;
- reconstruction run `20261122T120751-0945e52ddc16`;
- 8 RGB-D observations, 14 940 seed points;
- средняя доля valid measured depth **0.8153401693**;
- named world frame `hocap_tag_1`, без normalization;
- исходные recordings не переписывались.

Это статистика входов и инициализации, не оценка качества/точности реконструкции.
Проверка на настоящем записанном локальном риге пока не проведена: среди
проверенных episode inputs не найден пригодный Kinect capture. Геометрические
и пропускные случаи дополнительно проверяются синтетическими RGB-D fixtures.

Browser smoke выполнялся отдельным Chrome через Playwright с программным
WebGL: Spark отобразил Gaussian initialization; добавлена virtual camera;
exposure/camera draft сохранён, восстановлен после reload. Viewer открыл HO-Cap
cloud/hand/object/robot и переключил кадр. Проверены также монтирование Extract и
Retarget, загрузка robot DAE meshes. Это функциональная проверка; FPS и качество
на аппаратном WebGL не измерялись. Предупреждения Collada Z-UP ожидаемы:
существующий scene3d отменяет loader rotation при размещении URDF visual.
Отдельный старый favicon 404 не относится к ресурсам новой вкладки.

Полный Docker pytest после изменения Python: **604 passed, 13 skipped**.
Проверены затронутые собственные JS через `node --check` и `git diff --check`.
Новые тесты покрывают units/resize, registration/z-buffer, missing depth,
coordinate transforms, API path guards, durable queue/cancel/worker restart,
cache/freshness, immutable camera revisions и HO-Cap object-relative.
Реальный `object-relative --plan ur10-robotiq_2f140` также завершился успешно.

## Следующая поставка

Автоматические human/dynamic masks и restoration → dense measured-depth GS
training → отдельный object asset → robot-plan composition. После этого можно
оценивать настоящее reconstruction качество и выпускать visual export.
