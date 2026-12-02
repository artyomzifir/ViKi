# Нейронная подготовка сцены и композиция сохранённого плана

Дата: 23 ноября 2026. Ветка: `4dgs`, рабочие изменения без отдельного коммита.
Продолжение [технической основы](2026-11-22-scene-studio-foundation.md) и
[плана реализации](2026-11-22-scene-preparation-implementation-plan.md).

## Что реализовано

Рабочая цепочка CLI/API/Scene Studio:

`recorded RGB-D → scene-prepare → scene-clean → scene-train → camera/plan recipe`.

- `viki/reconstruction/`: DeepLabV3 masks человека/bottle, temporal depth motion
  mask, восстановление реальными кадрами, LaMa для неизвестного RGB, обучение
  gsplat по RGB + measured depth + depth-derived normals, checkpoints/evaluation.
- `viki/synthesis/`: durable queue, отмена, reconciliation после рестарта, resume
  параметров/Adam/шага, фиксация конкретного плана в recipe и копии motion arrays.
- `ScenePlanMotion` в contracts: q, continuous gripper commands, timestamps в µs,
  сохранённые joint placements и visual descriptors. Повторного IK/FK нет.
- Scene Studio: маски/фон, trained Gaussian asset, validation render, метрики и
  PLY download; выбранный робот с захватом, slider/playback, просмотр через
  сохранённую камеру с полным K/pose, виртуальные камеры, EV, save/restore recipe.
- CLI: `scene-clean`, `scene-train`, `scene-recipe --plan`; API: `clean`, `train`,
  `plans`, `motion` под `/api/scene-studio`.
- CUDA image: torch 2.8.0 / torchvision 0.23.0 cu128, gsplat 1.5.3, CUDA nvcc 12.8,
  Python development headers. Обычный web/test image не загружает torch.

Человек определяется автоматически. Это baseline с ограниченной семантикой,
а не обещание удалить все foreground/предметы на любой сцене. Исходные RGB/depth
не перезаписываются. Результат LaMa используется только в неизвестном RGB с
весом 0.05; она не заменяет измеренные пиксели и не создаёт метрический depth.
Валидационные ссылки исключают generated RGB и temporal/completed depth.

## Геометрия и время

Recorded extrinsics определяют мир записи независимо от `cln.npz`. HO-Cap с
`hocap_world_frame=tag_1` читается до Extract/Prepare в `hocap_tag_1`; обычные
extrinsics остаются в `rig`. Legacy CLN label не переименовывает мир записи.

HO-Cap plan уже находится в том же tag world. Для реального рига plan в
`calibration_base` преобразуется в `rig` обратной сохранённой матрицей
`T_calibration_rig`, ровно один раз. Исходный frame и `T_scene_plan` сохраняются
в DTO/recipe/motion. Неизвестное соответствие миров отклоняется; произвольное
alignment не угадывается. Реальный риг здесь проверен синтетическими transforms,
но новый hardware recording в этом эксперименте не записывался.

Playback использует сохранённые timestamps, включая неравномерный шаг. Доступен
интервал demonstration; `q_approach` исключён, поскольку соответствующих visual
placements в текущем архиве нет. Робот не получает второй base transform.
Recipe фиксирует exact plan run, сохраняет `motion.npz` и `robot_visuals.json`.
Смена active plan не изменяет recipe; изменение upstream-файлов делает его stale.

## Реальный HO-Cap прогон

Источник: `data/datasets/hocap_named_plans_20261122/g10_2_190`, 190 исходных кадров,
камеры `105322251564` и `108222250342`, общая система `hocap_tag_1`.
Аппаратная конфигурация: RTX 5060 Ti 16 GiB, host 32 GiB; Compose ограничивает
контейнер 11 GiB RAM и 12 CPU, native threads worker = 1, CUDA build workers = 2.

Полный проход с рабочими параметрами:

| Стадия | run ID | Результат |
|---|---|---|
| prepare | `20261123T142630-fe5d8ccab276` | 24 кадра/камеру, 640×480, 48 observations, 84 992 исходных seed points |
| clean, LaMa | `20261123T142636-a80af53ba511` | 150 000 metric seed points после completion реальными наблюдениями |
| train | `20261123T142712-185663f84984` | 150 000 Gaussians, 1500 iterations, SH degree 1, depth weight 0.3, normal weight 0.02, seed 17 |

Подготовка закончилась примерно за 6 s, clean job — 34.46 s, train job — 29.29 s;
сохранённое training-only время — 28.02 s. Это один прогон этого bounded backend,
не оценка пропускной способности на произвольной записи. Веса и CUDA extension
в этом проходе уже находились в cache. `peak_cuda_allocated_bytes=149319168`
измеряет выделенные тензоры PyTorch, **не** общий расход VRAM процесса.

Доля исключённых person/object/motion пикселей: 15.72% / 18.85% по камерам.
Доля pixels с temporal measured-depth support: 74.24% / 82.98%.
Доля plate RGB, потребовавшая генерации: 8.28% / 2.73%. Это диагностические доли,
а не precision/recall удаления человека.

Отложенный frame 98 каждой камеры исключён **до** temporal completion, seed
construction и optimizer. Остальные 46 observations использованы для обучения.

| Камера | PSNR observed RGB, dB | RGB coverage | RMSE к measured depth, mm | Depth coverage |
|---|---:|---:|---:|---:|
| 105322251564 | 36.03 | 83.44% | 8.31 | 67.75% |
| 108222250342 | 35.47 | 78.15% | 6.91 | 66.27% |

Это masked temporal holdout **с тех же камер**, не novel-camera benchmark.
Ошибка depth относится к записанному sensor depth, а не абсолютной метрологии.
Она не оценивает неизвестные поверхности, маскированного человека, контакт
робота с предметом или физический успех плана. RGB/depth coverage приводятся
вместе с ошибками, чтобы не скрыть непроверенные области.

Артефакты под `intermediates/runs/scene_train/<run_id>/` содержат
`evaluation.json`, `gaussians.ply`, `model.npz`, `checkpoint.pt`, `scene.json`
и train/holdout previews. Requests/results сохранены также в локальном
`data/scene_full_probe_20261123.json`.

### Минимальный прогон и восстановление после сбоя

Первый baseline: 4 кадра/камеру, 320×240, 49 657 Gaussians. Telea clean:
`20261123T135730-789a36a00283`. Первый train
`20261123T135841-53e44be4c1da` сохранил checkpoint 0 и завершился ошибкой CUDA JIT
из-за отсутствия `Python.h`. Python headers добавлены в Dockerfile.scene;
история ошибки сохранена. Resume `20261123T140358-433220827098` завершил 300 шагов
с реальной CUDA компиляцией (141.55 s, включая JIT).

LaMa clean: `20261123T140621-84b08e9aa3b1`, веса 205 803 670 bytes. Train
`20261123T141518-75d0a0596ebd`: 1500 шагов за 12.77 s, holdout frame 126,
PSNR 33.09/28.92 dB, depth RMSE 8.51/14.77 mm. Другая длительность обучения и
исправленная RGB-only support policy не позволяют считать сравнение с первым
Telea run контролируемой ablation LaMa.

Отдельная проверка cancel/resume:

- Job `046faf72685b40dca9e51a5d1d5f68c2`, run
  `20261123T141601-3af960b898f9`: отмена после progress step 201; checkpoint 200
  сохранён, run interrupted, job cancelled.
- Job `3185157991884cb7a21c31d1d0c21e87`, новый run
  `20261123T141603-1f86b1c4b03b`: `resumed_from_step=200`,
  `optimizer_restored=true`, завершены 3000 шагов. Время продолжения 22.35 s.
- Исходный run/checkpoint не изменён. Точная побитовая идентичность независимому
  непрерывному CUDA запуску не проверялась.

## Проверки интерфейса и контрактов

Браузерный прогон на реальных assets проверяет UR10/Robotiq 2F-140 и
KUKA iiwa14/Robotiq 2F-85, загрузку DAE/OBJ/STL, frame 90, playback, capture,
сохранение и восстановление plan/cameras/EV после reload. Калиброванная камера
сохраняет точные K и pose; projection учитывает principal point, skew и pixel
centres. Переключение в Orbit возвращает свободную навигацию. Это preview с
нейтральным освещением, не финальный физически проверенный композитор.

Unit tests покрывают metric registration/resize, missing depth, split до
completion/seeding, сохранение measured RGB/depth, SH layout, GPU lease,
queue/restart, plane normals (дополнительно реальный CUDA gradient probe),
camera/pose validation, alignment и демонстрационное время, exact-plan isolation
и propagation stale. Полный pytest: **626 passed, 13 skipped**. `node --check`
затронутых JS и `git diff --check` проходят. Browser console errors и failed HTTP
requests в composition probe отсутствуют (кроме исключённого favicon запроса).
CLI `scene-recipe --plan ur10-robotiq_2f140` создал
`20261123T142901-4c7054a0b64d`; browser save/restore —
`20261123T142947-7c116020ec1c`. Локальные browser proofs:
`data/scene_robot_ur10_20261123.png`, `data/scene_robot_iiwa14_20261123.png`,
`data/scene_composition_studio_20261123.png`.

После пересоздания worker проверен автоматический CUDA architecture selection:
`compute_120` PTX + `sm_120`, настоящий gsplat forward/backward даёт конечный
gradient. Локальный результат: `data/scene_gpu_probe_20261123.json`.

## Что остаётся по исходному плану

Обученная сцена и robot preview — промежуточные результаты. Статические предметы
могут остаться в фоне; limited semantic classes и temporal depth masks не
заменяют canonical object assets. Скрытые области не получают метрическую
геометрию из LaMa RGB, независимое inpainting камер не гарантирует multiview
согласованность. На свободных ракурсах видны floaters/неполное покрытие. Fixed
Gaussian population не поддерживает densification.

Следующие необходимые шаги: отделить canonical objects и их tracks, собрать
robot/object motion с visibility/contact проверками, proxy/shadow geometry,
согласовать appearance/relighting, добавить recipe-driven batch renderer и
visual export комбинаций. `synthesis_ready=false` сохраняется. Пока нельзя
считать результат готовым датасетом с заменой человека на всём действии.
