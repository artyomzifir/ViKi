# Именованные планы и происхождение запусков

Дата: 22 ноября 2026. Ветка: `4dgs`, база `main/e60321a`.

Реализованы первые две задачи из архитектурного аудита: несколько расчётов
ретаргета на одну демонстрацию и общий файловый manifest запусков. Алгоритмы
восприятия и IK, координатные соглашения и ключи `PLAN_KEYS` не меняются.

## Идентичность демонстрации, плана и расчёта

- Episode — исходная человеческая демонстрация с общими RGB-D, REC и CLN.
- Имя плана (`plan_id`) — пользовательская группа расчётов, например
  `ur10-control`; без явного имени используется `<robot>-<gripper>`.
- `run_id` — уникальная попытка вычисления. Повторный расчёт того же имени
  сохраняет новый HDF5, предыдущие результаты остаются на месте.

```text
episode/
  meta.json
  status.json                          общие стадии
  plans.json                           имена → история run_id; выбранный run_id
  raw/  rec.npz  cln.npz
  intermediates/
    runs/
      _code/<code_sha256>.tar.gz         снимок использованных Python-исходников
      extract/<run_id>/manifest.json
      prepare/<run_id>/manifest.json
      segment/<run_id>/manifest.json
      segment_lift/<run_id>/manifest.json
      object_model/<run_id>/manifest.json
      retarget/<run_id>/
        manifest.json
        status.json                    retarget и связанные sidecar-стадии
        plan.h5
        replay.h5                      optional, только для этого плана
        object_relative.npz            optional, только для этого плана
      replay/<run_id>/manifest.json
      object_relative/<run_id>/manifest.json
      export/<run_id>/manifest.json
  plan.h5                              относительная ссылка на выбранный план
  replay.h5                            ссылка на его dry-run, иногда dangling
  intermediates/object_relative.npz     ссылка на его relative sidecar
```

`viki.retarget.plan_episode(ep, selector)` возвращает scoped `Episode`: общий
`root` сохраняется, а пути плана и sidecars указывают на конкретный расчёт.
Потребитель сохраняет этот view на всё время операции, поэтому смена активного
плана другим процессом не подменяет вход посередине экспорта.

`register_plan` публикует только законченный расчёт; ошибка IK сохраняется
в manifest попытки и не заменяет выбранный план. Реестр и stage status пишутся
атомарно; read/modify/write защищён файловыми lock от CLI и веб-потоков.
Это не транзакция всей файловой системы при отключении питания и не блокировка
стороннего ручного редактирования артефактов.

## Manifest `viki_run_v1`

Общий механизм расположен в `viki/runs.py`, файловые статусы — в
`viki/episode.py`, работа с именами планов — в `viki/retarget/plans.py`.

Manifest содержит:

- `schema`, `source_episode`, `stage`, `run_id`, время начала/окончания;
- состояние `running`, `done`, `error` или `interrupted`;
- конфигурацию запроса и применённые defaults/profile; у retarget сохраняется
  полностью разрешённый `RetargetConfig`, у prepare — также фактические настройки;
- `inputs`/`outputs`: путь, тип, SHA-256, размер файла или число файлов каталога;
- `dependencies`: upstream stage/run ID и хеш родительского manifest;
- `code`: SHA-256 Python-кода ViKi, Git commit и dirty state, когда Git доступен;
- `source_archive`: сохранённые исходники, включая незакоммиченные изменения;
- версии Python/вычислительных пакетов, platform и лимиты native threads;
- метрики ретаргета; сообщения ошибок для неуспешных попыток.

Backend загрузки добавляет хеши фактически загруженных весов и resolved options.
Ретаргет добавляет использованные URDF и mesh-файлы; SAM checkpoint является
явным входом. Чтение фоновой depth-пластины регистрирует использованные файлы
пресета. Git в штатном Compose доступен через read-only bind mount; в других
окружениях отсутствующий Git отмечается `null`, SHA-256 и снимок кода сохраняются.

Для метаданных, влияющих на геометрию, применяется `json_fields`: смена task
label не должна инвалидировать IK, а смена source/frame/camera convention —
должна. Отсутствие optional входа фиксируется как `missing`: появившаяся позднее
калибровка делает прежнюю цепочку устаревшей.

Список source RGB-D исключает производные `observations.npz`,
`observations_meta.json`, `joints3d.npz` и `joints3d_summary.json`. Они имеют
собственные связи потребления; иначе prepare инвалидировал бы породивший его
extract записью summary в `raw/`. При известном extract prepare также проверяет,
что используемые observations действительно входят в outputs этого extract.

## Свежесть и повторное использование

`freshness(ep, stage, run_id)` проверяет сохранённый fingerprint, хеши входов,
выходов и исходников, затем рекурсивно upstream manifests. Результат проверки
`current` или `stale` с причинами; завершённый исторический manifest при этом
не переписывается. Изменение входов во время расчёта не даёт завершить его как
`done`.

`viki run` пропускает стадию только при совпадении входов, запрошенных настроек,
кода и окружения. Для retarget проверяется именно запрошенное имя/embodiment;
совпадение выбранного UR10-плана не пропустит запрос UR5. При reuse нужный
сохранённый план становится выбранным. `--force` создаёт новый расчёт.

Смена реализации сама по себе не обесценивает исторический результат: экспорт
может использовать старый расчёт с сохранённым происхождением и неизменными
входами/выходами. Обновление весов, геометрии или CLN обнаруживается по содержимому.

UI показывает stale-планы для диагностики. Экспорт, dry-run и построение новых
relative tracks отвергают известный stale-план. Legacy без manifest обозначается
`unknown`, а не `current`; чтение и экспорт остаются доступными с этой пометкой.

Scene обычно пересчитывает legacy без matching manifest. Для намеренного
принятия старых SAM/object artifacts существует явный Python-параметр
`ScenePerceptionOpts(adopt_legacy=True)`; он сохраняет неизвестное происхождение.

## CLI и веб

```bash
docker compose run --rm cli retarget <episode> --robot ur10 --no-object-grasp --plan ur10-control
docker compose run --rm cli retarget <episode> --robot ur5 --no-object-grasp --plan ur5-control
docker compose run --rm cli plans <episode>
docker compose run --rm cli plans <episode> --select ur10-control
docker compose run --rm cli runs <episode>
docker compose run --rm cli replay <episode> --plan ur10-control
docker compose run --rm cli object-relative <episode> --plan ur10-control
docker compose run --rm cli export <episode> --plan ur5-control --out data/exports/ur5
```

Вместо имени можно передать конкретный `run_id`. В Retarget доступны имя нового
плана и выбор сохранённого; Viewer просматривает историю без смены общего
выбора; Export имеет override имени/расчёта. API описан в `viki/server/README.md`.

Trajectory bundle v5 сохраняет прежние массивы, добавляет `plan_run_id`,
`export_run_id`, состояния provenance и копии upstream manifests/исходников в
`provenance/`. Optional sidecars берутся только от выбранного плана. Причины
отказа входят в `skipped`; при отказе всех эпизодов ошибка перечисляет причины.
LeRobot остаётся частичным; один dataset требует одного embodiment.

## Совместимость и границы

Первый именованный ретаргет сохраняет прежние root plan/replay/relative под
именем `legacy`. Последующее переключение не смешивает их с новым роботом.
REC, CLN, masks и object models пока сохраняют прежние рабочие пути; manifest
хранит историю происхождения, но не архивирует каждую версию этих больших данных.
Если файл заменён, старый расчёт становится stale; для повторения нужны прежние
входы. Веса/URDF/meshes также не копируются в экспорт — их надо сохранять отдельно.

Это основание для учёта вычислений, а не новый scheduler. Очередь веба остаётся
в памяти, queued jobs не получают durable manifest до начала стадии, resume
обучения не реализован. KeyboardInterrupt/SystemExit отмечаются `interrupted`;
после SIGKILL/падения хоста может остаться `running`, требующий сверки с процессом.

Проверки provenance доказывают соответствие файлов записанным входам и
настройкам. Они не доказывают точность восприятия, физический успех манипуляции
или пользу сгенерированных данных для обучения policy.

## Проверка

- `docker compose run --rm test`: 589 passed, 13 skipped.
- `docker compose run --rm test tests/unit_tests/retarget/test_retarget_episode.py --runslow -q`:
  2 passed; настоящий IK с проверкой URDF/mesh provenance и сохранённого кода.
- `node --check` для изменённых Retarget, Viewer и Export модулей; `git diff --check`.
- CLI parsing, новые OpenAPI routes и Git metadata проверены в Compose:
  commit `e60321a7`, dirty state корректно отражает рабочие изменения.

Сценарии включают два embodiment и повторный расчёт, сохранение выбранного
плана при ошибке, перенос legacy, разделение sidecars, смену настроек и входов,
изменение источников во время работы, explicit plan export и parallel status
updates. Live RGB-D, SAM/CUDA inference и визуальная проверка браузера сюда
не входят.
