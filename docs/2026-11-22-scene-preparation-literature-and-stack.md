# Подготовка фотореалистичной сцены после retarget: статьи, готовый код и стек ViKi

Дата проверки: **22 ноября 2026**. Исследование для ветки `4dgs`.

## Вывод и решение

Для поставленной задачи уже существуют близкие опубликованные методы и открытые реализации. Собственный neural renderer с нуля не нужен. Для ViKi рекомендую **статичный Gaussian-фон + отдельные rigid-объекты + mesh-робот и захват**, управляемые готовыми планами. Отдельно сохраняются камеры, параметры изображения и варианты освещения. Полностью нейронная динамическая 4DGS-сцена для первого варианта не требуется.

Ближайшая по постановке статья — **RoboPaint**; наиболее полезный готовый конвейер переноса человеческого движения и генерации данных — **Real2Render2Real**. **Re3Sim** даёт готовый пример гибридной сцены. Свежий **SimFoundry** особенно интересен как конструктор assets и редактор, но его выпущенный код пока не закрывает всю генерацию роботических данных. Подробные источники и ограничения приведены ниже.

Предлагаемое разделение работы:

- Реконструкция: **Nerfstudio/Splatfacto + gsplat**, сравнение с **DN-Splatter** для использования измеренного depth.
- Первый браузерный редактор внутри ViKi: **Spark + Three.js**, с отдельным решением совместимости версий.
- Offline-рендер и вариации света: отдельный backend **Isaac Sim/Replicator**, после проверки совместимого импорта Gaussian-assets через **3DGRUT**. Резервный путь для первого полноценного PBR-рендера — textured meshes по схеме Real2Render2Real.
- **PlayCanvas/SuperSplat** — сильная альтернатива для отдельной студии, особенно если быстро нужны редактирование splats и приближённое переосвещение в браузере.

Это инженерная рекомендация по результатам изучения источников, **не результат запуска этих систем на данных ViKi**. Проверялись статьи, документация, README, состав доступных компонентов, отдельные исходники и лицензии. Скорость, качество и совместимость на нашем стенде ещё предстоит измерить.

## 1. Что уже есть в ViKi

Основание: [аудит архитектуры](2026-11-20-architecture-and-3dgs-audit.md), [аудит вычислений](2026-11-20-compute-and-parallelism-audit.md), [именованные планы и provenance](2026-11-22-named-plans-and-run-provenance.md), текущие `viki/retarget/run.py`, `viki/server/static/js/scene3d.js` и vendored Three.js.

| Уже есть | Как использовать | Чего не хватает |
|---|---|---|
| Записанные RGB, depth, timestamps и калибровка | Вход реконструкции | Единого публичного reader с зарегистрированными RGB-D и validity |
| SAM-маски, геометрические object models и SE(3)-tracks | Разделение фона и предметов, движение assets | Устойчивых масок всего человека, визуальных textured/Gaussian-assets |
| Именованные планы, состояния робота, FK, `robot_visuals_json` и placements | Анимация конкретного робота и захвата без повторного IK | Подготовленных материалов, физически согласованной композиции |
| Three.js Viewer | Предпросмотр и управление сценой | Gaussian-renderer, камеры записи, свет, сохранённый scene recipe |
| Run manifests | Связи исходных данных и результатов | Схем для reconstruction/synthesis и долгоживущего GPU-worker |

`cloud/` обычно уже вычитает фон и прореживает точки. Это viewer artifact; строить по нему полноценную фотореалистичную комнату вместо исходных изображений нельзя. Существующий background plate содержит depth, но не набор RGB пустой сцены. `object_models.npz` также не равен готовой текстурированной модели.

В интерфейсе подготовка сцены логично следует за Retarget. В графе вычислений фон можно восстанавливать параллельно retarget и переиспользовать для нескольких планов и эпизодов.

## 2. Ближайшие статьи и доступность реализаций

«Код есть» означает доступную авторскую реализацию соответствующих частей. Это не означает проверенную установку или готовый адаптер ViKi.

| Работа | Что делает и почему релевантна | Что доступно / граница применимости |
|---|---|---|
| **RoboPaint, 2026** | Multiview human capture → retarget → Gaussian-фон с mesh-роботом и объектами → новые виды | Самый близкий общий замысел. Использует инструментированные перчатки, tactile и wrist markers; это отличается от камерного входа ViKi. [Статья](https://arxiv.org/abs/2602.05325), [связанный processing toolkit](https://github.com/px-DataCollection/px_omnisharing_dataprocess_kit). Полный renderer статьи в этом toolkit не подтверждён; присутствие processing-кода не доказывает его выпуск |
| **Real2Render2Real, CoRL 2025** | Scan объектов + человеческое видео → восстановление движения → роботические траектории → synthetic data | Выпущены extraction, assets, datagen и инфраструктура обучения. Финальный путь использует GS-to-mesh и IsaacLab с отключённой динамикой. Для нас полезно переиспользовать datagen, подставляя наши планы и object tracks. [Репозиторий](https://github.com/uynitsuj/real2render2real), [публикация](https://proceedings.mlr.press/v305/yu25a.html) |
| **Re3Sim, preprint 2025 / ICRA 2026** | Фотореалистичный 3DGS-фон + интерактивные mesh-assets и робот в симуляторе | Есть реконструкция, окружения, ресурсы и Docker-инструкции. Полезный образец гибридной сцены и alignment; не human-motion pipeline. README объявляет CC BY-NC 4.0. [Код](https://github.com/InternRobotics/Re3Sim), [статья](https://arxiv.org/abs/2502.08645) |
| **RoboSplat, RSS 2025** | Дополняет роботическую демонстрацию изменениями object pose/type, вида, внешности, света и embodiment | Есть код augmentation и готовые Gaussian-assets; preprocessing вынесен отдельно. Начинается с роботической демонстрации, не решает весь импорт человеческой RGB-D-записи. [Код](https://github.com/InternRobotics/RoboSplat), [статья](https://arxiv.org/abs/2504.13175) |
| **SplatSim, ICRA 2025** | Сочетает Gaussian-внешность с состояниями симулятора для synthetic observations | Есть код и assets; текущая реализация опирается на PyBullet. Gaussian-модель нового робота требует отдельного сканирования и разделения по links. URDF сам по себе не создаёт его фотореалистичную Gaussian-внешность. [Код](https://github.com/qureshinomaan/SplatSim), [статья](https://arxiv.org/abs/2409.10161) |
| **SimFoundry, 2026** | Автоматическое создание mesh-assets, сборка сцены, digital cousins, USD/OmniGibson, редакторы | Выпущен модульный real-to-sim pipeline. Есть browser layout editor. README прямо отделяет ещё не выпущенную datagen/training-часть. Зависимости включают gated models и Gemini; это более тяжёлый путь, чем адаптер измеренного RGB-D. [Код](https://github.com/NVlabs/SimFoundry), [статья](https://arxiv.org/abs/2606.28276) |
| **RoboSimGS, 2025** | Gaussian-внешность + mesh/physics, объектные assets и генерация данных | Есть авторский код на Genesis/LeRobot и pre-aligned пример. Документация установки неполная, camera-pose alignment отмечен невыпущенным. Полезный второй гибридный baseline. [Код](https://github.com/Maxwell-Zhao/RoboSimGS), [статья](https://arxiv.org/abs/2510.10637) |
| **Tool-as-Interface, CoRL 2025** | Два RGB-вида, реконструкция и GS novel-view synthesis для обучения по человеческому использованию инструмента | Есть код. Общий инструмент служит action/interface representation; задача отличается от вставки произвольного робота с захватом. Существенный precedent для low-camera-count acquisition. [Код](https://github.com/Tool-as-Interface/Tool_as_Interface), [статья](https://tool-as-interface.github.io/tool_as_interface.pdf) |
| **LEGS, 2026** | Mesh foreground + Gaussian-background, procedural motion, отдельная калибровка цвета | Полезно разделение motion/appearance. На проверенной project page код помечен Coming Soon, хотя abstract обещает code/videos. Не считать проверенной готовой библиотекой. [Статья](https://arxiv.org/abs/2606.01458), [страница](https://legsvla.github.io/) |
| **GaussianFactory, 2026** | Scan → editable Gaussian-scene/assets → планирование демонстраций и policy evaluation | Близко по фабрике данных, но источник движения — planning. Проверенного публичного авторского репозитория при поиске не найдено. [Статья](https://arxiv.org/abs/2609.21112) |

**Практический порядок изучения кода:** Real2Render2Real → Re3Sim → SimFoundry auto-background/editor → RoboSplat. Остальные нужны для сравнений и отдельных компонентов, а не как обязательные зависимости.

## 3. Какое представление сцены нам нужно

```mermaid
flowchart LR
    R[RGB-D + calibration + masks] --> B[Static background GS + proxy mesh]
    R --> O[Canonical object assets]
    T[Object tracks] --> C[Scene recipe]
    B --> C
    O --> C
    P[Named robot plans + gripper] --> C
    V[Virtual camera rigs] --> C
    L[Light + materials + camera appearance] --> C
    C --> Q[Validation + preview]
    Q --> S[Synthesis: selected combinations]
    S --> E[Export: frames + states + actions + manifest]
```

Для неподвижного фона используется одна 3DGS-модель. Для каждого движущегося жёсткого предмета — отдельный canonical asset и `T_world_object(t)`. Робот и захват — link meshes, материалы и transforms из выбранного плана. Proxy mesh фона нужен для перекрытий, тени и геометрических проверок; его точность оценивается отдельно от качества RGB.

Это уже временная трёхмерная сцена. Учить общий neural deformation field только ради названия «4D» не требуется. [4DGaussians](https://github.com/hustvl/4DGaussians) моделирует временные деформации, но само по себе не даёт удаление человека, разделение управляемых assets и корректное переосвещение. Такой backend разумно оставить для ткани, деформируемых предметов и других случаев, где rigid-аппроксимация действительно не работает.

## 4. Реконструкция: готовые технологии и выбор

| Компонент | Роль в ViKi | Что потребуется адаптировать |
|---|---|---|
| [gsplat](https://github.com/nerfstudio-project/gsplat) | CUDA rasterizer, обучение, RGB/depth/alpha; базовый технический слой | Data adapter, metric coordinates, masks и depth-loss. Сам по себе не является scene-preparation приложением |
| [Nerfstudio Splatfacto](https://docs.nerf.studio/nerfology/methods/splat.html) | Готовые trainer, viewer, checkpoint/evaluation/export; baseline | Экспорт известных камер и masks, явный контроль world normalization. Из коробки не следует обещать dense Kinect depth supervision |
| [DN-Splatter / AGS-Mesh](https://github.com/maturk/dn-splatter) | Depth/normal priors, RGB-D reconstruction и извлечение mesh | Подключение наших зарегистрированных измерений; фиксация совместимых версий Nerfstudio/gsplat. Нормали из depth и predicted normals — разные условия эксперимента |
| [SuGaR](https://github.com/Anttwo/SuGaR) | Surface-aligned GS и переход к textured mesh; использован в R2R2R | Проверка потери деталей, contact geometry и текстур. Текстура из исходного света не равна intrinsic albedo |
| [3DGRUT](https://github.com/nv-tlabs/3dgrut) | 3DGUT/3DGRT и мост Gaussian-assets → USD/Omniverse | Формат/schema и renderer должны быть совместимы; произвольный USD-import не гарантирует показ splats |

У [Nerfstudio есть формальные camera/data conventions](https://docs.nerf.studio/quickstart/data_conventions.html). Передавать известную калибровку предпочтительнее, чем заново оценивать её COLMAP и терять метрический масштаб. OpenCV/OpenGL conventions нужно переводить явно; после crop/resize обновлять intrinsics.

В [gsplat rasterization API](https://docs.gsplat.studio/main/apis/rasterization.html) есть accumulated и expected depth. Expected depth — усреднение по Gaussian contributions, поэтому его нельзя без проверки использовать как точный mesh z-buffer на границах робота и стола. Depth loss также должен быть включён и получать корректный тип данных; наличие depth-файлов на диске этого не обеспечивает.

Отдельная полезная находка — [SimFoundry auto-background](https://github.com/NVlabs/SimFoundry/blob/main/scripts/pipeline/A_reconstruction/stages/auto_bg_reconstruction/README.md). Хотя верхний README ещё содержит Coming Soon для automatic background, в дереве уже документирована optional-цепочка: foreground masks → два VOID-pass → depth/seed cloud → depth-supervised Splatfacto → alignment → загрузка сцены. Это рабочая архитектурная заготовка для изучения. Она опирается на generative inpainting и estimated depth; в ViKi измеренный RGB-D должен оставаться отдельным источником с известной точностью. Документация требует специального depth-loss patch и закреплённых окружений.

**Решение для первого сравнения:** один и тот же dataset adapter, Splatfacto baseline и DN-Splatter с depth. Не подключать одновременно все перечисленные trainers. Если переход в Isaac через USD окажется сложнее ожидаемого, сделать mesh-ветвь по R2R2R и сравнить её с native Gaussian-рендером.

## 5. Удаление человека и заполнение невидимых областей

Удаление человека начинается **до обучения статичного фона**. Исключаются тело, руки, переносимые предметы, а по возможности и изменяемые ими тени/отражения. Предметы восстанавливаются отдельно в canonical coordinates. Простое обучение на полном видео создаст ghosts и запечёт демонстратора в фон.

Приоритет восстановления фона:

1. Пустая RGB-D-сцена и дополнительный обзор до/после действия.
2. Реальные наблюдения той же поверхности другими камерами или в другие моменты.
3. Пропуск неизвестных областей и ограничение виртуальных камер.
4. Генеративное достраивание с явной маркировкой synthesized support.

Поверхность, не видимую ни в одном исходном кадре, нельзя считать измеренно восстановленной. Для неё возможна правдоподобная гипотеза, но нет исходного visual ground truth. Это особенно существенно при двух фиксированных камерах: увеличение длины видео не создаёт новых направлений обзора статичного фона.

Готовые методы:

- [Gaussian Grouping](https://github.com/lkeab/gaussian-grouping) даёт 3D identity-based editing. [Авторская removal/inpainting-инструкция](https://github.com/lkeab/gaussian-grouping/blob/main/docs/edit_removal_inpaint.md) использует удаление Gaussian IDs, 2D inpainting и последующее дообучение. Это кандидат для исправления assets, а не замена маскам на входе.
- [ProPainter](https://github.com/sczhou/ProPainter) — temporal video inpainting по маскам. Независимая обработка нескольких камер сама по себе не гарантирует одинаковую 3D-поверхность между видами.
- [Netflix VOID](https://github.com/Netflix/void-model) удаляет также эффекты и физические взаимодействия удаляемого объекта. Это полезно для чистого фона, но опасно применять ко всему действию: модель способна изменить траекторию удерживаемого предмета. Для ViKi object tracks нужно сохранять отдельно. README быстрого старта указывает GPU с 40+ GB VRAM; пригодность облегчённых режимов на нашей карте надо проверять, а не предполагать.

Для локального стенда самая выгодная доработка протокола записи — добавить RGB empty-scene scan и обеспечить обзор будущей зоны робота. Генеративный completion оставить отдельным режимом с mask/provenance и проверкой согласованности видов.

## 6. Как вставлять робота и сохранять смысл действия

Использовать уже рассчитанные robot joint states и gripper configuration, а не рисовать произвольную модель в положении target TCP. Внешность робота должна соответствовать именно экспортируемым `q(t)`, монтажу захвата, его mimic joints и base transform. Нужны visual meshes с материалами; collision meshes часто недостаточно детальны для изображения.

Для каждого кадра должны совпадать часы плана, object tracks и камеры. Для wrist camera хранится фиксированная `T_link_camera`, поза вычисляется из FK выбранного робота. Замена робота может менять допустимые камеры и движение предмета: одна исходная SE(3)-траектория не автоматически совместима со всеми embodiments.

Необходимо проверить:

- Робот находится перед/за столом и предметом с правильным порядком перекрытий.
- Палец действительно доходит до поверхности предмета; закрытие соответствует модели захвата.
- Предмет при переносе согласован с grasp/contact events, без видимого скольжения и телепортаций.
- Нет недопустимого пересечения с фоном, самопересечения и выхода за joint limits.
- Визуальные тени и отражения демонстратора заменены согласованными эффектами робота там, где это поддержано backend.

Кинематическая анимация с отключённой динамикой подходит для первого dataset generator; R2R2R даёт опубликованный precedent. Она не доказывает успешный физический захват. Проверку collision/contact и визуальное качество следует хранить отдельными результатами; не превращать красивый render в метку физического успеха.

## 7. Свет, цвет и правдоподобие

Нужны три явно разных режима:

| Режим | Что меняется | Что можно утверждать |
|---|---|---|
| **Calibration** | Exposure, white balance, tone mapping, цветовое согласование meshes/GS и камер | Подгонка к измеренной съёмке; параметры и калибровочные кадры сохраняются |
| **Appearance augmentation** | Exposure/цвет, ограниченный noise/blur, материалы робота и объектов | Известное преобразование наблюдений; не моделирование другого физического источника света |
| **Relighting** | Направление/размер источников, HDRI, тени, отражения, BRDF | Требует геометрии и материалов, либо inverse-rendering-модели и отдельной оценки |

Обычный 3DGS кодирует radiance исходной сцены с уже присутствующим освещением. PBR-свет на вставленном роботе не переосвещает автоматически Gaussian-фон. Простое изменение яркости может дать двойные тени и несовместимые блики.

В [PlayCanvas уже есть proxy-based splat relighting](https://developer.playcanvas.com/user-manual/gaussian-splatting/building/relighting/): освещённый proxy mesh модулирует splats в экранном пространстве. Это привлекательный готовый preview/augmentation-инструмент. Его качество зависит от proxy geometry; это не восстановление исходных intrinsic materials. [Тени для splats](https://developer.playcanvas.com/user-manual/gaussian-splatting/building/shadows/) также различают casting и receiving; нужны shadow-catching/proxy-поверхности.

Для исследовательской ветки подходят [GS-IR, CVPR 2024](https://github.com/lzhnb/GS-IR) и [Relightable 3D Gaussian, ECCV 2024](https://github.com/NJU-3DV/Relightable3DGaussian): inverse rendering и явное описание освещения/материалов. Это отдельные сложные pipelines, а не готовый switch стандартного Splatfacto. Из двух неподвижных камер при одном свете качественное разделение BRDF/illumination заранее не гарантировано.

Для первой версии: согласованный исходный свет, материал робота, contact shadows через proxy и ограниченные параметры appearance. Полноценный relighting добавлять после сопоставления с реальными кадрами при изменённом освещении.

## 8. Готовые библиотеки для браузера и batch rendering

| Технология | Что можно взять | Ограничения и решение для ViKi |
|---|---|---|
| [Spark](https://github.com/sparkjsdev/spark), [docs](https://sparkjs.dev/docs/overview/) | Gaussian-renderer для Three.js/WebGL2, несколько splat-assets, transforms, mesh composition, LOD | Лучшее соответствие существующему frontend. На дату проверки package 2.4.0 требует `three >= 0.180.0`; в ViKi vendored r160. Нужны обновление с регрессией Viewer либо изолированная страница/iframe с собственным importmap |
| [PlayCanvas Engine](https://github.com/playcanvas/engine) | Полноценный web engine: meshes, GS, материалы, камеры, lights и готовый proxy-relighting | Хороший отдельный Scene Studio; интеграция означает ещё один engine, если не мигрировать Viewer |
| [SuperSplat](https://github.com/playcanvas/supersplat), [manual](https://developer.playcanvas.com/user-manual/supersplat/) | Готовый browser editor для очистки, трансформаций, цвета и camera paths | Использовать для authoring assets. Robot-plan timeline, проверки и экспорт ViKi всё равно потребуют адаптации |
| [splat-transform](https://github.com/playcanvas/splat-transform) | CLI для воспроизводимых конвертаций/подготовки Gaussian-assets | Сохранять полный canonical asset; сжатый web preview не должен заменять его |
| [Viser](https://github.com/viser-project/viser) | Python-to-browser GUI, gizmos, URDF, meshes, splats и камеры | Удобен для исследовательского стенда/alignment; не замена полноценному PBR renderer |
| [Isaac Sim Replicator](https://docs.isaacsim.omniverse.nvidia.com/latest/replicator_tutorials/tutorial_replicator_scene_based_sdg.html) | Offline synthetic data, cameras, writers, segmentation; [randomizers](https://docs.isaacsim.omniverse.nvidia.com/latest/replicator_tutorials/tutorial_replicator_isaac_randomizers.html) для света, материалов и poses | Основной кандидат batch backend; отдельный тяжёлый образ и адаптер плана. Поддержку GS, depth и labels проверять на выбранном renderer/schema |
| [BlenderProc](https://github.com/DLR-RM/BlenderProc) | Photorealistic mesh rendering, RGB/depth/normals/segmentation, camera/material/light sampling | Хороший независимый mesh baseline и fallback; не готовый native Gaussian renderer |

Предсобранный Spark ES module можно поставлять локально с закреплённой версией, сохранив no-build frontend приложения. Его собственная сборка и зависимости не означают обязательный npm build у пользователя ViKi.

В [3DGRUT export docs](https://github.com/nv-tlabs/3dgrut/blob/main/threedgrut/export/README.md) уже описаны standard USD `ParticleField3DGaussianSplat`, NuRec, PLY conversion и добавление meshes. Документация указывает поддержку обоих USD-вариантов в Isaac Sim 6.0, будущее замещение NuRec и beta-статус workflows. Для ранних Isaac Sim нужен совместимый путь. Необходимо сохранять/отключать normalization transforms и проверять color-space metadata. Сам факт экспорта `.usd` не гарантирует корректные тени, глубину и semantic labels для splats.

У SimFoundry [есть два редактора](https://github.com/NVlabs/SimFoundry/blob/main/docs/INSTRUCTIONS_SCENE_EDITOR.md): browser layout/camera editor без симулятора и OmniGibson editor для physics/lighting/high-fidelity inspection. Это готовый пример организации процесса; перенос всего его приложения в ViKi не обязателен.

**Preview и export-renderer должны иметь один scene recipe.** Браузер обеспечивает интерактивность, batch backend — воспроизводимые кадры и annotations. Совпадение камер, масштабов, poses, цвета и перекрытий проверяется явно; pixel-perfect равенство разных renderers заранее не предполагается.

## 9. Что именно готовить до экспорта

Предлагаемый scene recipe — версионированный manifest, а не состояние открытой вкладки:

| Секция | Содержимое |
|---|---|
| Inputs | Episode IDs, reconstruction/object-model run IDs, input hashes, source/observed/generated masks |
| World | Метрические units, axes, named frames, transforms к calibration/world, backend normalization и обратное преобразование |
| Assets | Фон GS, proxy/collision mesh, canonical object assets, robot/gripper assets и материалы, hashes/лицензии |
| Motion | Plan ID/run ID, `q(t)`, gripper states, object tracks, timestamps, contact events, valid intervals |
| Cameras | Camera rig ID, intrinsics, distortion/rectification policy, resolution, near/far, poses или attachment к link |
| Appearance | Освещение/HDRI, материалы, exposure/WB/tone mapping, допустимые диапазоны и seed policy |
| Validation | Coverage, geometry/contact checks, accepted combinations, previews, backend/version, reasons for rejection |
| Outputs | Requested modalities, action convention, FPS, codec/bit depth, render cache keys и manifest |

Случайные параметры света и цвета по умолчанию выбираются **на последовательность**, чтобы не создавать мерцание. Покадровая динамика допустима только как явно заданная модель. Для цифровой камеры отдельно фиксируются z-depth и ray-distance, invalid depth, цветовое пространство и обработка alpha.

Камеры можно ставить вручную gizmo, выбирать пресетом либо генерировать в ограниченной области; дополнительно полезны wrist cameras. Каждой камере нужен preview, coverage/support estimate и проверка, что действие/захват достаточно видны. Отдалённая novel view не должна автоматически считаться достоверной только потому, что renderer выдал изображение.

Публикуемый recipe должен ссылаться на конкретные immutable версии assets и plans. Обновление object model не меняет тихо уже подготовленную сцену, а делает зависимый recipe устаревшим до повторной проверки.

## 10. «Формула перемножения» и граница экспорта

Для одного исходного эпизода при полной совместимости:

`N_requested = N_plans × N_camera_rigs × N_appearance_presets × N_seeds`.

В общем случае считаются только разрешённые сочетания для каждого эпизода/плана. Успешный выход — сумма индикаторов прошедшей валидации, а не обещание, что весь декартов продукт всегда пригоден.

Если один sample содержит синхронно три камеры, это **одна multiview-последовательность** с тремя image streams. Если каждая камера экспортируется отдельным single-view эпизодом, получаются три последовательности с общей исходной демонстрацией. Нужно показывать обе величины: число исходных движений и число observation variants. Split train/test выполняется по исходному эпизоду/сцене, иначе re-renders дадут утечку.

Экспорт выбирает episode/plan, camera rigs, presets, seeds, формат и допустимые интервалы. Он не должен заново обучать реконструкцию или исправлять retarget. Рендер может выполняться по этому выбору с кешем: заранее готовятся assets, рецепты и validation/previews, а не обязательно все тяжёлые видеокомбинации. Стабильный cache key включает hashes всех inputs, recipe, renderer и seed.

Изображение и labels берутся из одного состояния сцены. Определение action (`q_next`, delta joint, TCP command и т. п.) фиксируется в схеме; FK achieved pose и исходная human trajectory не подменяют robot action. Неподдержанные depth/segmentation-модальности должны отклоняться, а не заполняться фиктивными данными.

## 11. Где это размещать в архитектуре ViKi

Предлагаемая структура продолжает аудит 20 ноября:

- `viki/reconstruction/`: recorded RGB-D adapter, background/object reconstruction backends, assets, evaluation. Публичные операции подготовки и загрузки artifacts.
- `viki/synthesis/`: scene recipes, композиция плана/объектов, camera rigs, appearance, validation и batch-render adapters.
- `viki/contracts.py`: только общие DTO и Protocols, без torch/renderer imports.
- `viki/server/static/js/`: отдельная панель Scene Studio; выбор assets/plans, timeline, камеры, light/appearance, previews и сохранение recipe.
- `viki/server/`: тонкие routes → deps → worker/stage clients. FastAPI не обучает GS и не хранит единственную копию состояния job.
- `viki/export/`: выбор совместимых комбинаций, запуск/проверка synthesis cache через публичный API, упаковка кадров, states/actions и manifest.

`viki/render/` сохраняет существующую роль лёгких pixel helpers. Команда `viki scene` уже обозначает perception/SAM/object pipeline, её нельзя незаметно переопределить как scene editor. Имена новых CLI-команд определить при реализации.

Образы reconstruction и high-quality render отделить от основного web-образа и SAM. Сохранять checkpoints, версии окружения, manifests и logs; после рестарта отличать interrupted от done. GPU-задачам нужен общий ресурсный бюджет. Дополнительный FIFO lane без такого бюджета может запустить обучение GS одновременно с SAM и исчерпать память.

## 12. Лицензии и эксплуатационная готовность

Это снимок объявленных условий проверенных исходников. Перед включением конкретного backend фиксируются его commit, dependency tree, weights, данные и assets; лицензия корневого repo не распространяется автоматически на них.

| Компонент | Проверенный сигнал |
|---|---|
| Spark, PlayCanvas Engine, SuperSplat, splat-transform | MIT в основных репозиториях |
| gsplat, Nerfstudio, DN-Splatter, Viser, 3DGRUT | Apache-2.0 в основных репозиториях |
| Real2Render2Real | MIT корня; SuGaR/другие submodules имеют собственные условия |
| SimFoundry | Apache-2.0 собственного кода; отдельно [third-party licenses](https://github.com/NVlabs/SimFoundry/blob/main/THIRD_PARTY_LICENSES.md), модели/сервисы могут быть ограничены |
| Re3Sim | README объявляет CC BY-NC 4.0 |
| RoboSplat, Gaussian Grouping, 4DGaussians | Разрешительная лицензия основного кода не отменяет условий Graphdeco rasterizer/submodules |
| SuGaR, исходный Graphdeco GS и ряд производных | Есть исследовательские/noncommercial ограничения; не записывать автоматически в MIT/Apache stack |
| ProPainter | Собственная NTU S-Lab лицензия, noncommercial условия для кода/моделей |
| Связанный RoboPaint processing toolkit | В LICENSE отдельно описаны proprietary compiled wheels и условия использования; не единый свободный renderer |

Для выбора первого собственного backend наиболее понятен стек gsplat/Nerfstudio + Spark. Внешний research baseline с ограничениями можно воспроизводить изолированно, не делая его обязательной частью распространяемого ViKi.

По ресурсам пока нет замеров на нашем стенде. SimFoundry README указывает около 250 GB для полной установки; его mesh stage имеет low-VRAM режим для 24 GiB. VOID quickstart требует существенно больше GPU-памяти. Опубликованные timings этих систем не являются оценкой времени обработки нашего RGB-D.

## 13. Первый эксперимент и критерии решения

Предлагаемый небольшой протокол, без переписывания retarget:

1. Взять один HO-Cap эпизод с выбранным предметом. Явно отметить oracle masks/GT-assisted alignment, если они используются; отдельно позже проверить автоматическую ветвь.
2. Зафиксировать named plans для UR/KUKA × две модели захвата. Допускать к синтезу только реально успешные и проверенные планы; четыре конфигурации не означают четыре валидные манипуляции.
3. Построить маски человека/движущихся предметов, фон и один canonical object asset. Сравнить Splatfacto и depth-supervised вариант на одинаковых views/masks.
4. Отложить часть физических камер целиком для проверки novel-view, где доступна достаточная multiview-запись. Проверить фон отдельно от dynamic foreground; дополнительно сделать временной holdout. Тест на восьми видах не заменяет проверку двухкамерного стенда.
5. Собрать hybrid scene. Начать с нескольких кадров подхода, контакта, переноса и отпускания, включая случаи robot-before/behind-object/table. Только после исправления координат и перекрытий рендерить весь клип.
6. Подготовить три virtual rigs и два appearance presets. При четырёх валидных планах это **24 запрошенных варианта** до фильтрации; это не 24 независимых человеческих демонстрации.
7. Проверить рендер, annotations и связь с plans; после этого выбрать основной backend.

| Проверка | Что измерять / сохранять |
|---|---|
| Background appearance | PSNR/SSIM/LPIPS на отложенных реальных видах с одинаковой обработкой и масками; RGB GT с человеком не сравнивать с заменённым роботом как полный кадр |
| Geometry | Depth residuals в валидных наблюдаемых областях; отдельно доля support/unknown/generated; не выдавать self-consistency за абсолютную точность |
| Robot/objects | FK/visual transform consistency, contact/slip, collision, track confidence и reject reasons |
| Composition | Тесты перекрытий и depth conventions, контуры, ghosts, contact shadows; synchronized multiview previews |
| Temporal quality | Flicker и согласованность движения по кадрам; постоянство sampled appearance в пределах последовательности |
| Rendering cost | Training/render wall time, peak VRAM/RAM, FPS, disk size, failed-run rate и повторный запуск cache |
| Export validity | Соответствие image timestamps состояниям/actions, replay camera recipe, output hashes, source IDs для splits |

Пороговые значения согласовать после baseline-замера и оценки шума сенсоров. До этого назначать «миллиметры», FPS и сроки реализации было бы необоснованно. Визуальную правдоподобность и полезность для обучения политики оценивать раздельно; первая не доказывает вторую.

## 14. Что это меняет в тезисах статьи

Общая комбинация «human demonstration → robot retarget → photorealistic views» уже имеет близкие precedents, особенно RoboPaint и R2R2R. Заявлять её первой реализацией нельзя. Проверяемые отличия ViKi могут быть такими:

- Камерный markerless RGB-D вход без инструментированной перчатки и wrist markers.
- Измеренный компромисс между двумя фиксированными камерами и более полным multiview capture.
- Согласованная генерация нескольких robot/gripper embodiments с явным отбрасыванием невалидных вариантов.
- Версионированные assets/plans/recipes и воспроизводимая связь кадров с состояниями/actions.
- Контролируемые ablations по source geometry, human removal, hybrid rendering, camera/color calibration и appearance augmentation.

Это кандидаты на contributions, которые требуют экспериментов. Инженерная воспроизводимость сама по себе не заменяет исследовательского результата.

В исторических документах обнаружены конкретные неточности:

| Место | Что исправить при обновлении текста |
|---|---|
| Proposal 1 ноября: GaussianFactory как сентябрь 2024 | Статья `2609.21112` относится к 2026 году |
| Proposal 1 ноября: RoboSplat с фиксированным embodiment | В работе есть embodiment augmentation; публичная авторская репа существует |
| Proposal 1 ноября: R2R2R как CoRL submission | Есть опубликованная работа CoRL 2025 в PMLR |
| `paper/thesis/references.bib`, запись `legs` | Сейчас `year = 2024`, проверенная статья — 2026 |
| `paper/thesis/references.bib`, запись `robosimgs` | Сейчас `year = 2024`, arXiv `2510.10637` — 2025 |

Текущий `chapter2.tex` уже существенно точнее старого proposal: он признаёт близость RoboPaint/R2R2R и наличие embodiment augmentation у RoboSplat. Не следует переносить ошибки исторического плана обратно в главу. В рамках этого исследования текст статьи и старые результаты не переписывались.

## 15. Решения, которые можно принимать сейчас

**Принять:** scene recipe как durable artifact; независимые visual assets и motion plans; hybrid scene; отдельные камеры записи; явные calibration/augmentation/relighting modes; validation до массового синтеза; источник исходной демонстрации в каждом export sample.

**Начать с:** одного calibrated RGB-D adapter, Splatfacto vs DN-Splatter, Spark preview, URDF mesh embodiment и малого batch-compositing прототипа. Проверить 3DGRUT → Isaac compatibility отдельным коротким испытанием до выбора окончательного offline renderer.

**Исследовать дополнительно при необходимости:** SuGaR mesh bridge; PlayCanvas proxy relighting; SimFoundry inpainting/editor components; GS-IR и R3DG для полноценного изменения освещения.

**Не считать решённым заранее:** скрытый фон, far novel views с двух камер, точные контактные поверхности, shadows/reflectance обычного GS, физический успех анимированного захвата и release полноценных pipelines по наличию одного toolkit.
