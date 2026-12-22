# oxi-runner

Раннер Terrain Diffusion 30 м для `diffusion-v2` в Oxidation. Исходная Coarse
и декодер `LowResDecoder("proposed")` работают на Rust с Burn 0.22.1. Для
`coarse`, `decode` и `bench` достаточно бинарника, весов и входных тензоров.
Режимы `serve` и `managed` используют один конвейер Rust. Из нейросетей
только оригинальная Base (Latent) выполняется в PyTorch.

Для серверной сборки CUDA используйте `--features cuda,http,tuned`:
`tuned` включает `burn/autotune` и `burn/fusion`, а `cubek-matmul` заменён
вендоренной копией с [патчем плиток](experiments/plane.patch). При заданной
переменной `OXI_TILES=4,8,2` (на Turing подбирает MMA-ядра, отклоняемые
штатным автоподбором по размеру разделяемой памяти) декодер в FP16 идёт
около 2–4 мс на окно в eager-замере на устройстве вместо ~43 мс у штатного
пути; без переменной патч
бездействует. Oxidation задаёт `OXI_TILES=4,8,2` сама и включает значение
в ключ дискового кэша; для standalone запусков экспортируйте её вручную.
Подробности и замеры — в [ускорении на Turing](#ускорение-на-turing).
Для CPU достаточно `--features http`.

## Запуск на этом хосте

```bash
cd /mnt/hdd2/oxi-runner
ref=../oxi-decoder/handoff/reference
cargo build --locked --release --target-dir target/cpu
RAYON_NUM_THREADS=4 target/cpu/release/oxi-runner \
  --weights "$ref/proposed.safetensors" decode --output /tmp/opencode/residual.safetensors \
  "$ref/mountains.safetensors" "$ref/coast.safetensors"

cargo build --locked --release --features cuda,http,tuned
export OXI_TILES=4,8,2
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
target/release/oxi-runner --device cuda --dtype fp16 --weights "$ref/proposed.safetensors" \
  bench --warmup 10 --runs 50 "$ref/mountains.safetensors" "$ref/coast.safetensors"
```

CPU — Burn Flex. Флаг `cuda` включает CubeCL CUDA, `tuned` дополнительно
включает `burn/autotune` и `burn/fusion`. `http` независим от CUDA. Сборка проверена на
Rust 1.100.1, Linux x86-64. Сохраните `Cargo.lock`: `llvm-sys` 231.0.2
совместим с `pliron-llvm` 0.19.0, а с 231.0.6 не собираются импорты
инициализации LLVM. Первичная сборка CUDA скачивает LLVM через Tracel.

Веса декодера: 60 FP32-тензоров `net.*`, ядра OIHW, 3 068 548 параметров. Каждый
входной SafeTensors содержит `z [1,4,64,64]` и `noise [1,1,512,512]`, FP32 NCHW.
Файлы объединяются по оси batch. `decode` пишет `residual [B,1,512,512]`
в FP32 — нормализованную поправку до весов перекрытия. `bench` также читает
`expected [1,1,512,512]` для сравнения с эталонным выходом ученика.
Эти числа выражены в единицах поправки; высоты в метрах появляются после
склейки и лапласовой реконструкции.

## Coarse 30 м

[Реализация](src/coarse.rs) читает оригинальный `diffusion_pytorch_model.safetensors`
(2 797 960 параметров, всего 54 тензора FP32 с буферами,
SHA-256 `f88cdc26c70a2c73ee4c91088b8cec3f45202fc452682ac759554b099c5c2f33`).
Конвертация и обучение не нужны. Нормализация MPConv и коэффициенты усиления
учитываются при загрузке. Три тензора ветви `logvar` при генерации не используются.
Названия слоёв `16x16` взяты из чекпойнта; как в `WorldPipeline`, окно 64×64,
шаг окна 48. Все 20 шагов DPM-Solver++ выполняет Rust. При `--dtype fp16`
свёртки работают в FP16, состояние решателя и расчёт эмбеддингов остаются в FP32.

Входной SafeTensors: `noise [1,6,64,64]` (стандартный нормальный шум),
`condition [1,5,64,64]` (нормализованная карта с подмешанным шумом),
`labels [5]` (`log(tan(t_cond)/8)`), всё FP32. Результат `sample [1,6,64,64]`
в FP32 после деления на `sigma_data`, до перевода в физические единицы и склейки.

```bash
# Проверка с оригинальным WorldPipeline заодно создаёт примеры для CLI.
taskset -c 0-7 ../oxi-decoder/run cpu "$PWD/tools/test_coarse.py" \
  --exe "$PWD/target/cpu/release/oxi-runner" --runs 1 cpu-fp32
../oxi-decoder/run 0 "$PWD/tools/test_coarse.py" --runs 5 cuda-fp32 cuda-fp16

# Самостоятельный запуск без Python:
weights=../oxi-decoder/model-30m/coarse_model/diffusion_pytorch_model.safetensors
target/release/oxi-runner --device cuda --dtype fp16 --weights "$weights" \
  coarse scratch/coarse-12345/input.safetensors --output scratch/sample.safetensors --runs 5
```

`tools/test_coarse.py` получает входы из эталонной модели FP32 и
сравнивает все шесть каналов после 20 шагов с исходной `WorldPipeline`
на CPU. Два окна с разными сидами, координатами и настройками `cond_snr`.
В таблице — худшие ошибки из двух окон в нормализованных единицах и
медианы повторов для каждого окна. Измерен только `forward` с синхронизацией,
без загрузки входов и расчёта эмбеддингов. На CPU один повтор после первого
прохода, на CUDA пять. Первый проход CUDA с автоподбором занимает 8–14 с.

| Backend | MAE | Макс. отклонение | Время на окно, мс |
|---|---:|---:|---:|
| [Flex FP32, Xeon E5-2670 v3, 8 потоков](results/coarse-cpu.json) | 0,00000782 | 0,000350 | 6744 / 6818 |
| [CUDA FP32, CMP 50HX](results/coarse-cuda.json) | 0,00000784 | 0,000349 | 1030 / 1031 |
| [CUDA FP16, CMP 50HX](results/coarse-cuda.json) | 0,000900 | 0,04520 | 88,1 / 73,3 |

В [экспериментальной сборке с fusion](results/coarse-fusion482.json)
и `OXI_TILES=4,8,2` FP16 дал 77,9 / 67,7 мс (10 повторов, без CUDA Graphs).
На этих двух окнах максимальная MAE составила 0,000876. Время первого вызова
и выбор ядер меняются между запусками; штатная сборка не требует патча.

## HTTP API

```bash
# Из корня проекта, с ref и CUDA_VISIBLE_DEVICES из примера выше:
target/release/oxi-runner --device cuda --dtype fp16 --weights "$ref/proposed.safetensors" \
  serve --launcher ../oxi-decoder/run --port 8000 --seed 12345
```

Сервер слушает `0.0.0.0`, без авторизации, для доверенной сети.
Адаптер использует `../oxi-decoder/run`, локальные `model-30m`,
Python-окружение эксперимента и Terrain Diffusion `e8dcb4b` из Oxidation.
`--weights` задаёт декодер. По умолчанию Coarse загружается из
`model-30m/coarse_model/diffusion_pytorch_model.safetensors` в каталоге
`--launcher`. Другой путь можно указать через `serve --coarse-weights PATH`.
`--device` и `--dtype` применяются к обеим моделям Burn.
`--worker-device cpu` позволяет отдельно выбрать CPU для Base. По умолчанию
на CUDA обе части используют один UUID, Base работает в FP16. Пример запроса:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -D - -o /tmp/opencode/tile.bin \
  'http://127.0.0.1:8000/terrain?i1=-12&j1=4&i2=7&j2=35&scale=1&seed=12345'
```

Контракт `terrain_diffusion.inference.api`:

- `GET /health` → `{"status":"ok"}` после загрузки моделей.
- `GET /terrain` принимает прямоугольник `[i1,i2) × [j1,j2)`. Включён
  исходный алгоритм билинейной интерполяции при `scale>1`. По умолчанию `scale=1`.
  `seed` меняет состояние мира для следующих запросов. Обработка последовательная.
- Бинарный ответ: `X-Height=i2-i1`, `X-Width=j2-j1`, порядок `[i,j]`.
  Сначала высоты `floor` в метрах с насыщением int16 LE, затем для каждого
  пикселя 4 × float32 LE: температура, сезонность, осадки, вариативность осадков.
  Всего 18 байт на пиксель. Ошибки параметров — 400 с JSON.
- Ограничения прототипа: координаты i32, `scale` до 64, сторона до 4096,
  площадь до 4 194 304. Если связь с процессом генерации потеряна, сервер
  завершает работу. Нет веб-интерфейса, авторизации, автоматического перезапуска
  и контроля таймаута зависшего воркера. Выход отличается от исходной модели:
  другой декодер. По умолчанию в `serve` используется Perlin без коррекции
  равнин. Для настроек Oxidation добавьте `--tectonic-bpp 2.727272727272727
  --plains-bias 50`. Реки доступны в `managed`.

### Интеграция с Oxidation

После `bash tools/setup_terrain_diffusion.sh` в Oxidation запустите там
`bash tools/install_oxi_runner.sh /путь/к/oxi-runner/target/release/oxi-runner /путь/к/proposed.safetensors`.
Для CPU достаточно `cargo build --locked --release --features http`.
Сервер запускает `managed` из каталога `terrain-diffusion`, передаёт сид,
устройство, настройки и команду Python, а также `OXI_TILES=4,8,2`
(переопределяется одноимённой переменной окружения). Готовность
подтверждается портом после реального прогрева. При изменении бинарника,
весов или `OXI_TILES` меняется ключ дискового кэша. Для проверки
используйте новое сохранение.

[Конвейер](src/pipeline/mod.rs) строит поля в абсолютных координатах.
В Rust перенесены PCG и преобразование Марсальи, тектоника и синтетический
климат, равнины, 58 признаков и два шага trigflow. Окна Coarse (64/48),
двух уровней Latent (64/32) и декодера (512/384) хранятся в общем LRU
и суммируются в порядке координат. Смена сида в `serve` очищает LRU.
Пятый канал Latent задаёт низкие частоты. Лапласова реконструкция берёт
запас 56 пикселей и шаг 8 по обеим осям. Это сохраняет высоты при смене
пропорций запроса. Для температуры применяется локальная регрессия по суше.

[Протокол](src/peer.rs) использует два канала stdin/stdout. Rust отправляет
встроенному [адаптеру Base](tools/base.py) входы, угол и признаки; в ответ
получает выход сети. В `managed` этот же процесс обслуживает HTTP, карты,
кэш готовых тайлов и планировщик водосборов Oxidation. Он получает из Rust
склеенные поля и передаёт обратно изменённые русла для пересчёта климата.

## Замеры декодера

Чекпойнт **100319**, SHA-256 весов `81cca6d4c1baecb4428e167213f6b3e74784675fa64577d4a87e59a537974db2`.
NVIDIA CMP 50HX, sm_75, драйвер 610.43.03. Один GPU 0, отдельные процессы
по очереди, `burn/autotune`, PyTorch 2.5.1+cu121 с cuDNN 9.1, `benchmark=True`,
TF32 выключен. Для каждого варианта отдельно измерен первый вызов, затем
10 прогревов и 50 замеров с синхронизацией устройства после каждого вызова.
Входы и веса уже на устройстве. Время охватывает декодер; чтение с диска,
пересылка данных, HTTP, Coarse, Base и постобработка исключены. Окно 512².
Batch 1 — горы, 2 — горы и берег, 4 — та же пара дважды.

Медианное время **за весь батч**, мс. Последняя колонка сравнивает Burn
с более быстрым из двух вариантов PyTorch в той же строке.

| Точность | Batch | Burn | Torch NCHW | Torch channels-last | Burn / Torch |
|---|---:|---:|---:|---:|---:|
| FP32 | 1 | 91,03 | 4,22 | 5,76 | 21,6× |
| FP32 | 2 | 180,40 | 7,88 | 10,85 | 22,9× |
| FP32 | 4 | 361,71 | 15,59 | 21,63 | 23,2× |
| FP16 | 1 | 43,11 | 4,22 | 4,00 | 10,8× |
| FP16 | 2 | 81,50 | 5,55 | 4,50 | 18,1× |
| FP16 | 4 | 161,52 | 7,98 | 7,29 | 22,1× |

Без autotune FP32 batch 1 занял 90,84 мс. При FP16 batch 4 пропускная
способность по медиане — 24,76 окна/с у Burn, 548,43 у PyTorch channels-last.
На двух окнах максимальная абсолютная разница Burn с эталоном PyTorch CPU
FP32 составила 9,54·10⁻⁶ для FP32 и 0,05342 для FP16. Это проверка двух
входов, без оценки качества высот на всей карте.

Дополнительно на Xeon E5-2670 v3 с `RAYON_NUM_THREADS=4` и
`torch.set_num_threads(4)`, FP32 batch 1 (2 прогрева, 10 повторов):
Burn Flex 1082,41 мс, PyTorch NCHW 179,89 мс, channels-last 156,12 мс.
Переносимость на другие архитектуры пока не проверялась.

В [results/](results/) сохранены все повторы, p95, инициализация, первый
проход и ошибки. `direct` — сборка с `cuda` без `tuned`. Для повторения:

```bash
cargo test --locked --release --all-features
python3 tools/test_http.py
python3 tools/test_http.py --dtype fp16
python3 tools/test_http.py --dtype fp16 --tectonic-bpp 2.727272727272727 --plains-bias 50 --restart
../oxi-decoder/run 0 "$PWD/tools/test_pipeline.py"
../oxi-decoder/run 0 "$PWD/tools/benchmark.py" --batch 2 --dtype fp16 \
  --output "$PWD/scratch/repeat.json"
```

`tools/test_http.py` поднимает временный сервер и проверяет реальную генерацию,
заголовки, формат, точное совпадение пересечений при масштабе 1 и 2 и смену
сида запросом 1×1. `tools/test_pipeline.py` сверяет оба шага Latent, декодер
и реконструкцию с PyTorch при общих полях Coarse в двух режимах шума.
Для него нужен `native_runner.py` из Oxidation в `PYTHONPATH`.
На четырёх окнах 192×192 с общим Coarse в сборке `cuda,http` на CMP 50HX
средняя абсолютная ошибка высоты по окнам составила 0,036–0,175 м,
максимальная точечная — 3,16 м. Вырезки 19×31 в Rust совпали с теми же
пикселями квадратов по всем каналам. `--restart` сравнивает ответ HTTP
с ответом нового процесса при тех же настройках.

`tools/benchmark.py` использует окружение экспорта, хранит временные тензоры в `scratch/`.
Запускайте сравнения последовательно.

## Ускорение на Turing

На CMP 50HX свёртки занимали 40,70 из 42,57 мс работы GPU (CubeCL
профилирование FP16, batch 1). Для основных слоёв подборщик отклонял
матричные ядра: 94 208 или 319 488 байт разделяемой памяти при лимите
65 536 байт. Асинхронные варианты требуют отсутствующих на sm_75 инструкций.
В итоге 26 из 30 свёрток выполнялись через `DirectConv2dKernel`.

[Патч CubeK](experiments/plane.patch) меняет размеры блоков в реальном
пути `cubek-matmul 0.3.1 → infer_blueprint_plane`. Локальный подборщик
`cubek-convolution::convolution_matmul_selection` на этом пути не вызывается.
`OXI_TILES` задаёт `stage_size_m,partition_shape_n,partition_shape_k[,rows_per_plane]`
в единицах плиток, N ограничен числом выходных каналов. Автоподбор Burn
по-прежнему выбирает реализацию ядра. При `4,8,2` стали доступны MMA/CMMA.
`burn/fusion` объединяет поэлементные операции. Эта схема теперь основная
для серверной сборки (`--features cuda,http,tuned`): пропатченный
`cubek-matmul` вендорен в `experiments/cubek-matmul` и подключён через
`[patch.crates-io]`, без `OXI_TILES` он ведёт себя как штатный. Oxidation
задаёт `OXI_TILES=4,8,2` при запуске и включает её в ключ кэша.
`bench --graph` записывает
граф один раз и повторяет его на фиксированных буферах. При отказе аппаратного
захвата замер завершается ошибкой. В `decode`, `coarse` и `serve` графов нет.

### FP16, чекпойнт 100319

Декодер целиком, мс за батч. GPU 0, те же входы, 10 прогревов, 50 повторов.
В каждой паре ниже оба движка используют CUDA Graphs; `first_ms` — первый
повтор уже записанного графа, время подготовки исключено. PyTorch — лучший
из двух вариантов раскладки. Процессы закреплены за CPU 4–7.

| Batch | Burn 4,8,2 + fusion | p95 Burn | PyTorch | Доп. время Burn |
|---:|---:|---:|---:|---:|
| 1 | 2,382 | 2,419 | 1,984 | 20,1% |
| 2 | 4,425 | 4,454 | 3,880 | 14,0% |
| 4 | 8,058 | 8,113 | 7,230 | 11,5% |

Это **496 против 553 окон/с** при batch 4. В [results/](results/) `fusion482-`
обозначает `4,8,2`, `fusion-` — `2,8,1`, `plane-` — `2,8,1` без fusion.
`graph` — повтор графа, `eager` и `plane-fp16-` — обычный проход.
Например, при batch 1 граф с `2,8,1` занял 3,663 мс без fusion и 2,580 мс
с fusion. Штатный подбор даже с графом оставался около 43 мс.
На второй CMP 50HX (GPU 2) за пять запусков с повторным автоподбором
медианы `4,8,2` попали в диапазон 2,43–2,45 мс для batch 1 и 8,24–8,73 мс
для batch 4 ([повторы](results/fusion482-restarts.json)).

С `4,8,2` **без графа** получились 5,12 / 5,39 / 9,27 мс у Burn и
3,82 / 4,49 / 7,31 мс у PyTorch (batch 1 / 2 / 4). Для FP32 эффект не
переносится: с графом на batch 1 вышло 89,77 против 4,03 мс. Это ограничение
данного пути FP32 на Turing. Код Flex CPU остался прежним.

Проверка [на всей LAND validation](results/fusion-heights.json): 14 участков
по девять окон с двух отложенных сидов, включая воду, берег и высокогорье.
`decode` в FP16 (batch 18, GPU 1), затем одинаковые перекрытие и реконструкция
через `records.heights`. Относительно **тех же весов** PyTorch CPU FP32
среднее абсолютное отклонение составило 0,01575 м, максимум 0,4971 м.
Результаты для `2,8,1` и `4,8,2` совпали, в том числе
[при повторе графа](results/fusion482-graph-heights.json) (`heights.py --graph`).
Это погрешность переноса;
ошибку самой дистилляции относительно учителя здесь не измеряли.

### Повторение

Скрипт копирует исходники зависимостей из реестра в `scratch/build-*`.
Исходный `Cargo.lock` и глобальный кэш Cargo остаются без изменений.
Нужны `patch`, Linux x86-64, Rust и CUDA. Для подбора используйте
`python3 experiments/sweep.py --fusion` на одном видимом GPU.

```bash
cd /mnt/hdd2/oxi-runner
python3 experiments/build.py fusion
export OXI_TILES=4,8,2 CUBECL_AUTOTUNE_SHORT_CIRCUIT=0 CUBECL_AUTOTUNE_CACHE=0
ref=../oxi-decoder/handoff/reference
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" \
  scratch/fusion --device cuda --dtype fp16 --weights "$ref/proposed.safetensors" \
  bench --graph "$ref/mountains.safetensors"
taskset -c 4-7 ../oxi-decoder/run 0 "$PWD/tools/benchmark.py" --graph \
  --exe "$PWD/scratch/fusion" --batch 4 --dtype fp16 --output "$PWD/scratch/check.json"
taskset -c 10-17 ../oxi-decoder/run 0 "$PWD/tools/test_coarse.py" \
  --exe "$PWD/scratch/fusion" --runs 10 cuda-fp16
../oxi-decoder/run 1 "$PWD/experiments/heights.py" \
  "$PWD/scratch/fusion" "$PWD/scratch/heights.json"
```

Для сравнения без fusion замените `fusion` на `plane` в команде сборки
и имени бинарника. Применяйте патч только для экспериментов:
он меняет выбор размеров для всех вызовов данного подборщика в процессе.
На других GPU и на модели Latent результаты требуют отдельной проверки.

### Контроль с cuDNN

[Отдельная реализация](experiments/oxi_cudnn.rs) вызывает cuDNN 9 через
Rust FFI на потоке CUDA, которым пользуется CubeCL.
Работает только в экспериментальной сборке, с одним устройством и одним
потоком хоста. `OXI_CUDNN=1` заменяет свёртки (3×3 со смещением, шаг 1,
padding 1) на `IMPLICIT_PRECOMP_GEMM` и `cudnnAddTensor`. Формат NHWC,
аккумуляция FP32. Фиксированный алгоритм и legacy API отличаются от выбора
PyTorch с cuDNN 9.1. Для сборки нужен `libcudnn.so` из пакета разработки.

В `cudnn91-fusion-graph-*` оба процесса загружали **одинаковую cuDNN 9.1**.
Оба использовали графы; у Burn включён fusion. Патч размеров блоков
здесь не используется. Медианы за весь батч, мс:

| Точность | Batch | Burn + cuDNN 9.1 | PyTorch | Время Burn относительно PyTorch |
|---|---:|---:|---:|---:|
| FP16 | 1 | 1,797 | 2,037 | −11,8% |
| FP16 | 2 | 3,226 | 3,832 | −15,8% |
| FP16 | 4 | 6,017 | 7,190 | −16,3% |
| FP32 | 1 | 6,298 | 4,041 | +55,9% |

FP16 batch 4: 665 против 556 окон/с. На [126 окнах LAND](results/cudnn91-fusion-graph-heights.json)
среднее абсолютное отклонение от CPU FP32 — 0,01945 м, максимум 0,65381 м.
С системной cuDNN 9.22 (`cudnn-fusion-graph-*`) у Rust вышло
2,136 / 3,510 / 6,304 мс в FP16 и 6,221 мс в FP32. Без графов и fusion
(`cudnn-eager-*`, сборка `cudnn`) — 9,90 мс в FP16 при batch 1.
Прямой FFI требует поддержки отдельной ветки NVIDIA, доступа к потоку
CubeCL и удержания буферов при захвате графа. Сборка `fusion` от cuDNN
не зависит.

```bash
python3 experiments/build.py cudnn-fusion
# На этом хосте копия cuDNN 9.1 есть в окружении учителя.
# Для системной cuDNN 9.22 уберите LD_LIBRARY_PATH из команды.
nv="$PWD/../oxi-decoder/.venv/lib/python3.12/site-packages/nvidia"
LD_LIBRARY_PATH="$nv/cudnn/lib:$nv/cublas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  OXI_CUDNN=1 taskset -c 4-7 ../oxi-decoder/run 0 "$PWD/tools/benchmark.py" \
  --exe "$PWD/scratch/cudnn-fusion" --graph --batch 1 --dtype fp16 \
  --output "$PWD/scratch/cudnn-check.json"
```
