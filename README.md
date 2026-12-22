# oxi-runner

Отдельный эксперимент с Terrain Diffusion 30 м. Декодер `LowResDecoder("proposed")`
выполняется на Rust с Burn 0.22.1. Для `decode` и `bench` достаточно бинарника,
весов и входных тензоров. В режиме `serve` Rust принимает HTTP и выполняет
декодер, а остальные стадии пока вычисляет постоянный процесс Python.

## Запуск на этом хосте

```bash
cd /mnt/hdd2/oxi-runner
ref=../oxi-decoder/handoff/reference
cargo build --locked --release --target-dir target/cpu
RAYON_NUM_THREADS=4 target/cpu/release/oxi-runner \
  --weights "$ref/proposed.safetensors" decode --output /tmp/opencode/residual.safetensors \
  "$ref/mountains.safetensors" "$ref/coast.safetensors"

cargo build --locked --release --features tuned,http
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
target/release/oxi-runner --device cuda --dtype fp16 --weights "$ref/proposed.safetensors" \
  bench --warmup 10 --runs 50 "$ref/mountains.safetensors" "$ref/coast.safetensors"
```

CPU — Burn Flex. Флаг `cuda` включает CubeCL CUDA, `tuned` дополнительно
включает `burn/autotune`. `http` независим от CUDA. Сборка проверена на
Rust 1.100.1, Linux x86-64. Сохраните `Cargo.lock`: `llvm-sys` 231.0.2
совместим с `pliron-llvm` 0.19.0, а с 231.0.6 не собираются импорты
инициализации LLVM. Первичная сборка CUDA скачивает LLVM через Tracel.
При выборе GPU учитывайте текущие процессы: на хосте обучение использует GPU 3.

Веса: 60 FP32-тензоров `net.*`, ядра OIHW, 3 068 548 параметров. Каждый
входной SafeTensors содержит `z [1,4,64,64]` и `noise [1,1,512,512]`, FP32 NCHW.
Файлы объединяются по оси batch. `decode` пишет `residual [B,1,512,512]`
в FP32 — нормализованную поправку до весов перекрытия. `bench` также читает
`expected [1,1,512,512]` для сравнения с эталонным выходом ученика.
Эти числа выражены в единицах поправки; высоты в метрах появляются после
склейки и лапласовой реконструкции.

## HTTP API

```bash
# Из корня проекта, с ref и CUDA_VISIBLE_DEVICES из примера выше:
target/release/oxi-runner --device cuda --dtype fp16 --weights "$ref/proposed.safetensors" \
  serve --launcher ../oxi-decoder/run --port 8000 --seed 12345
```

Сервер слушает `0.0.0.0`, без авторизации, для доверенной сети.
Адаптер использует `../oxi-decoder/run`, локальные `model-30m`, климатические
данные, Python-окружение эксперимента и Terrain Diffusion `e8dcb4b` из Oxidation.
`--worker-device cpu` позволяет отдельно выбрать CPU для Coarse/Latent.
По умолчанию на CUDA обе части используют один UUID, Python считает в FP16.
`--dtype` управляет точностью декодера. Пример запроса:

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
  другой декодер. Специальные модификации Oxidation (тектоника, равнины, реки)
  в этот API не подключены.

### Расширение

`src/lib.rs` задаёт `Stage` с собственными типами входа/выхода для каждой
модели. `decoder::Inputs::new` принимает тензоры на устройстве для прямой
передачи из будущей стадии Latent. Пятый канал Latent остаётся в реконструкции.
Сейчас `tools/upstream.py` встраивается в бинарник при сборке, загружает
только Coarse и Base, генерирует латенты и шум, запрашивает у Rust поправку
для каждого окна через stdin/stdout и выполняет склейку и вычисление климата.
В `src/http.rs` реализация `Terrain` отделена от маршрутов: её можно заменить
при переносе остальных стадий. При правке адаптера пересоберите бинарник.

## Замеры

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
../oxi-decoder/run 0 "$PWD/tools/benchmark.py" --batch 2 --dtype fp16 \
  --output "$PWD/scratch/repeat.json"
```

`tools/test_http.py` поднимает временный сервер и проверяет реальную генерацию,
заголовки, формат, масштаб и смену сида запросом 1×1. `tools/benchmark.py`
использует окружение экспорта, хранит временные тензоры в `scratch/`.
Запускайте сравнения последовательно.
