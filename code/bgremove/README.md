# bgremove — отделение человека от фона (D-093)

Отдельный компонент photo-parser: свой Docker-образ и HTTP-сервис. Внутри — **только отделение фона**:
снимок → чёткая маска человека → снимок на белом фоне. Всё остальное (точки лица, соседи в кадре, проверка
выреза, папки, выгрузка, отчёт) остаётся в основной программе; она посылает сервису кроп и подсказки.

Правило: **внутри маски ни один пиксель не меняется** — человек на белом фоне бит в бит такой, как на
снимке. Граница чёткая: каждый пиксель либо человек, либо фон; ни размытия, ни осветления, ни смешивания
цветов на краю.

## Модель

[BiRefNet-portrait](https://github.com/ZhengPeng7/BiRefNet) (Zheng Peng и др., CAAI AIR 2024), лицензия
**MIT**, ONNX из релиза автора:

| файл | размер | sha256 |
|---|---|---|
| `BiRefNet-portrait-epoch_150.onnx` | 972 666 916 байт | `1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99` |

Веса не входят в образ: при первом старте скачиваются в том `/models` и сверяются по sha256.

Маска: уверенность модели → порог 0,5 → овал лица по 478 точкам (если присланы) всегда человек → соседи по
расстоянию до их лиц → поле за краем исходного фото — фон → лишнее вне силуэта «голова + плечи» — фон →
только куски, связанные со своим лицом; мелкие дыры (блики) внутри человека закрываются.

## Запуск

```bash
cd code/bgremove
cp .env.example .env          # вписать свои ключи: BGREMOVE_API_KEYS=ключ1,ключ2
docker compose up -d --build  # первый старт скачивает веса (≈ 1 ГБ); после git pull — то же самое: пересобрать
curl http://127.0.0.1:8080/health
```

Видеокарта NVIDIA (в десятки раз быстрее): в `.env` — `BGREMOVE_ORT_PACKAGE=onnxruntime-gpu[cuda,cudnn]`,
`BGREMOVE_TAG=gpu`, `BGREMOVE_DEVICE=cuda`, в `docker-compose.yml` раскомментировать блок `deploy`. Нужны
драйвер NVIDIA и nvidia-container-toolkit на хосте.

Без Docker (та же программа): `pip install numpy opencv-python-headless onnxruntime`, затем
`BGREMOVE_API_KEYS=… python -m bgremove serve` из папки `code/bgremove`.

| переменная | по умолчанию | что |
|---|---|---|
| `BGREMOVE_API_KEYS` | — | ключи через запятую; у каждого человека / программы свой |
| `BGREMOVE_ALLOW_ANONYMOUS` | `0` | `1` — без ключей (только для своей машины) |
| `BGREMOVE_WORKERS` | `1` | сколько снимков считать одновременно; остальные ждут в очереди |
| `BGREMOVE_QUEUE_TIMEOUT` | `180` | сколько секунд ждать места в очереди, потом 503 |
| `BGREMOVE_DEVICE` | `auto` | `cpu` / `cuda` / `auto` |
| `BGREMOVE_MAX_MB` | `40` | предел размера запроса |
| `BGREMOVE_BIND` (compose) | `127.0.0.1` | `0.0.0.0` — доступ из сети (лучше за HTTPS-прокси) |

## API

`GET /health` — без ключа: модель, CPU / GPU, сколько запросов в работе.

`POST /v1/remove` — ключ в `Authorization: Bearer <ключ>` или `X-API-Key: <ключ>`.

Проще всего — картинка телом:

```bash
curl -H "Authorization: Bearer $KEY" -H "Content-Type: image/jpeg" --data-binary @photo.jpg \
     http://127.0.0.1:8080/v1/remove > white.png            # на белом фоне
curl ... "http://127.0.0.1:8080/v1/remove?out=mask" > mask.png  # маска: белое — человек, чёрное — фон
curl ... "http://127.0.0.1:8080/v1/remove?out=rgba" > cut.png   # прозрачный фон
```

С подсказками — JSON (поля — в `bgremove/protocol.py`): `image` (base64), `points` (478 точек MediaPipe Face
Mesh), `neighbours` (рамки лиц соседей), `outside` (маска поля за краем фото), `trim`, `color`, `return`
(`mask`, `image`, `rgba`). Ответ — PNG в base64 (без потерь) и `metrics.person_untouched`.

Маска — чёрно-белый PNG того же размера, что снимок: её можно хранить и применять снова (другой фон,
повторный вырез). photo-parser хранит её в `photos/faces_mask/` и `faces_mask/` выгрузки.

Клиент на Python — `bgremove.client.Client(url, key).mask(bgr, points, ...)`: возвращает маску, белый фон
накладывается у клиента (`bgremove.cutout.compose`) — пиксели человека гарантированно те же.

## photo-parser

«Управление → Настройки анализа → Фон «как на паспорт»»: адрес сервиса (`face_bg_service`), ключ
(`face_bg_service_key` или переменная `PHOTO_PARSER_BGREMOVE_KEY`), движок (`face_bg_engine`: `auto` — сервис,
иначе BiRefNet на этой машине, иначе MediaPipe). Без сервиса тот же пакет работает внутри программы:
`python -m scraper models download birefnet_portrait`.
