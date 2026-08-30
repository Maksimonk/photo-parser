# photo-parser

MVP: открывает страницу в Chromium (Playwright) и сохраняет **все image-ответы из Network** — как список картинок в Sources браузера (контент, lazy-load, реклама, iframe), без видео.

По умолчанию браузер **с окном** (`--headed`).

## Установка

```bash
cd ~/Code/photo-parser
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
```

## Запуск

```bash
# с окном (по умолчанию) — видно, что делает браузер
python main.py --url "https://example.com/article"

# без GUI
python main.py --url "https://example.com/article" --headless

# замедлить действия, подольше ждать сеть
python main.py --url "https://..." --slow-mo 200 --wait-ms 5000
```

## Результат

```
data/run_YYYYMMDD_HHMMSS/
  images/           # файлы img_0001.jpg, …
  manifest.jsonl    # url, content-type, sha256, path
  summary.json
```

## Важно

- Одна команда = **одна страница** (+ то, что догрузилось при скролле).
- Картинки, которые страница не запросила, не появятся.
- Капчу / антибот MVP не обходит.
- Детекция лиц и обход сайта — не входят в MVP.
