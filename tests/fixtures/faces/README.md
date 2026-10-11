# Фикстуры лиц

## astronaut.jpg

- **Что:** официальный портрет астронавта NASA Айлин Коллинз (Eileen Collins),
  тот же файл, что `skimage.data.astronaut()` в scikit-image.
- **Источник:** `astronaut.png` из репозитория scikit-image
  (`skimage/data/astronaut.png`). В ветке `main` файла по этому пути больше
  нет (данные переехали), поэтому взят тег `v0.24.0`:
  <https://github.com/scikit-image/scikit-image/raw/v0.24.0/skimage/data/astronaut.png>
  (512×512 RGB PNG, sha256 `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5`).
- **Лицензия:** public domain — снимок сделан сотрудником NASA в рамках служебных
  обязанностей (работы правительства США не охраняются авторским правом); так же
  он помечен в `skimage/data/README.txt`.
- **Обработка:** PNG → RGB JPEG 512×512, quality 88, `optimize=True` (≈60 КБ).

Используется в `tests/test_analysis_models.py`: из него в тесте строятся
варианты (размытие, уменьшение, поворот, зеркало, яркость) и проверяется, что
настоящие YuNet + SFace собирают их в одну персону, а лучший кадр — исходник
(или его зеркальная копия — она не хуже исходника). Без весов моделей в
`models_dir()` тест пропускается.
