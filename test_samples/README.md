# test_samples — проверить анализ на своих фото

1. Положите фото в `input/<любая подпапка>/` (подпапки сохранятся в выходе).
2. Запустите (из корня проекта):

   ```bash
   python -m scraper samples                       # весь анализ
   python -m scraper samples --only pose           # только поза (лица найдутся сами)
   python -m scraper samples --pose-backend all    # все оценщики позы рядом
   ```

3. Результат — `output/<время>/` (в git не попадает):
   * `faces/accepted|uncertain|rejected/<причина>/<подпапка>/…_face<N>.jpg` — как в `data/photos`;
   * `annotated/` — фото с рамками; `debug/` — каждое лицо с точками и осями позы каждого оценщика;
   * `report.csv` — все значения по функциям и оценщикам; `report.html` — то же для глаз;
   * `run.json` — с какими настройками запускалось.

В `input/seed/` — 9 свободных от прав фото (источники и лицензии — `CREDITS.md`).
