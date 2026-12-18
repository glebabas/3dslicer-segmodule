# KOLENI 3D Slicer Segmentation Module (`SAM2.1-Small + ROI` + MONAI Label)

Модуль для **3D Slicer 5.x** для полуавтоматической 3D-разметки тонких сухожилий колена (`ST` / `GT`) на аксиальных МРТ-срезах с высокой точностью (`Dice ~0.90 ST / ~0.86 GT`, ошибка калибра `4×ST` ~`0.17–0.20 мм`, `96.8–100%` попаданий в шаг `<= 0.5 мм`).

## Состав репозитория

* `slicer_module/KoleniSAM2.py` — модуль **KOLENI SAM2 3D Propagator** для 3D Slicer:
  * выбор тома и привязка сегментов `ST` / `GT` на каждый том;
  * встроенный **Segment Editor** + режим **«Только контуры (`Ctrl+Shift+O`)»** и ползунки 2D-прозрачности (сохраняются между сканами);
  * кнопки **«Следующий»** и **«Сохранить»**, работающие через REST API **MONAI Label** (включая многопользовательскую стратегию блокировки `first_unlocked` с уникальным `client_id`);
  * 3D-пропагация по 1–3 опорным срезам (`Ctrl+Shift+S`), отметка опорных срезов (`Ctrl+Shift+A`), `Undo` и мгновенная подстройка порогов из кэша логитов (`< 0.4 сек`).
* `server/sam2_server.py` + `server/engine.py` — локальный или серверный GPU HTTP-демон (`SAM2.1-Small 1024×1024` + анатомический ROI-зум + 3D-фильтрация связных компонент + автовыбор `bfloat16`/`float16` для Ampere/Ada и Pascal GPU вроде `P104-100`).
* `server/monai_launch_wrapper.py` — обёртка совместимости `pydicom 3.x` для `pydicom-seg 0.4.1` при локальном запуске MONAI Label.
* `scripts/start_labeling.bat` — единый Windows-лаунчер для локальной работы (`MONAI Label :8000` + `SAM2 :8001` + `3D Slicer`).

## Подключение плагина в 3D Slicer (для себя и коллег)

1. Установите **3D Slicer 5.x** (GPU на ПК коллеги не требуется, если серверы работают на удалённом `home-server`).
2. Клонируйте этот репозиторий (или скопируйте папку `slicer_module/`).
3. В 3D Slicer откройте **Edit → Application Settings → Modules → Additional module paths** → добавьте путь к папке `slicer_module` и перезапустите Slicer.
4. Откройте модуль **Active Learning → KOLENI SAM2 3D Propagator**.
   * **При удалённой работе через SSH-туннель на `home-server`:** запустите туннель (`connect_slicer.bat`), укажите адреса проброшенных портов (по умолчанию `http://127.0.0.1:8000` для MONAI Label и `http://127.0.0.1:8001` для SAM2), выберите стратегию `first_unlocked` и размечайте.
   * **При локальной работе на Windows с GPU:** запустите `scripts/start_labeling.bat`.

## Запуск GPU-сервера `SAM2.1-Small` на Linux (`home-server`)

```bash
python3 -m venv venv && source venv/bin/activate
# Установите PyTorch под вашу версию CUDA (например cu121 для P104-100 / cu126 для RTX 40xx)
pip install -r requirements.txt
python server/sam2_server.py --host 127.0.0.1 --port 8002
```

При первом запуске веса `sam2.1_hiera_small.pt` (~185 МБ) скачаются автоматически в `server/checkpoints/` (исключены из Git через `.gitignore`).
