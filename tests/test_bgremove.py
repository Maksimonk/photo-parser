"""Сервис отделения фона bgremove (D-093): чёткая маска, пиксели человека бит в бит, HTTP с ключами, клиент."""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code", "bgremove"))

from bgremove import cutout, models, protocol  # noqa: E402
from bgremove.client import Client, ServiceError  # noqa: E402
from bgremove.engine import Engine, Result  # noqa: E402
from bgremove.server import Config, Service, make_server  # noqa: E402


def _scene(h=400, w=300):
    rng = np.random.default_rng(5)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    prob = np.zeros((h, w), np.float32)
    cv2.ellipse(prob, (w // 2, int(h * 0.40)), (int(w * 0.36), int(h * 0.34)), 0, 0, 360, 0.9, -1)
    cv2.rectangle(prob, (int(w * 0.1), int(h * 0.68)), (int(w * 0.9), h), 0.9, -1)
    prob = cv2.GaussianBlur(prob, (0, 0), 6)  # мягкий край, как у настоящей модели
    points = np.zeros((478, 2))
    t = np.linspace(0, 2 * np.pi, len(cutout.FACE_OVAL), endpoint=False)
    for i, idx in enumerate(cutout.FACE_OVAL):
        points[idx] = (w / 2 + 0.2 * w * np.sin(t[i]), h * 0.42 - 0.22 * h * np.cos(t[i]))
    return img, prob, points


class FakeEngine:
    def __init__(self, prob):
        self.prob = prob
        self.calls = 0

    def info(self):
        return {"model": "fake", "license": "-", "sha256": "-", "device": "cpu", "version": "1"}

    def remove(self, bgr, points=None, *, neighbours=(), outside=None, trim=True, color=(255, 255, 255)):
        self.calls += 1
        prob = cv2.resize(self.prob, (bgr.shape[1], bgr.shape[0]))
        mask, oval = cutout.person_mask(prob, points, neighbours=neighbours, outside=outside, trim=trim)
        image = cutout.compose(bgr, mask, color)
        return Result(mask, oval, image, cutout.metrics(bgr, image, mask, oval))


def test_mask_is_crisp_and_person_pixels_are_exact():
    img, prob, points = _scene()
    mask, oval = cutout.person_mask(prob, points)
    assert set(np.unique(mask)) <= {0, 1} and (mask[oval > 0] == 1).all()
    out = cutout.compose(img, mask)
    m = mask > 0
    assert np.array_equal(out[m], img[m]) and (out[~m] == 255).all()
    info = cutout.metrics(img, out, mask, oval)
    assert info["person_untouched"] and info["face_line"] == 1.0
    # мелкая дыра внутри человека (блик) закрыта, большие области фона — нет
    holed = prob.copy()
    holed[300:306, 140:146] = 0
    assert cutout.person_mask(holed, points)[0][300:306, 140:146].all()


def test_outside_and_neighbours_and_stray():
    img, prob, points = _scene()
    p = prob.copy()
    p[5:40, 5:40] = 1.0  # пятно, не связанное с лицом
    p[:, :30] = np.maximum(p[:, :30], 0.9)  # поле за краем снимка (сегментация приняла за волосы)
    outside = np.zeros_like(p, np.uint8)
    outside[:, :30] = 1
    mask, _ = cutout.person_mask(p, points, outside=outside)
    assert mask[:, :30].max() == 0 and mask[10:35, 10:35].max() == 0


def test_neighbour_already_separated_keeps_own_hair():
    """Коллаж (лицо 28247): крупный сосед сбоку, модель сама отделила его как фон — свои волосы у края не
    отдаются соседу; сосед слит с человеком в одно пятно — делится по расстоянию до лиц."""
    img, prob, points = _scene()
    p = prob.copy()
    p[200:400, 230:262] = 0.95  # свои волосы ниже щеки, к краю кадра
    neighbour = (250.0, 60.0, 560.0, 380.0)  # лицо соседа больше своего, середина — за краем кадра справа
    kept = cutout.person_mask(p, points, neighbours=[neighbour], trim=False)[0]
    assert kept[260:330, 235:258].all()  # сосед в маску не попал — волосы свои
    merged = p.copy()
    merged[:, 262:] = 0.95  # модель слила соседа с человеком
    near = (262.0, 120.0, 420.0, 280.0)  # середина его лица в кадре — и в маске
    split = cutout.person_mask(merged, points, neighbours=[near], trim=False)[0]
    assert split[150:250, 285:].mean() < 0.2 and (split[cutout.oval_mask(p.shape, points) > 0] == 1).all()


def test_upside_down_face_gets_a_mask():
    """Перевёрнутый снимок: эллипс головы получал отрицательную высоту, OpenCV падал — версии на белом не было."""
    img, prob, points = _scene()
    flipped = points.copy()
    flipped[:, 1] = img.shape[0] - flipped[:, 1]  # подбородок выше лба
    assert not cutout.upright(flipped) and cutout.upright(points)
    neighbour = (10.0, 10.0, 60.0, 60.0)
    p = prob[::-1].copy()
    p[10:60, 10:60] = 0.95  # сосед слит с человеком — нужен эллипс своей головы
    mask = cutout.person_mask(p, flipped, neighbours=[neighbour], trim=True)[0]
    oval = cutout.oval_mask(p.shape, flipped)
    assert (mask[oval > 0] == 1).all() and 0 < mask.mean() < 1


def test_protocol_roundtrip_is_lossless():
    img, _, _ = _scene()
    assert np.array_equal(protocol.decode_image(protocol.png(img)), img)
    assert protocol.parse_color("#000") == (0, 0, 0) and protocol.parse_color("zzz") == (255, 255, 255)
    assert protocol.parse_color("#FF0000") == (0, 0, 255)  # BGR
    with pytest.raises(ValueError):
        protocol.parse_points([[1, 2]])
    with pytest.raises(ValueError):
        protocol.decode_image(b"not an image")


def test_weights_match_main_registry():
    """Сервис и основная программа знают одни и те же веса (адрес, sha256, размер)."""
    from parser.analysis import models as main_models

    spec = main_models.get_spec("birefnet_portrait")
    w = models.BIREFNET_PORTRAIT
    assert (spec.url, spec.sha256, spec.size, spec.license) == (w.url, w.sha256, w.size, w.license)
    assert spec.filename == "bgremove/" + w.filename


@pytest.fixture()
def service():
    img, prob, points = _scene()
    engine = FakeEngine(prob)
    cfg = Config({"BGREMOVE_API_KEYS": "key-a, key-b", "BGREMOVE_WORKERS": "2"})
    lines = []
    try:
        httpd = make_server(Service(engine, cfg), "127.0.0.1", 0, log=lines.append)
    except PermissionError:
        pytest.skip("песочница не даёт открыть порт")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield url, engine, lines, (img, prob, points)
    finally:
        httpd.shutdown()
        httpd.server_close()


def _post(url, body, headers):
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get("Content-Type")


def test_http_service_with_keys(service):
    url, engine, lines, (img, _, points) = service
    health = json.loads(urllib.request.urlopen(url + "/health", timeout=5).read())
    assert health["ok"] and health["model"] == "fake" and health["workers"] == 2
    # без ключа и с чужим ключом — нельзя
    body = json.dumps({"image": protocol.b64(protocol.png(img))}).encode()
    assert _post(url + "/v1/remove", body, {"Content-Type": "application/json"})[0] == 401
    assert _post(url + "/v1/remove", body, {"Content-Type": "application/json", "X-API-Key": "nope"})[0] == 401
    assert engine.calls == 0
    # клиент: маска того же размера; белый фон накладывается у клиента — пиксели человека те же
    mask, info = Client(url, "key-b").mask(img, points, neighbours=[(-80, 120, 20, 240)])
    assert mask.shape == img.shape[:2] and set(np.unique(mask)) <= {0, 1} and info["engine"]["model"] == "fake"
    out = cutout.compose(img, mask)
    assert np.array_equal(out[mask > 0], img[mask > 0])
    # JSON: и снимок на белом, и маска — PNG без потерь
    status, raw, _ = _post(url + "/v1/remove", json.dumps({"image": protocol.b64(protocol.png(img)),
                                                            "points": points.tolist(), "return": ["mask", "image"]}
                                                           ).encode(),
                           {"Content-Type": "application/json", "Authorization": "Bearer key-a"})
    data = json.loads(raw)
    white = protocol.decode_image(protocol.unb64(data["image"]))
    m = protocol.decode_mask(protocol.unb64(data["mask"])) > 0
    assert status == 200 and np.array_equal(white[m], img[m]) and (white[~m] == 255).all()
    assert data["metrics"]["person_untouched"]
    # картинка телом → PNG на белом; ?out=mask → маска; ?out=rgba → прозрачность по маске
    status, png, ctype = _post(url + "/v1/remove", protocol.png(img), {"Content-Type": "image/png",
                                                                        "Authorization": "Bearer key-a"})
    assert status == 200 and ctype == "image/png" and protocol.decode_image(png).shape == img.shape
    status, mpng, _ = _post(url + "/v1/remove?out=mask", protocol.png(img), {"Content-Type": "image/png",
                                                                             "X-API-Key": "key-a"})
    assert status == 200 and set(np.unique(cv2.imdecode(np.frombuffer(mpng, np.uint8), 0))) <= {0, 255}
    status, rgba, _ = _post(url + "/v1/remove?out=rgba", protocol.png(img), {"Content-Type": "image/png",
                                                                             "X-API-Key": "key-a"})
    four = cv2.imdecode(np.frombuffer(rgba, np.uint8), cv2.IMREAD_UNCHANGED)
    assert status == 200 and four.shape == (*img.shape[:2], 4) and set(np.unique(four[..., 3])) <= {0, 255}
    # плохой запрос — 400, сервис жив
    assert _post(url + "/v1/remove", b"{}", {"Content-Type": "application/json", "X-API-Key": "key-a"})[0] == 400
    assert json.loads(urllib.request.urlopen(url + "/health", timeout=5).read())["ok"]
    # в журнале — отпечаток ключа, не сам ключ
    assert lines and not any("key-a" in line or "key-b" in line for line in lines)


def test_client_reports_unreachable_service():
    with pytest.raises(ServiceError):
        Client("http://127.0.0.1:9", "k", timeout=2).health()


def test_server_refuses_to_start_without_keys():
    from bgremove.server import serve

    with pytest.raises(SystemExit):
        serve(Config({}), engine=FakeEngine(np.zeros((4, 4), np.float32)))


@pytest.mark.skipif(not models.present(directory=os.path.join(os.environ.get("PHOTO_PARSER_MODELS_DIR", "models"),
                                                              "bgremove")),
                    reason="нет весов BiRefNet-portrait (python -m scraper models download birefnet_portrait)")
def test_real_birefnet_on_synthetic_portrait():
    """Настоящая модель: на пёстром фоне — человек отделён, пиксели человека не изменены."""
    engine = Engine.load(os.path.join(os.environ.get("PHOTO_PARSER_MODELS_DIR", "models"), "bgremove"))
    img = np.full((512, 384, 3), 40, np.uint8)
    img[:, :, 1] = np.linspace(30, 220, 384, dtype=np.uint8)[None, :]  # фон — зелёный градиент
    cv2.ellipse(img, (192, 200), (90, 115), 0, 0, 360, (150, 175, 215), -1)  # голова
    cv2.ellipse(img, (192, 150), (100, 80), 0, 180, 360, (30, 30, 50), -1)  # волосы
    cv2.rectangle(img, (60, 330), (324, 512), (90, 60, 40), -1)  # плечи
    res = engine.remove(img)
    m = res.mask > 0
    assert res.metrics["person_untouched"] and np.array_equal(res.image[m], img[m])
    assert m[200, 192] and not m[20, 20]  # лицо — человек, угол — фон
