"""Exercise Streamlit reruns without model weights or a running browser."""
import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest


def test_dashboard_empty_state():
    app = AppTest.from_file(Path("app.py").resolve(), default_timeout=60).run()
    assert not app.exception
    assert any("No trained model" in item.value for item in app.warning)
    assert len(app.tabs) == 3


@pytest.mark.parametrize("content", [b"invalid image", b""])
def test_dashboard_rejects_invalid_upload(monkeypatch, content):
    import streamlit as st
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: io.BytesIO(content))
    app = AppTest.from_file(Path("app.py").resolve(), default_timeout=60).run()
    assert not app.exception
    assert any("could not be decoded" in item.value for item in app.error)


def test_dashboard_clears_stale_results_and_updates_overlay(monkeypatch, tmp_path):
    import streamlit as st
    import src.predict as prediction
    import app as dashboard
    import yaml

    config = yaml.safe_load(Path("config.yaml").read_text())
    config["training"]["checkpoint_dir"] = str(tmp_path)
    (tmp_path / "test.pth").write_bytes(b"test placeholder")
    image = np.full((10, 12, 3), 100, dtype=np.uint8)
    _, encoded = cv2.imencode(".png", image)
    upload = io.BytesIO(encoded.tobytes())
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    monkeypatch.setattr(dashboard, "load_config", lambda: config)
    monkeypatch.setattr(dashboard, "load_model_cached", lambda *args: object())
    def predict(*args):
        return {"original_image": image, "predicted_mask": np.zeros((10, 12), np.uint8),
                "overlay": image.copy(), "class_pixel_counts": {"Urban/Impervious": 120},
                "class_area_pct": {"Urban/Impervious": 100}}
    monkeypatch.setattr(dashboard, "predict_image", predict)
    overlays = []
    real_overlay = prediction.generate_overlay
    def capture(*args):
        result = real_overlay(*args)
        overlays.append(result.copy())
        return result
    monkeypatch.setattr(dashboard, "generate_overlay", capture)
    app = AppTest.from_string("import app; app.main()", default_timeout=60).run()
    app.button[0].click().run()
    assert not app.exception
    assert "result" in app.session_state
    baseline = overlays[-1]
    app.slider[0].set_value(0.9).run()
    assert not np.array_equal(overlays[-1], baseline)
    app.checkbox[0].uncheck().run()
    np.testing.assert_array_equal(overlays[-1], image)
    app.number_input[0].set_value(1.0).run()
    assert "result" not in app.session_state
    app.button[0].click().run()
    assert "result" in app.session_state
    (tmp_path / "test.pth").write_bytes(b"updated checkpoint placeholder")
    app.run()
    assert "result" not in app.session_state
    app.button[0].click().run()
    assert "result" in app.session_state
    upload.seek(0)
    upload.truncate()
    _, changed = cv2.imencode(".png", image + 1)
    upload.write(changed.tobytes())
    app.run()
    assert not app.exception
    assert "result" not in app.session_state
