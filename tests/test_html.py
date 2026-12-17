from email.message import EmailMessage
from unittest.mock import patch
import pytest
from src.html_analyzer import analyze_html
from src.pipeline import EmailAnalysisPipeline, ImageAnalysisResult
from src.config import Settings


@pytest.fixture(scope="module")
def pipe():
    return EmailAnalysisPipeline(Settings(method="features", enable_images=False))


@pytest.mark.parametrize("source,expected", [
    ("Встреча в <b>пятницу</b>.", "Встреча в пятницу."),
    ("<span>при</span>вет", "привет"),
    ("<div>А<br>Б</div><p>В</p>", "А\nБ\nВ"),
    ("А <span hidden>Б</span> В", "А В"),
    ("<style>.x{display:none}</style><p class=x>А</p>Б", "Б"),
    ("<template><b>А</b></template>Б", "Б"),
])
def test_visible(source, expected):
    assert analyze_html(source).visible_text == expected


def test_formatting(pipe):
    a = pipe.analyze_direct_text(html_content="<p>Встреча в пятницу.</p>")
    b = pipe.analyze_direct_text(html_content="<p>Встреча в <b>пятницу</b>.</p>")
    assert a.text_ai_probability == b.text_ai_probability
    assert a.sentence_scores == b.sentence_scores


def test_report(pipe):
    h = '<meta http-equiv="refresh"><img><script></script><a>А</a><p hidden>Б</p>'
    d = pipe.analyze_direct_text(html_content=h).to_dict()["html_signals"]
    assert all(d[k] == 1 for k in ("images_count","scripts_count","links_total","meta_refresh_count"))
    assert d["hidden_reasons"] and d["hidden_texts"] == ["Б"]


def test_no_text(pipe):
    assert pipe.analyze_direct_text(html_content="<img>").assessment_status == "insufficient_data"


def test_image_only(pipe, tmp_path):
    msg = EmailMessage()
    msg.add_attachment(b"test", maintype="image", subtype="png", filename="a.png")
    path = tmp_path / "image.eml"
    path.write_bytes(msg.as_bytes())
    r = pipe.analyze_email(path)
    assert r.images and r.assessment_status == "insufficient_data"
    with patch.object(pipe, "_analyze_images", return_value=[ImageAnalysisResult("a.png", .8, True)]):
        assert pipe.analyze_email(path).overall_ai_index == .8


def test_subject(pipe):
    r = pipe.analyze_direct_text(subject="Встреча завтра")
    assert r.overall_ai_index == pipe.detector.score("Встреча завтра").prob
