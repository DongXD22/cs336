import logging

from .adapters import run_identify_language
from .common import FIXTURES_PATH

logger = logging.getLogger(__name__)


def test_identify_language_english():
    moby_expected_path = FIXTURES_PATH / "moby_extracted.txt"
    with open(moby_expected_path) as f:
        moby_expected_text = f.read()
    predicted_language, score = run_identify_language(moby_expected_text)
    # TODO: 可能需要根据你的
    # 语言识别系统的返回值修改下面的检查。
    assert predicted_language == "en"
    assert isinstance(score, float)
    assert score > 0


def test_identify_language_chinese_simplified():
    predicted_language, score = run_identify_language("欢迎来到我们的网站")
    # TODO: 可能需要根据你的
    # 语言识别系统的返回值修改下面的检查。
    assert predicted_language == "zh"
    assert isinstance(score, float)
    assert score > 0
