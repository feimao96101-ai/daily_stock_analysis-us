"""[美股定制] 中文问句中的小写美股代码识别。"""
import pytest

from src.agent.orchestrator import _extract_stock_code
from src.agent.stock_scope import extract_stock_codes


@pytest.mark.parametrize(
    "text, expected",
    [
        ("nvda 现在能买吗", ["NVDA"]),
        ("aapl和msft哪个好", ["AAPL", "MSFT"]),
        ("tsla 怎么样", ["TSLA"]),
        ("brk.b 估值", ["BRK.B"]),
    ],
)
def test_lowercase_us_ticker_with_chinese_intent(text, expected):
    assert extract_stock_codes(text) == expected
    assert _extract_stock_code(text) == expected[0]


@pytest.mark.parametrize("text", ["hello 你好", "ok 谢谢", "今天天气怎么样", "用 macd 怎么看"])
def test_plain_words_are_not_tickers(text):
    assert extract_stock_codes(text) == []
    assert _extract_stock_code(text) == ""
