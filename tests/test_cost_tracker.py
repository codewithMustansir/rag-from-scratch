#this file contains unit tests for the cost_tracker module, specifically testing the calculate_cost_usd function.
import pytest
from src.cost_tracker import calculate_cost_usd

def test_calculate_gemini_flash_lite_cost():
    # 2,000 input and 200 output tokens at $0.30/$2.50 per million.
    assert calculate_cost_usd(2000, 200) == pytest.approx(0.0011)

def test_cost_rejects_negative_tokens():
    with pytest.raises(ValueError):
        calculate_cost_usd(-1, 10)
