"""Synthetic unit tests for Russian word stress formatting and preprocessing."""

from seriesdub import speech


def test_format_silero_stress_converts_vowels_and_keeps_yo_and_plus():
    raw = "Сто+ит з+амок на гор+е, а на двер+и вис+ит зам+ок."
    assert (
        speech.format_silero_stress(raw)
        == "Стои\u0301т за\u0301мок на горе\u0301, а на двери\u0301 виси\u0301т замо\u0301к."
    )

    with_yo_and_numbers = "Л+ёва позвон+ил на +7 999, +ёлка и 2 + 2."
    assert speech.format_silero_stress(with_yo_and_numbers) == (
        "Лёва позвони\u0301л на +7 999, ёлка и 2 + 2."
    )


def test_stress_russian_passes_flags_and_ignores_existing_stress(monkeypatch):
    seen = {}

    def fake_accentor(text, *, stress_single_vowel=True, words_to_ignore=None):
        seen["stress_single_vowel"] = stress_single_vowel
        seen["words_to_ignore"] = words_to_ignore
        return text.replace("слова", "слов+а")

    monkeypatch.setattr(speech, "_ru_accentor", lambda: fake_accentor)
    out = speech.stress_russian("за\u0301мок и слова")
    assert out == "за\u0301мок и слова\u0301"
    assert seen["stress_single_vowel"] is False
    assert seen["words_to_ignore"] == ["за\u0301мок"]


def test_stress_russian_skips_non_cyrillic_or_missing_model(monkeypatch):
    called = False

    def boom():
        nonlocal called
        called = True

    monkeypatch.setattr(speech, "_ru_accentor", boom)
    assert speech.stress_russian("Hello 123") == "Hello 123"
    assert not called

    monkeypatch.setattr(speech, "_ru_accentor", lambda: None)
    assert speech.stress_russian("Привет мир") == "Привет мир"


def test_stress_given_in_the_text_wins(monkeypatch):
    def second_guess(text, **_):
        return text.replace("мо\u0301рковь", "мо\u0301рк+овь").replace("вода", "вод+а")

    monkeypatch.setattr(speech, "_ru_accentor", lambda: second_guess)
    assert speech.stress_russian("вода, мо\u0301рковь.") == "вода\u0301, мо\u0301рковь."
