from chat_with_docs.ui_theme import RESPONSIVE_CSS, theme_css


def test_theme_css_has_dark_override_and_responsive_mobile_rules():
    assert "#0f172a" in theme_css("dark")
    assert "color-scheme: light" in theme_css("light")
    assert "max-width: 768px" in RESPONSIVE_CSS
    assert "width: 100%" in RESPONSIVE_CSS
