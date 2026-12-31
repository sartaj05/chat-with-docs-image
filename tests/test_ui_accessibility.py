from chat_with_docs.ui_theme import ACCESSIBILITY_CSS


def test_accessibility_css_covers_focus_motion_and_forced_colors():
    assert ":focus-visible" in ACCESSIBILITY_CSS
    assert "prefers-reduced-motion" in ACCESSIBILITY_CSS
    assert "forced-colors" in ACCESSIBILITY_CSS
