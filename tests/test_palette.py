"""Light workspace, selected-state and disabled-state regressions."""
import unittest

from desktop import components as ui
from test_ui import TkSession


def luminance(code):
    def linear(i):
        x = int(code[i:i+2], 16) / 255
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    return sum(linear(i) * weight for i, weight in ((1, .2126), (3, .7152), (5, .0722)))


class TestReadability(unittest.TestCase):
    def test_workspace_foregrounds(self):
        for bg in (ui.BG, ui.PANEL, ui.SOFT, ui.STAGE, ui.HEADER, ui.DEEP):
            self.assertGreater(luminance(bg), .78)
            for fg in (ui.TEXT, ui.SUB, ui.ACCENT, ui.BLUE, ui.WARN, ui.RED, ui.GOOD):
                with self.subTest(bg=bg, fg=fg):
                    self.assertGreaterEqual((luminance(bg) + .05) / (luminance(fg) + .05), 4.5)
        for bg in (ui.PRIMARY, ui.PRESSED):
            self.assertGreaterEqual((luminance(ui.INK) + .05) / (luminance(bg) + .05), 4.5)


class TestButtons(TkSession):
    def test_selection_changes_during_disabled_period(self):
        button = ui.button(self.s.welcome, "示例", lambda: None, "subtle", icon="import")
        for selected in (True, False, True):
            ui.enabled(button, False)
            ui.selected(button, selected)
            ui.enabled(button, True)
            bg, fg, hover = button._gnm_colors
            self.assertEqual(fg, ui.ACCENT if selected else ui.SUB)
            self.assertEqual((button["bg"], button["fg"]), (bg, fg))
            self.assertEqual((button["activebackground"], button["activeforeground"]), (hover, fg))
            self.assertEqual(str(button["image"]), str(ui.glyph(button, "import", fg)))
