"""Exercise the author panel offline, without launching browsers or writing to the clipboard."""
import tkinter as tk
from unittest.mock import Mock, call, patch
from urllib.parse import urlsplit

from desktop import credits
from test_ui import TkSession, descendants, invoke


EXPECTED = (
    ("B站", "https://space.bilibili.com/385085361"),
    ("Youtube", "https://www.youtube.com/@T8star-Aix/"),
    ("API", "https://api.seedance.nz/sign-up?aff=5f4w"),
    ("免费画廊", "https://www.openzhenzhen.com"),
    ("在线AI应用", "https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121"),
    ("ComfyUI整合包", "https://pan.quark.cn/s/264edb7e36bd"),
    ("huggingface", "https://huggingface.co/t8star"),
)


class TestCredits(TkSession):
    def setUp(self):
        super().setUp()
        self.launch = self.stack.enter_context(patch.object(credits.webbrowser, "open_new_tab", return_value=True))
        self.clear = self.stack.enter_context(patch.object(tk.Misc, "clipboard_clear", new=Mock()))
        self.copy = self.stack.enter_context(patch.object(tk.Misc, "clipboard_append", new=Mock()))
        self.updates = self.stack.enter_context(patch.object(self.s, "updates", create=True))

    def panel(self):
        self.s.credits_button.invoke()
        pop = self.popup()
        self.assertIs(self.root.grab_current(), pop)
        return pop

    def test_exact_links_and_separate_actions(self):
        self.assertEqual(credits.AUTHOR, "By:T8star")
        self.assertEqual(credits.LINKS, EXPECTED)
        pop = self.panel()
        address, = descendants(pop, tk.Entry)
        self.assertEqual(str(address["state"]), "readonly")
        buttons = list(descendants(pop, tk.Button))
        copies = [b for b in buttons if b["text"].strip() == "复制链接"]
        self.assertEqual(len(copies), len(EXPECTED))
        for name, url in EXPECTED:
            host = next(w for w in descendants(pop, tk.Label) if w["text"] == urlsplit(url).hostname)
            host.event_generate("<Enter>")
            self.assertEqual(address.get(), url)
            button = next(b for b in buttons if b["text"].strip() == name)
            for key in ("<space>", "<Return>", "<Control-c>", "<Right>", "<Down>", "<Up>"):
                self.assertTrue(button.bind(key), (key, name))
        self.launch.assert_not_called()
        self.clear.assert_not_called()
        self.copy.assert_not_called()
        for button, (_, url) in zip(copies, EXPECTED):
            button.invoke()
            self.assertEqual(address.get(), url)
        self.launch.assert_not_called()
        calls = [call(url) for _, url in EXPECTED]
        self.assertEqual(self.copy.call_args_list, calls)
        self.assertEqual(self.clear.call_count, len(calls))
        for name, url in EXPECTED:
            invoke(pop, name)
            self.assertEqual(address.get(), url)
        self.assertEqual(self.launch.call_args_list, calls)
        self.assertEqual(self.copy.call_args_list, calls)
        self.updates.assert_not_called()
        invoke(pop, "关闭")
        self.assertIsNone(self.root.grab_current())

    def test_failed_launch_and_busy_clipboard_are_recoverable(self):
        pop = self.panel()
        status, = [label for label in descendants(pop, tk.Label) if label["textvariable"]]
        address, = descendants(pop, tk.Entry)
        self.launch.side_effect = [False, OSError(), credits.webbrowser.Error(), True]
        for _ in range(3):
            invoke(pop, "API")
            self.assertIn("浏览器未打开", status["text"])
        self.copy.side_effect = tk.TclError("clipboard busy")
        invoke(pop, "复制链接")
        self.assertIn("手动复制", status["text"])
        self.assertEqual(address.get(), EXPECTED[0][1])
        self.assertTrue(address.selection_present())
        self.copy.side_effect = None
        invoke(pop, "复制链接")
        self.assertIn("已复制", status["text"])
        invoke(pop, "免费画廊")
        self.assertIn("免费画廊", status["text"])
        self.assertIs(self.root.grab_current(), pop)

    def test_help_transfers_modal_before_update(self):
        self.s.help()
        guide = self.popup()
        invoke(guide, "By:T8star")
        panel = self.popup()
        self.assertFalse(guide.winfo_exists())
        self.assertIs(self.root.grab_current(), panel)
        self.updates.assert_not_called()
        observed = []
        self.updates.side_effect = lambda: observed.append((panel.winfo_exists(), self.root.grab_current()))
        invoke(panel, "软件更新")
        self.updates.assert_called_once_with()
        self.assertEqual(observed, [(0, None)])
        self.launch.assert_not_called()
        self.clear.assert_not_called()

    def test_toolbar_is_available_at_minimum_width_and_respects_busy_state(self):
        author = self.s.credits_button
        self.assertEqual(author["text"].strip(), "By:T8star")
        bar = self.s.import_options.master
        width, height = self.root.minsize()
        for size in (width, width + 380, width):
            self.root.geometry(f"{size}x{height}+0+0")
            self.wait()
            for button in descendants(bar, tk.Button):
                self.assertTrue(button.winfo_ismapped(), button["text"])
                self.assertGreaterEqual(button.winfo_width(), button.winfo_reqwidth(), button["text"])
        self.s.lock_inputs(True)
        self.assertEqual(str(author["state"]), "disabled")
        author.invoke()
        self.assertIsNone(self.root.grab_current())
        self.s.lock_inputs(False)
        self.panel()
