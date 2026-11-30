"""Navigation text and panel widths must survive show, resize and page switches."""

import os
# Qt WebEngine in the main window needs the Windows platform plugin for clean
# teardown; the pure Qt waveform tests can still run offscreen independently.
os.environ.setdefault("QT_QPA_PLATFORM", "windows" if os.name == "nt" else "offscreen")

import unittest

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from constellation_sim.ui.main_window import MainWindow


class NavigationLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.window = MainWindow()

    @classmethod
    def tearDownClass(cls):
        cls.window.close()
        cls.window.deleteLater()
        cls.app.processEvents()

    def test_expanded_navigation_survives_window_layout_enforcement(self):
        w = self.window
        w._switch_primary_workspace("simulation", 0, True)
        self.app.processEvents()
        for width in (1000, 1500):
            w.resize(width, 850)
            w._enforce_splitter_layout()
            self.app.processEvents()
            self.assertEqual(w.project_panel.width(), w.project_rail.width())
            self.assertEqual(w.project_rail.width(), 168)
        for button in w.project_buttons + w._secondary_workspace_buttons["simulation"]:
            self.assertEqual(button.toolButtonStyle(), Qt.ToolButtonStyle.ToolButtonTextOnly)
            self.assertLessEqual(button.sizeHint().width(), button.width())

    def test_collapsing_and_closing_drawer_preserves_active_workspace(self):
        w = self.window
        w._switch_primary_workspace("simulation", 0, True)
        w._set_project_drawer(True)
        self.assertGreater(w.project_panel.width(), w.project_rail.width())
        w._switch_primary_workspace("simulation", 1, True)
        self.app.processEvents()
        self.assertFalse(w._drawer_expanded(w.project_panel))
        self.assertEqual(w.project_panel.width(), 168)
        self.assertTrue(w.project_buttons[1].isChecked())
        w._set_secondary_navigation(False)
        w._enforce_splitter_layout()
        self.app.processEvents()
        self.assertEqual(w.project_rail.width(), 48)
        self.assertEqual(w.project_panel.width(), 48)
        for button in w.project_buttons:
            self.assertEqual(button.toolButtonStyle(), Qt.ToolButtonStyle.ToolButtonTextOnly)
            self.assertEqual(len(button.text().splitlines()), 4)

    def test_fullscreen_can_be_toggled_with_f11_and_exited_with_escape(self):
        w = self.window
        w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        try:
            w.showFullScreen()
            w.activateWindow()
            self.app.setActiveWindow(w)
            w.setFocus()
            self.app.processEvents()
            self.assertTrue(w.isFullScreen())
            self.assertTrue(w.fullscreen_action.isChecked())
            QTest.keyClick(w, Qt.Key.Key_F11)
            self.app.processEvents()
            self.assertFalse(w.isFullScreen())
            self.assertTrue(w.isMaximized())
            QTest.keyClick(w, Qt.Key.Key_F11)
            self.app.processEvents()
            self.assertTrue(w.isFullScreen())
            QTest.keyClick(w, Qt.Key.Key_Escape)
            self.app.processEvents()
            self.assertFalse(w.isFullScreen())
            self.assertTrue(w.isMaximized())
        finally:
            w.showNormal()
            w.hide()

    def test_evaluation_charts_scroll_without_increasing_main_window_height(self):
        w = self.window
        w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        try:
            w.showNormal()
            w.resize(1536, 600)
            w._switch_primary_workspace("calculation", 1, True)
            self.app.processEvents()
            self.assertEqual(w.height(), 600)
            self.assertLess(w.minimumSizeHint().height(), 600)
            w._switch_primary_workspace("constellation", 0, True)
            w.planning_tabs.setCurrentIndex(3)
            charts = w.planning_evaluation.chart_tabs
            charts.setTabVisible(w.planning_evaluation.priority_tab_index, True)
            for index in range(charts.count()):
                charts.setCurrentIndex(index)
                self.app.processEvents()
                self.assertEqual(w.height(), 600)
                scroll = charts.currentWidget()
                self.assertTrue(scroll.widgetResizable())
                self.assertGreater(scroll.verticalScrollBar().maximum(), 0)
        finally:
            w.hide()

    def test_simulation_toolbar_belongs_only_to_constellation_workspace(self):
        w = self.window
        w.hide()
        toolbar = w.constellation_toolbar
        self.assertIs(toolbar.parentWidget(), w.view_tabs)
        self.assertEqual(w.toolBarArea(toolbar), Qt.ToolBarArea.NoToolBarArea)
        self.assertFalse(toolbar.isMovable())
        for key, indexes in w._workspace_groups.items():
            for local_index, page_index in enumerate(indexes):
                w._switch_primary_workspace(key, local_index, True)
                self.assertEqual(toolbar.isHidden(), key != "constellation")
        # Direct changes to the central page must also update the command row.
        for key in ("constellation", "calculation", "simulation", "constellation"):
            w.view_tabs.setCurrentIndex(w._workspace_groups[key][0])
            self.assertEqual(toolbar.isHidden(), key != "constellation")
        w._switch_primary_workspace("constellation", 0, True)


if __name__ == "__main__":
    unittest.main()
