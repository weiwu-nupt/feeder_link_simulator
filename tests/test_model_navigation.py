"""Loaded waveform models open in their embedded channel editors."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "windows" if os.name == "nt" else "offscreen")

import time
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from constellation_sim.ui.main_window import MainWindow
from link_sim.algorithm.device_models import DeviceModel, from_pa
from link_sim.algorithm.pa_simulation_core import PAModel
from link_sim.algorithm.waveform_chain import Stage, model_to_dict
from link_sim.ui.device_model_bindings import capture_device
from link_sim.ui.workspace import ChannelWorkspace
from test_adda_noise_ui import device
from test_filter_inverse import lowpass
from waveform_fixtures import rrc_model


class ModelNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait_for(self, predicate):
        deadline = time.monotonic()+15
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertTrue(predicate())

    def test_right_click_loaded_node_opens_matching_editor_and_drag_still_pans(self):
        window = MainWindow(load_map=False)
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        wrapper = window.view_tabs._stack.widget(window._workspace_groups["simulation"][2])
        wrapper.ensure_loaded()
        self.assertTrue(wrapper.loaded)
        workspace = wrapper.dialog
        model = lowpass()
        try:
            window._switch_primary_workspace("simulation", 2, True)
            window.show()
            self.app.processEvents()
            node = next(n for n in workspace.graph.all_nodes() if n.KIND == "lowpass")
            node.set_property("device_model", model_to_dict(model))
            viewer = workspace.graph.viewer()
            viewer.reset_zoom()
            viewer.centerOn(node.view)
            self.app.processEvents()
            point = viewer.mapFromScene(node.view.mapToScene(72., 72.))
            with patch.object(workspace.model_context_menu, "popup") as popup:
                before = viewer.scene_rect()[:]
                QTest.mousePress(viewer.viewport(), Qt.MouseButton.RightButton, pos=point)
                QTest.mouseMove(viewer.viewport(), point+QPoint(60, 20))
                QTest.mouseRelease(viewer.viewport(), Qt.MouseButton.RightButton, pos=point+QPoint(60, 20))
                popup.assert_not_called()
                self.assertNotEqual(before[:2], viewer.scene_rect()[:2])
                point = viewer.mapFromScene(node.view.mapToScene(72., 72.))
                QTest.mouseClick(viewer.viewport(), Qt.MouseButton.RightButton, pos=point)
                popup.assert_called_once()
                [action] = workspace.model_context_menu.actions()
                self.assertEqual(action.text(), "跳转到信道仿真")
                with patch("PySide6.QtWidgets.QMessageBox.warning", side_effect=AssertionError):
                    action.trigger()
                    channel = window.view_tabs._stack.widget(window._workspace_groups["simulation"][0])
                    page = channel.model_pages["filter"]
                    self.wait_for(lambda: page.loaded and "filter" not in channel.requested_models)
            self.assertEqual(window._active_primary_workspace, "simulation")
            self.assertEqual(window.view_tabs.currentIndex(), window._workspace_groups["simulation"][0])
            self.assertTrue(window._secondary_workspace_buttons["simulation"][0].isChecked())
            self.assertTrue(window.constellation_toolbar.isHidden())
            self.assertEqual(capture_device(page.dialog).parameters, model.parameters)
            self.assertEqual(capture_device(page.dialog).name, model.name)
            self.assertEqual(node.get_property("device_model"), model_to_dict(model))
            source = next(n for n in workspace.graph.all_nodes() if n.KIND == "frame_source")
            with patch.object(workspace.model_context_menu, "popup") as popup:
                workspace.show_model_context_menu(source.id, point)
                popup.assert_not_called()
                self.assertEqual(workspace.model_context_menu.actions(), [])
        finally:
            window.close()
            window.deleteLater()
            self.app.processEvents()

    def test_model_types_open_correct_subtabs_and_latest_pending_model_wins(self):
        channel = ChannelWorkspace()
        try:
            first, latest = lowpass(), lowpass((.8, .2))
            first.name, latest.name = "第一个模型", "当前模型"
            with patch("PySide6.QtWidgets.QMessageBox.warning", side_effect=AssertionError):
                channel.open_model(first)
                channel.open_model(latest)
                page = channel.model_pages["filter"]
                self.wait_for(lambda: page.loaded and not channel.requested_models)
                self.assertEqual(capture_device(page.dialog).name, latest.name)
                np.testing.assert_array_equal(capture_device(page.dialog).arrays["b"], latest.arrays["h"])
                page.dialog.tabs.setCurrentIndex(1)

                pa = from_pa(PAModel([[1.2]], "memPoly", 1, sample_rate=100e6), "功放模型")
                dpd = from_pa(PAModel([[1.]], "memPoly", 1, sample_rate=100e6,
                                      role="predistorter", fit_info=dict(gainReal=1., gainImag=0., paSignature="test")),
                              "预失真模型")
                mixer = DeviceModel("mixer", dict(fs=10e6, sim_time=.001, f_if_in=1e6,
                    anchors=[[1e3, -60.], [1e5, -100.]]), name="混频器模型").validated()
                noise = DeviceModel("noise", dict(fs=100e6, density_dbfs_hz=-145., seed=2025),
                                    name="底噪模型").validated()
                for model, kind, subtab in ((rrc_model(), "filter", 0), (pa, "pa", 1),
                                            (dpd, "pa", 2), (mixer, "mixer", 0),
                                            (device(), "adda", None), (noise, "noise", None)):
                    with self.subTest(kind=model.kind):
                        channel.open_model(model)
                        page = channel.model_pages[kind]
                        self.wait_for(lambda: page.loaded and kind not in channel.requested_models)
                        self.assertIs(channel.tabs.currentWidget(), page)
                        snapshot = capture_device(page.dialog)
                        self.assertEqual(snapshot.parameters, model.parameters)
                        self.assertEqual(snapshot.name, model.name)
                        if subtab is not None:
                            self.assertEqual(page.dialog.tabs.currentIndex(), subtab)
        finally:
            channel.close()
            channel.deleteLater()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
