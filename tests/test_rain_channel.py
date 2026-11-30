"""Rain curves must pass scalar rain rate, polarization and latitude correctly."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "windows" if os.name == "nt" else "offscreen")

import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from link_budget.algorithm import channel_model, rain_attenuation


class RainChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_core_entry_points_pass_reference_rain_rate_and_polarization(self):
        parameters = dict(freq_ghz=39., elevation_deg=18., polarization_deg=0.,
                          rain_height_km=4.8, R001=72., lat=-12., station_alt_km=.5)
        original = rain_attenuation.calc_effective_path_length
        with patch.object(rain_attenuation, "calc_effective_path_length", wraps=original) as path:
            result = rain_attenuation.compute_rain_attenuation(rain_rate=[72.], **parameters)
            statistics = rain_attenuation.compute_rain_statistics(**parameters)
        self.assertEqual(path.call_count, 2)
        for call in path.call_args_list:
            self.assertEqual(call.args, ())
            self.assertEqual(call.kwargs["R001"], 72.)
            self.assertEqual(call.kwargs["polarization_deg"], 0.)
            self.assertEqual(call.kwargs["lat"], -12.)
            self.assertEqual(call.kwargs["freq_ghz"], 39.)
        self.assertAlmostEqual(statistics.A_p_vals[1], result.A_rain[0], places=4)
        direct = original(4.8, .5, 18., 72., 0., lat=-12., freq_ghz=39.)
        self.assertAlmostEqual(result.L_eff[0], direct)

    def test_city_and_custom_columns_preserve_polarization_and_latitude(self):
        stats = rain_attenuation.compute_rain_statistics(39., 18., 0., 4.8, 72., -12., .5)
        values = {"工作频率": "39", "地面站仰角": "18", "极化倾角": "0", "地面站海拔": "0.5"}
        original = channel_model.calc_effective_path_length
        with patch.object(channel_model, "calc_effective_path_length", wraps=original) as path:
            city = channel_model.calc_city_columns(values, stats)
            custom = channel_model.calc_custom_column(values, 72., 4.8, -12., 72.)
        for call in path.call_args_list:
            self.assertEqual(call.kwargs["R001"], 72.)
            self.assertEqual(call.kwargs["polarization_deg"], 0.)
            self.assertEqual(call.kwargs["lat"], -12.)
        self.assertEqual(city[1]["有效路径长度"], custom["有效路径长度"])

    def test_rain_frequency_button_plots_curve_and_center_annotation(self):
        editor = channel_model.ChannelTableWidget()
        try:
            editor._show_rain_freq()
            dialog, = editor.findChildren(channel_model.RainFreqDialog)
            dialog.e_tau.setText("0")
            dialog._plot()
            ax, = dialog.canvas.figure.axes
            frequencies, losses = ax.lines[0].get_data()
            self.assertEqual(len(frequencies), 300)
            self.assertTrue(np.all(np.isfinite(losses)))
            for i in (0, 149, 299):
                expected = rain_attenuation.compute_rain_attenuation(
                    freq_ghz=frequencies[i], rain_rate=30., rain_height_km=4.,
                    elevation_deg=10., polarization_deg=0., R001=30.)
                self.assertAlmostEqual(losses[i], expected.A_rain[0])
            center = rain_attenuation.rain_attenuation_db(39., 30., 4., 10.,
                                                       polarization_deg=0., R001=30.)
            self.assertEqual(ax.texts[0].get_text(), f"A(fc)={center:.3f} dB")
            dialog.close()
        finally:
            editor.close()
            editor.deleteLater()
            self.app.processEvents()

    def test_city_rain_plot_uses_scalar_rates_and_city_latitude(self):
        stats = rain_attenuation.compute_rain_statistics(39., 10., 45., 4., 72., -12.)
        dialog = channel_model.RainPlotDialog(stats)
        try:
            rates, losses = dialog.canvas.figure.axes[0].lines[0].get_data()
            self.assertEqual(len(rates), 200)
            self.assertTrue(np.all(np.isfinite(losses)))
            expected = rain_attenuation.rain_attenuation_db(
                stats.freq_ghz, rates[100], stats.rain_height_km, stats.elevation_deg,
                R001=rates[100], lat=stats.lat)
            self.assertAlmostEqual(losses[100], expected)
        finally:
            dialog.close()
            dialog.deleteLater()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
