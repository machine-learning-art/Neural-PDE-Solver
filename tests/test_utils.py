import unittest
import os
import json
import torch
import numpy as np
from src.utils.geometry import RectangularDomain, load_config, _deep_update
from src.utils.metrics import relative_l2_error, print_metrics_table
from src.utils.viz import Visualizer


class TestUtils(unittest.TestCase):

    def test_rectangular_domain_2d(self):
        dom = RectangularDomain([0.0, 2.0], [-1.0, 1.0])
        self.assertEqual(dom.dim, 2)
        self.assertAlmostEqual(dom.volume(), 4.0)

        pts = dom.get_boundary_points(20)
        self.assertIn("left", pts)
        self.assertIn("right", pts)
        self.assertIn("bottom", pts)
        self.assertIn("top", pts)
        self.assertEqual(pts["left"].shape, (20, 2))

        bc_no_slip = dom.get_boundary_conditions_no_slip(pts)
        self.assertEqual(bc_no_slip["left"]["values"].shape, (20, 2))
        self.assertTrue((bc_no_slip["left"]["values"] == 0.0).all())

        combined = dom.combine_boundary_conditions(bc_no_slip)
        self.assertEqual(combined["points"].shape, (80, 2))
        self.assertEqual(combined["values"].shape, (80, 2))

    def test_rectangular_domain_time_dependent(self):
        dom = RectangularDomain([0.0, 1.0], [0.0, 1.0], t_range=[0.0, 0.5])
        self.assertEqual(dom.dim, 3)
        self.assertAlmostEqual(dom.volume(), 0.5)

        ic = dom.get_initial_condition_zeros(30)
        self.assertEqual(ic["points"].shape, (30, 3))
        self.assertEqual(ic["values"].shape, (30, 3))
        # Initial time t should be 0.0
        self.assertTrue((ic["points"][:, 2] == 0.0).all())

    def test_config_inheritance(self):
        base_dict = {"training": {"lr": 1e-3, "epochs": 100}, "physics": {"nu": 0.01}}
        child_dict = {"_base": "base.json", "training": {"lr": 5e-4}}

        os.makedirs("test_tmp_conf", exist_ok=True)
        base_path = "test_tmp_conf/base.json"
        child_path = "test_tmp_conf/child.json"

        with open(base_path, "w") as f:
            json.dump(base_dict, f)
        with open(child_path, "w") as f:
            json.dump(child_dict, f)

        loaded = load_config(child_path)
        self.assertEqual(loaded["training"]["lr"], 5e-4)
        self.assertEqual(loaded["training"]["epochs"], 100)
        self.assertEqual(loaded["physics"]["nu"], 0.01)

        os.remove(child_path)
        os.remove(base_path)
        os.rmdir("test_tmp_conf")

    def test_relative_l2_error(self):
        y_true = torch.tensor([[1.0], [2.0], [3.0]])
        y_pred = torch.tensor([[1.1], [2.0], [2.9]])
        err = relative_l2_error(y_pred, y_true)
        self.assertIsInstance(err, float)
        self.assertLess(err, 0.1)

    def test_visualizer_numpy_save(self):
        os.makedirs("test_tmp_viz", exist_ok=True)
        viz = Visualizer(output_dir="test_tmp_viz")
        x = np.linspace(0, 1, 10)
        y = np.linspace(0, 1, 10)
        u = np.zeros((10, 10))
        v = np.zeros((10, 10))
        p = np.zeros((10, 10))
        viz.save_solution_numpy(x, y, u, v, p, filename="test_sol.npz")
        self.assertTrue(os.path.exists("test_tmp_viz/test_sol.npz"))

        os.remove("test_tmp_viz/test_sol.npz")
        os.rmdir("test_tmp_viz")


if __name__ == "__main__":
    unittest.main()
