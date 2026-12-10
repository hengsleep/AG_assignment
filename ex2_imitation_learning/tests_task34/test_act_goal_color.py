import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from magni_il.policies.act.goals import color_index, emphasize_target


class GoalColorTest(unittest.TestCase):
    def test_instruction_requires_one_unambiguous_color(self):
        self.assertEqual(color_index("Navigate to the BLUE flag."), 2)
        for ambiguous in ("go forward", "red or yellow", "reddish"):
            with self.assertRaises(ValueError):
                color_index(ambiguous)

    def test_shared_view_switches_target_without_moving_obstacles(self):
        # Image columns contain a red flag, a blue flag and a gray obstacle.
        image = torch.tensor([[[[1., 0., .4]], [[0., 0., .4]], [[0., 1., .4]]]])
        batch = image.expand(2, -1, -1, -1)
        result = emphasize_target(batch, torch.tensor([0, 2]), "unit")
        torch.testing.assert_close(result[0, :, :, 0], image[0, :, :, 0])
        torch.testing.assert_close(result[1, :, :, 1], image[0, :, :, 1])
        torch.testing.assert_close(result[:, :, :, 2], batch[:, :, :, 2])
        self.assertTrue(torch.allclose(result[0, :, :, 1], torch.full((3, 1), 1 / 3)))
        self.assertTrue(torch.allclose(result[1, :, :, 0], torch.full((3, 1), 1 / 3)))


if __name__ == "__main__":
    unittest.main()
