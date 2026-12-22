import pathlib
import sys
import unittest

import torch


SCRIPT_DIR = pathlib.Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from obstacle_transformer import ObstacleTokenTransformer


def make_encoder(**overrides):
    config = {
        "descriptor_dim": 10,
        "output_dim": 64,
        "d_model": 32,
        "num_heads": 4,
        "num_layers": 2,
        "ffn_dim": 64,
        "dropout": 0.0,
    }
    config.update(overrides)
    return ObstacleTokenTransformer(**config)


class ObstacleTokenTransformerTest(unittest.TestCase):
    def test_output_shape_with_multiple_batch_dimensions(self):
        encoder = make_encoder()
        descriptors = torch.randn(2, 3, 1, 5, 10)

        output = encoder(descriptors)

        self.assertEqual(tuple(output.shape), (2, 3, 64))

    def test_all_zero_obstacles_produce_finite_features(self):
        encoder = make_encoder().eval()
        descriptors = torch.zeros(4, 1, 5, 10)

        output = encoder(descriptors)

        self.assertTrue(torch.isfinite(output).all())

    def test_obstacle_order_does_not_change_output(self):
        torch.manual_seed(7)
        encoder = make_encoder().eval()
        descriptors = torch.randn(4, 1, 5, 10)
        descriptors[0, 0, 3:] = 0.0
        permutation = torch.tensor([2, 4, 0, 3, 1])

        original = encoder(descriptors)
        permuted = encoder(descriptors[:, :, permutation])

        torch.testing.assert_close(original, permuted, rtol=1e-5, atol=1e-6)

    def test_backward_pass_is_finite(self):
        encoder = make_encoder()
        descriptors = torch.randn(4, 1, 5, 10, requires_grad=True)

        encoder(descriptors).square().mean().backward()

        self.assertIsNotNone(descriptors.grad)
        self.assertTrue(torch.isfinite(descriptors.grad).all())
        trainable_gradients = [
            parameter.grad
            for parameter in encoder.parameters()
            if parameter.requires_grad
        ]
        self.assertTrue(all(gradient is not None for gradient in trainable_gradients))
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in trainable_gradients))

    def test_invalid_head_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            make_encoder(d_model=30, num_heads=4)


if __name__ == "__main__":
    unittest.main()
