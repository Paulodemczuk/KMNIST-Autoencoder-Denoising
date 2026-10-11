import math
from pathlib import Path
import tempfile
import unittest

import torch

import experiment as exp


class ExperimentTests(unittest.TestCase):
    def test_saved_splits_preserve_order_without_random_generation(self):
        saved = {'train': torch.tensor([3, 0, 2, 5]),
                 'val': torch.tensor([4, 1]), 'test': torch.tensor([2, 0, 1])}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'indices.pt'
            torch.save(saved, path)
            torch.manual_seed(999)
            actual = exp.load_splits(path, 6, 3)
            for key in saved:
                self.assertTrue(torch.equal(actual[key], saved[key]))

    def test_saved_splits_reject_overlap_incomplete_or_invalid_indices(self):
        valid = {'train': torch.tensor([0, 2, 3, 5]),
                 'val': torch.tensor([1, 4]), 'test': torch.tensor([0, 1, 2])}
        invalid = [
            {'val': torch.tensor([0, 4])},
            {'train': torch.tensor([0, 2, 3])},
            {'train': torch.tensor([0, 2, 2, 5])},
            {'test': torch.tensor([-1, 1, 2])},
            {'test': torch.tensor([0, 1, 3])},
            {'test': torch.tensor([0.0, 1.0, 2.0])},
            {'val': torch.tensor([], dtype=torch.long)},
            {'test': torch.tensor([[0, 1, 2]])},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'indices.pt'
            for changes in invalid:
                with self.subTest(changes=changes):
                    torch.save({**valid, **changes}, path)
                    with self.assertRaises(ValueError):
                        exp.load_splits(path, 6, 3)

    def test_models_reconstruct_shape_range_and_receive_gradients(self):
        for kind in ('dense', 'conv'):
            with self.subTest(kind=kind):
                model = exp.make_model(kind)
                image = torch.rand(3, 1, 28, 28)
                reconstructed = model(image)
                self.assertEqual(reconstructed.shape, image.shape)
                self.assertTrue(torch.all((reconstructed >= 0) & (reconstructed <= 1)))
                (reconstructed - image).square().mean().backward()
                self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_fixed_noise_repeats_and_clips_without_mutating_clean_image(self):
        clean = torch.full((5, 1, 28, 28), 0.5)
        first = exp.add_noise(clean, 0.2, torch.Generator().manual_seed(42))
        second = exp.add_noise(clean, 0.2, torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(clean, first))
        self.assertTrue(torch.all(clean == 0.5))
        self.assertTrue(torch.all((first >= 0) & (first <= 1)))
        self.assertTrue(torch.equal(clean, exp.add_noise(clean, 0)))

    def test_split_is_stratified_complete_disjoint_and_repeatable(self):
        labels = torch.tensor([0] * 6 + [1] * 6 + [2] * 6)
        train, val = exp.stratified_split(labels, 1, 42)
        self.assertEqual(len(train), 15)
        self.assertEqual(len(val), 3)
        self.assertEqual(sorted(labels[val].tolist()), [0, 1, 2])
        self.assertFalse(set(train.tolist()) & set(val.tolist()))
        self.assertEqual(sorted(torch.cat((train, val)).tolist()), list(range(18)))
        train2, val2 = exp.stratified_split(labels, 1, 42)
        self.assertTrue(torch.equal(train, train2))
        self.assertTrue(torch.equal(val, val2))
        with self.assertRaises(ValueError):
            exp.stratified_split(labels, 6, 42)

    def test_metrics_average_psnr_per_image_not_from_mean_mse(self):
        target = torch.zeros(2, 1, 2, 2)
        prediction = torch.tensor([0.1, 0.2]).reshape(2, 1, 1, 1).expand_as(target)
        result = exp.metrics(prediction, target)
        self.assertAlmostEqual(result['mse'], 0.025, places=6)
        self.assertAlmostEqual(result['psnr_db'], (20 + 10 * math.log10(25)) / 2, places=5)
        self.assertAlmostEqual(exp.metrics(target, target)['psnr_db'], 120, places=5)

    def test_evaluation_weights_last_batch_by_image_count(self):
        clean = torch.zeros(3, 1, 2, 2)
        noisy = torch.tensor([0.1, 0.1, 0.4]).reshape(3, 1, 1, 1).expand_as(clean)
        result = exp.evaluate(torch.nn.Identity(), noisy, clean, 2)
        self.assertAlmostEqual(result['mse'], 0.06, places=6)
        self.assertAlmostEqual(result['psnr_db'], (40 + 10 * math.log10(6.25)) / 3, places=5)


if __name__ == '__main__':
    unittest.main()
