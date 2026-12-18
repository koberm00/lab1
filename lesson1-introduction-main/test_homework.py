"""Дополнительные проверки: python -m unittest -v test_homework.py"""
import unittest
import torch
from homework_autograd import mse_loss
from homework_tensors import check_matrix_operands
from homework_performance import measure_ms, validate_inputs, sanity_checks


class HomeworkTests(unittest.TestCase):
    def test_mse_value_and_gradient(self):
        predicted = torch.tensor([1.0, 3.0], requires_grad=True)
        truth = torch.tensor([0.0, 1.0])
        loss = mse_loss(predicted, truth)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 2.5)
        torch.testing.assert_close(predicted.grad, torch.tensor([1.0, 2.0]))

    def test_mse_rejects_shape_broadcasting(self):
        with self.assertRaises(ValueError):
            mse_loss(torch.ones(2, 1), torch.ones(2))

    def test_mse_rejects_integers(self):
        with self.assertRaises(TypeError):
            mse_loss(torch.ones(2, dtype=torch.int64), torch.ones(2, dtype=torch.int64))

    def test_incompatible_matrices(self):
        with self.assertRaises(ValueError):
            check_matrix_operands(torch.zeros(3, 4), torch.zeros(3, 4))

    def test_performance_operand_checks(self):
        with self.assertRaises(ValueError):
            validate_inputs(torch.zeros(2, 3, 4), torch.zeros(2, 3, 4))
        sanity_checks()

    def test_measurement_arguments(self):
        with self.assertRaises(ValueError):
            measure_ms(lambda: torch.ones(2), torch.device("cpu"), repeats=0)


if __name__ == "__main__":
    unittest.main()
