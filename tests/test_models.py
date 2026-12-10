import unittest

import torch

from src.models.bone_age import build_model
from src.evaluation.error_analysis import cnn_gradcam


class BoneAgeModelsTest(unittest.TestCase):
    def test_gradcam_preserves_prediction_and_handles_zero_gradients(self):
        model = build_model("cnn").eval()
        image = torch.rand(1, 224, 224)
        with torch.no_grad():
            model.head.weight.fill_(0.1)
        age, heat = cnn_gradcam(model, image)
        self.assertAlmostEqual(age, model(image.unsqueeze(0)).item(), places=5)
        self.assertEqual(heat.shape, (224, 224))
        self.assertGreaterEqual(heat.min(), 0)
        self.assertEqual(heat.max(), 1)
        with torch.no_grad():
            model.head.weight.zero_()
        _, heat = cnn_gradcam(model, image)
        self.assertFalse(heat.any())

    def test_cnn_predicts_one_scalar_and_backpropagates(self):
        model = build_model("cnn")
        for batch_size in (1, 2):
            with self.subTest(batch_size=batch_size):
                model.zero_grad(set_to_none=True)
                predictions = model(torch.rand(batch_size, 1, 224, 224))
                self.assertEqual(predictions.shape, (batch_size,))
                (predictions - 120).abs().mean().backward()
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_frozen_backbone_keeps_parameters_and_batchnorm_statistics(self):
        model = build_model("resnet18", pretrained=False).train()
        backbone_weight = model.backbone.conv1.weight.detach().clone()
        running_mean = model.backbone.bn1.running_mean.clone()
        trained_head = model.head.weight.detach().clone()
        optimizer = torch.optim.SGD(model.head.parameters(), lr=0.001)
        self.assertFalse(model.backbone.training)
        self.assertTrue(model.head.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.backbone.parameters()))

        predictions = model(torch.rand(2, 3, 224, 224))
        self.assertEqual(predictions.shape, (2,))
        (predictions - 120).abs().mean().backward()
        optimizer.step()

        self.assertTrue(all(parameter.grad is None for parameter in model.backbone.parameters()))
        self.assertTrue(torch.equal(backbone_weight, model.backbone.conv1.weight))
        self.assertTrue(torch.equal(running_mean, model.backbone.bn1.running_mean))
        self.assertFalse(torch.equal(trained_head, model.head.weight))
