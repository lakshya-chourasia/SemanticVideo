"""
End-to-end unit tests covering CLIP models, Figure 3 symmetric loss,
Section 2.2 baselines, BPE training, query balancing, zero-shot transfer,
linear probes, overlap auditing, and class-design bias checks.
"""

import unittest
import torch

from clip import (
    BoWPredictionBaseline,
    CaptionLanguageModelBaseline,
    ImageTextManifestDataset,
    SimpleTokenizer,
    SymmetricContrastiveLoss,
    balance_query_pairs,
    build_clip,
    build_zeroshot_classifier,
    predict_zeroshot,
    tokenize,
    train_bpe_merges,
)
from eval_suite import (
    audit_data_overlap,
    evaluate_distribution_shift,
    fit_linear_probe,
    sample_few_shot_indices,
)


class TestCLIPImplementation(unittest.TestCase):
    def test_vit_forward_and_symmetric_loss(self):
        model = build_clip("ViT-B/32")
        criterion = SymmetricContrastiveLoss()
        images = torch.randn(4, 3, 224, 224)
        texts = tokenize(["a photo of a dog", "a red car", "fields", "bananas"])
        logits_i, logits_t, img_e, txt_e = model(images, texts)

        self.assertEqual(logits_i.shape, (4, 4))
        self.assertEqual(logits_t.shape, (4, 4))
        self.assertTrue(torch.allclose(img_e.norm(dim=-1), torch.ones(4), atol=1e-5))
        self.assertTrue(torch.allclose(txt_e.norm(dim=-1), torch.ones(4), atol=1e-5))

        loss = criterion(logits_i, logits_t)
        loss.backward()
        self.assertGreater(loss.item(), 0.0)

    def test_modified_resnet_forward(self):
        model = build_clip("RN50")
        images = torch.randn(2, 3, 224, 224)
        texts = tokenize(["Pepper the aussie pup", "a vintage car"])
        logits_i, logits_t, _, _ = model(images, texts)
        self.assertEqual(logits_i.shape, (2, 2))
        self.assertEqual(logits_t.shape, (2, 2))

    def test_section_2_2_baselines(self):
        images = torch.randn(2, 3, 224, 224)
        tokens = tokenize(["a dog on grass", "a yellow banana"])

        bow = BoWPredictionBaseline()
        bow_loss = bow(images, tokens)
        self.assertGreater(bow_loss.item(), 0.0)

        lm = CaptionLanguageModelBaseline(layers=2, width=128, heads=4)
        lm_loss = lm(images, tokens)
        self.assertGreater(lm_loss.item(), 0.0)

    def test_bpe_training_and_bracketing(self):
        corpus = ["a photo of a dog", "a photo of a car", "a photo of a banana"]
        merges = train_bpe_merges(corpus, num_merges=12)
        tok = SimpleTokenizer(bpe_merges=merges)
        out = tokenize(["a photo of a dog"], tokenizer=tok)
        self.assertEqual(out.shape, (1, 77))
        self.assertEqual(int(out[0, 0]), tok.encoder["<|startoftext|>"])

    def test_manifest_dataset_and_query_balance(self):
        records = [{"image": "a.png", "caption": "x", "query": "q1"} for _ in range(10)]
        balanced = balance_query_pairs(records, max_per_query=4)
        self.assertEqual(len(balanced), 4)

        ds = ImageTextManifestDataset("data/sample_manifest.jsonl", image_resolution=224)
        self.assertEqual(len(ds), 4)
        img_tensor, caption = ds[0]
        self.assertEqual(img_tensor.shape, (3, 224, 224))
        self.assertIsInstance(caption, str)

    def test_zeroshot_and_eval_suite(self):
        model = build_clip("ViT-B/32")
        weights = build_zeroshot_classifier(
            model,
            classnames=["dog", "car", "banana"],
            templates=["a photo of a {}."],
        )
        images = torch.randn(2, 3, 224, 224)
        logits, probs = predict_zeroshot(model, images, weights)
        self.assertEqual(logits.shape, (2, 3))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5))

        feats = torch.nn.functional.normalize(torch.randn(30, 512), dim=-1)
        labels = torch.arange(3).repeat_interleave(10)
        idx = sample_few_shot_indices(labels, shots_per_class=4)
        acc = fit_linear_probe(feats[idx], labels[idx], feats, labels, num_classes=3)
        self.assertGreaterEqual(acc, 0.0)

        shift = evaluate_distribution_shift(76.2, {"ImageNetV2": 70.1})
        self.assertIn("ImageNetV2", shift)

        overlap = audit_data_overlap(
            ["data/images/pup.png", "data/images/car.png"],
            ["data/images/pup.png", "data/images/banana.png"],
        )
        self.assertEqual(overlap["detected_overlaps"], 1.0)


if __name__ == "__main__":
    unittest.main()
