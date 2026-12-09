import os
import json
import argparse

import torch

from lensct_utils import (
    DOMAINS, GENERATORS, CLASSES, LANGUAGES, ATTACKS, SURROGATE_ZOO, BACKBONE_ZOO,
    set_seed, load_tomograms, build_backbone, train_backbone, predict, compute_metrics,
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='LensCT: Fine-Grained AI-Involved Text Detection')

    # Basic settings
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    # Model settings
    parser.add_argument('--surrogate', type=str, default='Qwen3.5-9B', choices=list(SURROGATE_ZOO.keys()),
                        help='Frozen surrogate LLM used for layer-wise internal probing')
    parser.add_argument('--backbone', type=str, default='ResNet-18', choices=list(BACKBONE_ZOO.keys()),
                        help='Vision backbone that classifies the tomogram')
    parser.add_argument('--pretrained', action='store_true',
                        help='Start the vision backbone from pretrained weights instead of from scratch')

    # Training data
    parser.add_argument('--domain', type=str, required=True, choices=DOMAINS,
                        help='Training domain')
    parser.add_argument('--generator', type=str, required=True, choices=GENERATORS,
                        help='Training generator')

    # Test data (default: in-distribution)
    parser.add_argument('--test_domain', type=str, default=None, choices=DOMAINS,
                        help='Test domain (default: same as --domain)')
    parser.add_argument('--test_generator', type=str, default=None, choices=GENERATORS,
                        help='Test generator (default: same as --generator)')
    parser.add_argument('--test_variant', type=str, default='en', choices=['en'] + LANGUAGES + ATTACKS,
                        help='Test text variant: en (clean English), a language, or an attack')

    return parser.parse_args()


def load_split(args, extractor_holder, domain, generator, variant, split):
    """Load the tomograms and labels of all four classes for one split."""
    tomograms, labels = [], []
    for label, cls in enumerate(CLASSES):
        # Attacks are applied to the three AI-involved classes; Human text stays clean.
        cls_variant = 'en' if (cls == 'Human' and variant in ATTACKS) else variant
        cls_tomograms = load_tomograms(args, extractor_holder, domain, generator, cls, cls_variant, split)
        tomograms.extend(cls_tomograms)
        labels.extend([label] * len(cls_tomograms))
        print(f'  {cls} ({cls_variant}, {split}): {len(cls_tomograms)} samples')
    return tomograms, labels


def main():
    args = parse_args()
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    test_domain = args.test_domain or args.domain
    test_generator = args.test_generator or args.generator

    # Print configuration
    print('=' * 60)
    print('Detection Method: LensCT')
    for k, v in vars(args).items():
        print(f'{k}: {v}')
    print('=' * 60)

    # Create output directory structure
    backbone_name = args.backbone.replace('/', '-') + ('_pretrained' if args.pretrained else '_scratch')
    args.out_dir = os.path.join('./results', args.surrogate)
    run_dir = os.path.join(args.out_dir, backbone_name, f'{args.domain}_{args.generator}_seed{args.seed}')
    os.makedirs(run_dir, exist_ok=True)
    detector_path = os.path.join(run_dir, 'detector.pt')

    # Layer-wise internal probing and tomogram assembly (saved tomograms are reused)
    extractor_holder = [None]
    if not os.path.exists(detector_path):
        print(f'Loading training tomograms: {args.domain} / {args.generator}')
        train_tomograms, train_labels = load_split(
            args, extractor_holder, args.domain, args.generator, 'en', 'train')
    print(f'Loading test tomograms: {test_domain} / {test_generator} / {args.test_variant}')
    test_tomograms, test_labels = load_split(
        args, extractor_holder, test_domain, test_generator, args.test_variant, 'test')
    if extractor_holder[0] is not None:
        extractor_holder[0].unload()
        extractor_holder[0] = None

    # AI-involvement classification: train the vision backbone, or load the trained one
    if os.path.exists(detector_path):
        print(f'Loading the trained vision backbone from {detector_path}')
        model = build_backbone(args.backbone, pretrained=False).to(device)
        model.load_state_dict(torch.load(detector_path, map_location=device))
    else:
        print(f'Training the vision backbone ({args.backbone})...')
        model = train_backbone(args, train_tomograms, train_labels, device)
        torch.save(model.state_dict(), detector_path)

    # Evaluation
    metrics = compute_metrics(*predict(model, test_tomograms, test_labels, device))

    print('=' * 60)
    print(f'Train: {args.domain} / {args.generator}')
    print(f'Test:  {test_domain} / {test_generator} / {args.test_variant}')
    print(f'Macro-AUROC: {metrics["macro_auroc"]:.4f}')
    print(f'Macro-accuracy: {metrics["macro_accuracy"]:.4f}, macro-precision: {metrics["macro_precision"]:.4f}, '
          f'macro-recall: {metrics["macro_recall"]:.4f}, macro-F1: {metrics["macro_f1"]:.4f}')
    for cls in CLASSES:
        print(f'  {cls} AUROC: {metrics[f"auroc_{cls}"]:.4f}')
    print('=' * 60)

    # Save results
    result_path = os.path.join(run_dir, f'{test_domain}_{test_generator}_{args.test_variant}.json')
    with open(result_path, 'w') as f:
        json.dump({'config': {k: v for k, v in vars(args).items() if k != 'out_dir'}, 'metrics': metrics}, f, indent=2)
    print(f'Results saved to {result_path}')


if __name__ == '__main__':
    main()
