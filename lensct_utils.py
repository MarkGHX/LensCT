import os
import random

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

# Hugging Face dataset: one configuration per domain, each with a `train` and a `test` split.
HF_DATASET = 'HanxiGuo/LensCT_Dataset'

DOMAINS = ['Peer_Review', 'Student_Essay', 'News', 'Customer_Review', 'QA_Forum']
GENERATORS = ['Sonnet-4.6', 'GPT-5.4', 'DeepSeek-V3.2', 'Kimi-K2.5', 'GLM-5', 'Qwen-3-235B']
# The four levels of AI involvement. The list index is the class label.
CLASSES = ['Human', 'AI-Polished', 'AI-Extended', 'AI-Generated']
LANGUAGES = ['zh', 'de', 'es', 'fr']
ATTACKS = ['DIPPER', 'BackTrans-ZH', 'BackTrans-DE', 'DeepWordBug', 'TextFooler', 'TextBugger']

# ---------------------------------------------------------------------------
# Model zoos
# ---------------------------------------------------------------------------

# Surrogate LLMs (Hugging Face model ids).
SURROGATE_ZOO = {
    'Gemma-3-270M': 'google/gemma-3-270m-it',
    'Gemma-3-1B': 'google/gemma-3-1b-it',
    'Gemma-2-2B': 'google/gemma-2-2b-it',
    'Gemma-2-9B': 'google/gemma-2-9b-it',
    'Llama-3.2-1B': 'meta-llama/Llama-3.2-1B-Instruct',
    'Llama-3.2-3B': 'meta-llama/Llama-3.2-3B-Instruct',
    'Llama-3.1-8B': 'meta-llama/Llama-3.1-8B-Instruct',
    'Qwen3.5-0.8B': 'Qwen/Qwen3.5-0.8B',
    'Qwen3.5-2B': 'Qwen/Qwen3.5-2B',
    'Qwen3.5-4B': 'Qwen/Qwen3.5-4B',
    'Qwen3.5-9B': 'Qwen/Qwen3.5-9B',
}

# Vision backbones (timm model names).
BACKBONE_ZOO = {
    'ResNet-18': 'resnet18',
    'ViT-Tiny': 'vit_tiny_patch16_224',
    'ViT-Small': 'vit_small_patch16_224',
    'ViT-Base': 'vit_base_patch16_224',
    'Swin-Tiny': 'swin_tiny_patch4_window7_224',
    'CLIP-ViT-B/16': 'vit_base_patch16_clip_224.openai',
}

# ---------------------------------------------------------------------------
# Fixed hyperparameters
# ---------------------------------------------------------------------------

MAX_TOKENS = 2048       # the input is truncated to at most 2,048 tokens
TOMOGRAM_SIZE = 224     # the canonical tomogram is 3 x 224 x 224
EPSILON = 1e-6
EPOCHS = 50
PATIENCE = 10
BATCH_SIZE = 64
LR = 2e-4
MIN_LR = 1e-6
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 0.05
VAL_RATIO = 0.1
DROP_RATE = 0.1
DROP_PATH_RATE = 0.05


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

_DATASETS = {}


def load_texts(domain, generator, cls, variant, split):
    """
    Load the texts of one generator, class, variant, and split of a domain from the Hugging Face dataset.
    `variant` is `en` (clean English), a language code, or an attack name; `split` is `train` or `test`.
    Human text has no generator.
    """
    if domain not in _DATASETS:
        _DATASETS[domain] = load_dataset(HF_DATASET, domain)
    data = _DATASETS[domain][split]
    key = ('Human' if cls == 'Human' else generator, cls, variant)
    columns = data.select_columns(['generator', 'class', 'variant']).to_dict()
    keep = [i for i, row in enumerate(zip(columns['generator'], columns['class'], columns['variant'])) if row == key]
    return list(data.select(keep)['text'])


# ---------------------------------------------------------------------------
# Stage 1 and 2: layer-wise internal probing and tomogram assembly
# ---------------------------------------------------------------------------

def _final_norm(model):
    """Find the final normalization layer of the surrogate LLM."""
    for path in [('model', 'norm'), ('transformer', 'ln_f'), ('model', 'final_layernorm')]:
        module = model
        try:
            for name in path:
                module = getattr(module, name)
            return module
        except AttributeError:
            continue
    return None


class TomogramExtractor:
    """
    Turns a text into a tomogram of the frozen surrogate LLM's internals.

    Layer-wise internal probing: one forward pass through the surrogate LLM, then the
    logit lens at every transformer layer. At each position i and layer l, the
    log-probability vector is probed along three context directions:
        Input Recall     -> the current token x_i
        Next Prediction  -> the next token x_{i+1}
        Future Forecast  -> the farther token x_{i+2}
    Tomogram assembly: the probes are stacked into a raw tomogram of shape
    3 x L x (T-2) and normalized with a per-sample z-score. The resize to the
    canonical 3 x 224 x 224 tomogram is done in `TomogramDataset`.
    """

    def __init__(self, surrogate):
        model_id = SURROGATE_ZOO[surrogate]
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map='auto').eval()
        self.num_layers = self.model.config.num_hidden_layers
        self.norm = _final_norm(self.model)
        self.lm_head = self.model.lm_head
        print(f'Surrogate LLM {surrogate} loaded: {self.num_layers} transformer layers.')

    def logit_lens(self, hidden_state):
        """Project the hidden states of one layer to the vocabulary with the language modeling head."""
        if self.norm is not None:
            hidden_state = self.norm(hidden_state.to(next(self.norm.parameters()).device))
        return self.lm_head(hidden_state.to(self.lm_head.weight.device))

    @torch.no_grad()
    def __call__(self, text):
        """Return the normalized raw tomogram of `text`, a float tensor of shape 3 x L x (T-2)."""
        enc = self.tokenizer(text, truncation=True, max_length=MAX_TOKENS, return_tensors='pt')
        input_ids = enc['input_ids'].to(self.model.device)
        attention_mask = enc['attention_mask'].to(self.model.device)
        T = input_ids.shape[1]
        if T < 4:  # too short to probe
            return torch.zeros(3, self.num_layers, 4, dtype=torch.float32)

        out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                         output_hidden_states=True, use_cache=False)
        hidden_states = out.hidden_states[1:]  # drop the embedding layer, keep the L transformer layers

        # Layer-wise internal probing
        probes = [[], [], []]  # Input Recall, Next Prediction, Future Forecast
        for hidden_state in hidden_states:
            log_probs = F.log_softmax(self.logit_lens(hidden_state), dim=-1, dtype=torch.float32)
            tokens = input_ids[0].to(log_probs.device)
            for k in range(3):
                # Positions without x_{i+1} or x_{i+2} are excluded, leaving T-2 positions.
                target = tokens[k:T - 2 + k]
                probe = log_probs[0, :T - 2].gather(-1, target.unsqueeze(-1)).squeeze(-1)
                probes[k].append(probe.cpu())
            del log_probs
        del out, hidden_states

        # Tomogram assembly: 3 channels x L layers x (T-2) positions, per-sample z-score
        raw_tomogram = torch.stack([torch.stack(channel, dim=0) for channel in probes], dim=0)
        tomogram = (raw_tomogram - raw_tomogram.mean()) / (raw_tomogram.std() + EPSILON)
        return tomogram.float()

    def unload(self):
        """Free the GPU memory held by the surrogate LLM."""
        del self.model, self.norm, self.lm_head
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def tomogram_path(out_dir, domain, generator, cls, variant, split):
    if cls == 'Human':
        return os.path.join(out_dir, 'tomograms', domain, 'Human', f'{variant}_{split}.pt')
    return os.path.join(out_dir, 'tomograms', domain, generator, cls, f'{variant}_{split}.pt')


def load_tomograms(args, extractor_holder, domain, generator, cls, variant, split):
    """
    Return the tomograms of one generator, class, variant, and split of a domain.
    Tomograms are extracted once and saved to disk; later runs load the saved file.
    `extractor_holder` is a one-element list, so that the surrogate LLM is only loaded when needed.
    """
    path = tomogram_path(args.out_dir, domain, generator, cls, variant, split)
    if os.path.exists(path):
        return torch.load(path, map_location='cpu')
    texts = load_texts(domain, generator, cls, variant, split)
    if extractor_holder[0] is None:
        extractor_holder[0] = TomogramExtractor(args.surrogate)
    name = f'{domain}/{generator}/{cls}/{variant}' if cls != 'Human' else f'{domain}/Human/{variant}'
    tomograms = [extractor_holder[0](text) for text in tqdm(texts, desc=f'Extracting {name} ({split})')]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(tomograms, path)
    return tomograms


class TomogramDataset(Dataset):
    """Resizes each tomogram to the canonical 3 x 224 x 224 tomogram with bilinear interpolation."""

    def __init__(self, tomograms, labels):
        self.tomograms = tomograms
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        canonical = F.interpolate(self.tomograms[idx].unsqueeze(0), size=(TOMOGRAM_SIZE, TOMOGRAM_SIZE),
                                  mode='bilinear', align_corners=False).squeeze(0)
        return canonical, self.labels[idx]


# ---------------------------------------------------------------------------
# Stage 3: AI-involvement classification
# ---------------------------------------------------------------------------

def build_backbone(backbone, pretrained):
    """Create the vision backbone with a four-way classification head."""
    return timm.create_model(BACKBONE_ZOO[backbone], pretrained=pretrained, in_chans=3,
                             num_classes=len(CLASSES), drop_rate=DROP_RATE, drop_path_rate=DROP_PATH_RATE)


def warmup_cosine_lr(epoch):
    """Linear warmup followed by cosine decay."""
    if epoch < WARMUP_EPOCHS:
        return LR * (epoch + 1) / WARMUP_EPOCHS
    t = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
    return MIN_LR + (LR - MIN_LR) * 0.5 * (1.0 + np.cos(np.pi * t))


@torch.no_grad()
def predict(model, tomograms, labels, device):
    """Return (labels, predicted classes, class probabilities) as numpy arrays."""
    model.eval()
    loader = DataLoader(TomogramDataset(tomograms, labels), batch_size=BATCH_SIZE, shuffle=False)
    probs = []
    for x, _ in loader:
        probs.append(F.softmax(model(x.to(device)), dim=-1).cpu())
    probs = torch.cat(probs, dim=0).numpy()
    return np.array(labels), probs.argmax(axis=1), probs


def compute_metrics(labels, preds, probs):
    """Macro-AUROC (primary metric), with macro-accuracy, macro-precision, macro-recall, and macro-F1."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='macro', labels=list(range(len(CLASSES))), zero_division=0)
    metrics = {
        'macro_auroc': float(roc_auc_score(labels, probs, multi_class='ovr', average='macro')),
        'macro_accuracy': float(accuracy_score(labels, preds)),
        'macro_precision': float(precision),
        'macro_recall': float(recall),
        'macro_f1': float(f1),
    }
    for c, cls in enumerate(CLASSES):
        metrics[f'auroc_{cls}'] = float(roc_auc_score((labels == c).astype(int), probs[:, c]))
    return metrics


def train_backbone(args, tomograms, labels, device):
    """
    Train the vision backbone on labeled tomograms with the cross-entropy objective.
    The training set is split 90/10 into training and validation data, and the epoch with
    the best validation macro-F1 is kept (early stopping). Only the vision backbone is updated.
    """
    train_idx, val_idx = train_test_split(list(range(len(labels))), test_size=VAL_RATIO,
                                          stratify=labels, random_state=args.seed)
    train_set = TomogramDataset([tomograms[i] for i in train_idx], [labels[i] for i in train_idx])
    val_tomograms = [tomograms[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    print(f'Training samples: {len(train_idx)}, validation samples: {len(val_idx)}')

    model = build_backbone(args.backbone, args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    best_f1, best_epoch, best_state, wait = -1.0, -1, None, 0
    for epoch in range(EPOCHS):
        lr = warmup_cosine_lr(epoch)
        for group in optimizer.param_groups:
            group['lr'] = lr

        model.train()
        total_loss = 0.0
        for x, y in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{EPOCHS}', leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)

        val_f1 = compute_metrics(*predict(model, val_tomograms, val_labels, device))['macro_f1']
        print(f'Epoch {epoch + 1:02d}: lr={lr:.2e}, loss={total_loss / len(train_set):.4f}, val macro-F1={val_f1:.4f}')

        if val_f1 > best_f1 + 1e-6:
            best_f1, best_epoch, wait = val_f1, epoch, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f'Early stopping at epoch {epoch + 1}.')
                break

    print(f'Best validation macro-F1: {best_f1:.4f} (epoch {best_epoch + 1})')
    model.load_state_dict(best_state)
    return model
