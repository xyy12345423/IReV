"""Train and evaluate MIntRec baselines with the original feature layout."""
import argparse
import csv
import logging
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer

from backbones.base import ModelManager
from config import CONFIG, EMOTION, LABELS
from methods import method_map
from utils.functions import set_torch_seed

VIDEO = {
    "original": ("original_video_feats.pkl", 230, 256),
    "STSEoriginal": ("STSEoriginal_video_feats.pkl", 8, 2048),
    "STSEfintune": ("STSEfintune_video_feats.pkl", 8, 2048),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=method_map, default="text")
    parser.add_argument("--data", type=Path, default=Path("MIA-datasets/MIntRec"))
    parser.add_argument("--bert", dest="cache_path", default="bert-base-uncased")
    parser.add_argument("--binary", action="store_true")
    parser.add_argument("--video", choices=VIDEO, default="STSEoriginal")
    parser.add_argument("--video-file", type=Path,
                        help="Override the video feature path while keeping the selected dimensions")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--save_model", action="store_true")
    parser.add_argument("--save_results", action="store_true")
    parser.add_argument("--eval", dest="train", action="store_false",
                        help="Evaluate the saved model for these options")
    args = parser.parse_args()
    name = "mag_bert" if args.method == "mag_bert" else args.method + "_bert"
    vars(args).update(CONFIG[name + ("_bi" if args.binary else "")])
    if args.epochs is not None:
        args.num_train_epochs = args.epochs
    if args.batch_size is not None:
        args.train_batch_size = args.eval_batch_size = args.test_batch_size = args.batch_size
    if min(args.train_batch_size, args.num_train_epochs) < 1:
        parser.error("epochs and batch size must be positive")
    args.num_labels = 2 if args.binary else 20
    args.text_seq_len, args.audio_seq_len = 30, 480
    args.text_feat_dim = args.audio_feat_dim = 768
    args.filename, args.video_seq_len, args.video_feat_dim = VIDEO[args.video]
    variant = "text" if args.method == "text" else f"{args.method}_{args.video}"
    args.logger_name = f"{variant}_{args.num_labels}way_seed{args.seed}"
    args.model_output_path = args.output / args.logger_name
    return args


def features(path):
    # Only load trusted feature archives.
    with path.open("rb") as f:
        return pickle.load(f)


def padded(array, length, dim):
    x = np.asarray(array, dtype=np.float32)
    if x.shape[-1] != dim:
        raise ValueError(f"Expected {dim} features, got {x.shape}")
    x = x.reshape(-1, dim)[:length]
    return torch.from_numpy(np.pad(x, ((0, length - len(x)), (0, 0))))


def load_data(args):
    tokenizer = BertTokenizer.from_pretrained(args.cache_path, do_lower_case=True)
    if args.method != "text":
        audio = features(args.data / "audio_data/audio_feats.pkl")
        video = features(args.video_file or args.data / "video_data" / args.filename)
    loaders = {}
    for split in ("train", "dev", "test"):
        samples = []
        with (args.data / f"{split}.tsv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                label = LABELS.index(row["label"])
                if args.binary:
                    label = int(row["label"] not in EMOTION)
                tokens = tokenizer(row["text"], max_length=args.text_seq_len,
                                   padding="max_length", truncation=True)
                text = torch.tensor([tokens[k] for k in
                                     ("input_ids", "attention_mask", "token_type_ids")])
                sample = {"text_feats": text, "label_ids": label}
                if args.method != "text":
                    key = "_".join(row[k] for k in ("season", "episode", "clip"))
                    sample["audio_feats"] = padded(audio[key], args.audio_seq_len, args.audio_feat_dim)
                    sample["video_feats"] = padded(video[key], args.video_seq_len, args.video_feat_dim)
                samples.append(sample)
        loaders[split] = DataLoader(samples, batch_size=getattr(args, {
            "train": "train_batch_size", "dev": "eval_batch_size", "test": "test_batch_size"
        }[split]), shuffle=split == "train")
    return SimpleNamespace(mm_dataloader=loaders, train_data_index=loaders["train"].dataset)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    set_torch_seed(args.seed)
    if args.save_model or args.save_results:
        args.model_output_path.mkdir(parents=True, exist_ok=True)
    data = load_data(args)
    manager = method_map[args.method]
    method = manager(args, data) if args.method == "text" else manager(args, data, ModelManager(args))
    if args.train:
        method._train(args)
    results = method._test(args)
    if args.save_results:
        with (args.model_output_path / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["acc", "f1", "prec", "rec"], extrasaction="ignore")
            writer.writeheader()
            writer.writerow(results)
        for key in ("y_true", "y_pred"):
            np.save(args.model_output_path / key, results[key])


if __name__ == "__main__":
    main()
