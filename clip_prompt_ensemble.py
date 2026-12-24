"""CLIP ViT-B/32 zero-shot with 21-template prompt ensembling on the nine classification benchmarks."""
import sys, os, torch, torchvision
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.utils import get_label_names
import torch.nn.functional as F

TEMPLATES = [
    "a photo of a {}.", "a photo of the {}.", "a photo of my {}.",
    "a low resolution photo of a {}.", "a blurry photo of a {}.",
    "a bright photo of a {}.", "a dark photo of a {}.", "a close-up photo of a {}.",
    "a cropped photo of a {}.", "a jpeg corrupted photo of a {}.",
    "a photo of a large {}.", "a photo of a small {}.", "a photo of a weird {}.",
    "a photo of a nice {}.", "an example of a {}.", "a texture of {}.",
    "a photo of {} texture.", "the {} texture.", "a picture of {}.",
    "a photo of a {} pattern.", "{} pattern texture.",
]


def build_dataset(name, root, preprocess):
    if name == "dtd":
        return torchvision.datasets.DTD(root=root, split="test", download=True, transform=preprocess)
    if name == "cifar10":
        return torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=preprocess)
    if name == "cifar100":
        return torchvision.datasets.CIFAR100(root=root, train=False, download=True, transform=preprocess)
    if name in ("eurosat", "flowers102", "oxfordpets", "resisc45", "places365", "food101"):
        from dataloaders.datasets_and_dataloaders import (
            get_eurosat_datasets, get_flowers102_datasets, get_oxfordpets_datasets,
            get_resisc45_datasets, get_places365_datasets, get_food101_datasets,
        )
        fn = {"eurosat": get_eurosat_datasets, "flowers102": get_flowers102_datasets,
              "oxfordpets": get_oxfordpets_datasets, "resisc45": get_resisc45_datasets,
              "places365": get_places365_datasets, "food101": get_food101_datasets}[name]
        _, _, testset = fn(preprocess, only_test=True)
        return testset
    raise ValueError(name)


def main(datasets):
    device = "cuda"
    model, preprocess = torch.hub.load("openai/CLIP", "ViT_B_32", trust_repo=True)
    model = model.float().to(device).eval()
    import clip

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    for name in datasets:
        classes = get_label_names(name)
        prompts, owner = [], []
        for i, c in enumerate(classes):
            for t in TEMPLATES:
                prompts.append(t.format(c))
                owner.append(i)
        with torch.no_grad():
            chunks = []
            for s in range(0, len(prompts), 1024):
                t = model.encode_text(clip.tokenize(prompts[s:s + 1024], truncate=True).to(device))
                chunks.append(F.normalize(t, dim=-1).cpu())
            txt = torch.cat(chunks).to(device)
            owner_t = torch.tensor(owner, device=device)
            txt = torch.stack([txt[owner_t == i].mean(0) for i in range(len(classes))])
            txt = F.normalize(txt, dim=-1)

        ds = build_dataset(name, root, preprocess)
        loader = torch.utils.data.DataLoader(ds, batch_size=128, num_workers=0)
        correct = total = 0
        with torch.no_grad():
            for x, y in loader:
                img = F.normalize(model.encode_image(x.to(device)), dim=-1)
                correct += ((img @ txt.T).argmax(1).cpu() == y).sum().item()
                total += y.numel()
        print(f"{name}: CLIP ViT-B/32 zero-shot, {len(TEMPLATES)} templates -> Top-1 = {100*correct/total:.2f}% ({total} imgs)")


if __name__ == "__main__":
    args = sys.argv[1:] or ["dtd", "cifar10", "cifar100"]
    main(args)
