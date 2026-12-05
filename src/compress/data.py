import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from torch.utils.data import DataLoader
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_manifest(manifest_path):
    """Read a CSV manifest and return its rows as dictionaries."""
    manifest_path = Path(manifest_path)

    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path

    with manifest_path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def resolve_image_path(image_path, dataset_root=None):
    """Resolve a manifest image path against the project and dataset roots."""
    image_path = Path(image_path)

    if image_path.is_absolute() and image_path.is_file():
        return image_path

    candidates = [PROJECT_ROOT / image_path]

    if dataset_root is not None:
        candidates.append(Path(dataset_root) / image_path)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Could not find image {image_path}. Checked: "
        + ", ".join(str(path) for path in candidates)
    )
def build_dataloaders(
    plantvillage_manifest="data/plantvillage/splits.csv",
    plantdoc_manifest="data/plantdoc/plantdoc_test_manifest.csv",
    batch_size=32,
    image_size=224,
    num_workers=0,
):

    pv_rows = read_manifest(plantvillage_manifest)
    pd_rows = read_manifest(plantdoc_manifest)

    class_names = sorted({row["label"] for row in pv_rows})
    class_to_idx = {name: index for index, name in enumerate(class_names)}

    train_transform = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    def make_dataset(split, transform):
        rows = [row for row in pv_rows if row["split"] == split]
        return PlantDiseaseDataset(
            rows=rows,
            class_to_idx=class_to_idx,
            label_column="label",
            dataset_root="data/plantvillage",
            transform=transform,
        )

    train_dataset = make_dataset("train", train_transform)
    calibration_dataset = make_dataset("train", eval_transform)
    validation_dataset = make_dataset("validation", eval_transform)
    test_dataset = make_dataset("test", eval_transform)

    plantdoc_dataset = PlantDiseaseDataset(
        rows=pd_rows,
        class_to_idx=class_to_idx,
        label_column="plantvillage_label",
        transform=eval_transform,
    )

    def make_loader(dataset, shuffle):
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=False,
        )

    return {
        "train": make_loader(train_dataset, shuffle=True),
        "calibration" : make_loader(calibration_dataset, shuffle = False),
        "validation": make_loader(validation_dataset, shuffle=False),
        "test": make_loader(test_dataset, shuffle=False),
        "plantdoc": make_loader(plantdoc_dataset, shuffle=False),
        "class_names": class_names,
    }

class PlantDiseaseDataset(Dataset):
    """Image dataset backed by rows from a CSV manifest."""

    def __init__(
        self,
        rows,
        class_to_idx,
        label_column="label",
        dataset_root=None,
        transform=None,
    ):
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.label_column = label_column
        self.dataset_root = dataset_root
        self.transform = transform

        unknown_labels = sorted({
            row[label_column]
            for row in rows
            if row[label_column] not in class_to_idx
        })
        if unknown_labels:
            raise ValueError(f"Labels missing from class_to_idx: {unknown_labels}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = resolve_image_path(
            row["image_path"],
            dataset_root=self.dataset_root,
        )

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        label = self.class_to_idx[row[self.label_column]]

        if self.transform is not None:
            image = self.transform(image)

        return image, label
