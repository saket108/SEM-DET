"""Segmentation data loading for DenseSeg.

Dataset format
--------------
The loader expects an image directory and a parallel mask directory:

    images/train/img_001.jpg     →  image (RGB)
    masks/train/img_001.png      →  mask  (single-channel PNG, pixel = class index)
    -or-
    masks/train/img_001.txt      →  YOLO polygon format (auto-rasterised)

All spatial augmentations are applied identically to the image and the mask
so that pixel-class correspondence is preserved.

Augmentation pipeline
---------------------
SegmentationAugmenter applies:
  • Random horizontal / vertical flip
  • Random rotation (nearest-neighbour interpolation on the mask)
  • Random scale crop (RandomResizedCrop-style)
  • HSV jitter, Gaussian blur, grayscale, histogram equalise (image only)
  • CutOut (random erasing with ignore_index fill on the mask)

ClassFrequencyBalancedSampler
  Weights each image by the inverse square-root of the rarest class it
  contains (by pixel count), so underrepresented classes are seen more
  often without completely ignoring background-heavy images.
"""

from __future__ import annotations

import math
import os
import random
from collections import Counter
from copy import deepcopy

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def _list_image_files(directory: str) -> list[str]:
    paths = []
    for root, _, files in os.walk(directory):
        for filename in sorted(files):
            if os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS:
                paths.append(os.path.join(root, filename))
    return sorted(paths)


def _mask_path_for_image(
    image_path: str,
    images_dir: str,
    masks_dir: str,
) -> str:
    rel = os.path.relpath(image_path, images_dir)
    stem = os.path.splitext(rel)[0]
    # Prefer .png masks; fall back to .jpg
    for ext in (".png", ".jpg"):
        candidate = os.path.join(masks_dir, stem + ext)
        if os.path.exists(candidate):
            return candidate
    # Return the canonical .png path even if missing (handled at load time)
    return os.path.join(masks_dir, stem + ".png")


def _load_mask_png(path: str, image_w: int, image_h: int, ignore_index: int) -> Image.Image:
    """Load a single-channel integer mask PNG.

    If the file is a palette PNG (common in VOC/Cityscapes), the palette
    values are kept as-is (they encode class indices).  If the file is an
    RGB image it is converted via the red channel only (simple heuristic
    for pseudo-colour masks).
    """
    mask = Image.open(path)
    if mask.mode == "P":
        # Palette image: pixel values are class indices
        mask = mask.convert("L")
    elif mask.mode == "RGB":
        mask = mask.split()[0]   # red channel only
    elif mask.mode == "RGBA":
        mask = mask.split()[0]
    elif mask.mode != "L":
        mask = mask.convert("L")
    if mask.size != (image_w, image_h):
        mask = mask.resize((image_w, image_h), Image.NEAREST)
    return mask


def _rasterise_yolo_polygons(
    label_path: str,
    image_w: int,
    image_h: int,
    ignore_index: int,
) -> Image.Image:
    """Rasterise YOLO-format polygon annotations into an integer mask.

    YOLO polygon line format:
        class_id  x1 y1 x2 y2 ... xN yN   (all values normalised 0-1)
    """
    from PIL import ImageDraw
    mask = Image.new("L", (image_w, image_h), color=ignore_index)
    draw = ImageDraw.Draw(mask)
    if not os.path.exists(label_path):
        return mask
    with open(label_path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            coords = list(map(float, parts[1:]))
            if len(coords) % 2 != 0:
                continue
            polygon = [
                (float(coords[i]) * image_w, float(coords[i + 1]) * image_h)
                for i in range(0, len(coords), 2)
            ]
            draw.polygon(polygon, fill=cls)
    return mask


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def _normalise_image(tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD,  dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


def _to_tensor_pair(
    image: Image.Image,
    mask: Image.Image,
    size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    image = image.resize((size, size), Image.BILINEAR)
    mask  = mask.resize((size, size), Image.NEAREST)
    img_t = TF.to_tensor(image)                        # [3, H, W] float [0,1]
    img_t = _normalise_image(img_t)
    msk_t = torch.from_numpy(np.array(mask)).long()    # [H, W] int64
    return img_t, msk_t


# ---------------------------------------------------------------------------
# Segmentation augmenter
# ---------------------------------------------------------------------------

class SegmentationAugmenter:
    """Paired image+mask augmentation for segmentation training.

    All spatial transforms are applied with the *same* parameters to both the
    image (bilinear / bicubic) and the mask (nearest-neighbour), so that no
    class-label corruption occurs at boundaries.
    """

    def __init__(
        self,
        enabled: bool = True,
        close_after_epochs: int = 0,
        image_size: int = 512,
        ignore_index: int = -1,
        fliplr: float = 0.5,
        flipud: float = 0.0,
        rotate_deg: float = 10.0,
        scale_range: tuple[float, float] = (0.5, 2.0),
        crop_scale: tuple[float, float] = (0.5, 1.0),
        crop_ratio: tuple[float, float] = (0.75, 1.33),
        hsv_h: float = 0.01,
        hsv_s: float = 0.3,
        hsv_v: float = 0.15,
        blur_prob: float = 0.02,
        grayscale_prob: float = 0.0,
        equalize_prob: float = 0.01,
        cutout_prob: float = 0.1,
        cutout_scale: tuple[float, float] = (0.02, 0.1),
    ) -> None:
        self.enabled           = bool(enabled)
        self.close_after_epochs = max(int(close_after_epochs), 0)
        self.image_size        = int(image_size)
        self.ignore_index      = int(ignore_index)
        self.fliplr            = float(fliplr)
        self.flipud            = float(flipud)
        self.rotate_deg        = float(rotate_deg)
        self.scale_range       = (float(scale_range[0]), float(scale_range[1]))
        self.crop_scale        = (float(crop_scale[0]), float(crop_scale[1]))
        self.crop_ratio        = (float(crop_ratio[0]), float(crop_ratio[1]))
        self.hsv_h             = float(hsv_h)
        self.hsv_s             = float(hsv_s)
        self.hsv_v             = float(hsv_v)
        self.blur_prob         = float(blur_prob)
        self.grayscale_prob    = float(grayscale_prob)
        self.equalize_prob     = float(equalize_prob)
        self.cutout_prob       = float(cutout_prob)
        self.cutout_scale      = (float(cutout_scale[0]), float(cutout_scale[1]))
        self.current_epoch     = 1

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = max(int(epoch), 1)

    @property
    def active(self) -> bool:
        if not self.enabled:
            return False
        if self.close_after_epochs <= 0:
            return True
        return self.current_epoch <= self.close_after_epochs

    # ------------------------------------------------------------------
    # Spatial transforms (applied to both image and mask)
    # ------------------------------------------------------------------

    def _random_crop_resize(
        self,
        image: Image.Image,
        mask: Image.Image,
    ) -> tuple[Image.Image, Image.Image]:
        """Random resized crop (same params for image + mask)."""
        W, H = image.size
        area = W * H
        for _ in range(10):
            target_area  = random.uniform(*self.crop_scale) * area
            aspect_ratio = math.exp(random.uniform(math.log(self.crop_ratio[0]),
                                                    math.log(self.crop_ratio[1])))
            crop_w = int(round(math.sqrt(target_area * aspect_ratio)))
            crop_h = int(round(math.sqrt(target_area / aspect_ratio)))
            if 0 < crop_w <= W and 0 < crop_h <= H:
                x0 = random.randint(0, W - crop_w)
                y0 = random.randint(0, H - crop_h)
                image = TF.crop(image, y0, x0, crop_h, crop_w)
                mask  = TF.crop(mask,  y0, x0, crop_h, crop_w)
                break
        # Always resize to target
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask  = mask.resize( (self.image_size, self.image_size), Image.NEAREST)
        return image, mask

    def _random_rotate(
        self,
        image: Image.Image,
        mask: Image.Image,
    ) -> tuple[Image.Image, Image.Image]:
        angle = random.uniform(-self.rotate_deg, self.rotate_deg)
        image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR,
                          fill=0)
        # For the mask, fill with ignore_index if it fits in uint8, else 0
        fill_val = int(self.ignore_index) if 0 <= self.ignore_index <= 255 else 0
        mask  = TF.rotate(mask,  angle, interpolation=TF.InterpolationMode.NEAREST,
                          fill=fill_val)
        return image, mask

    # ------------------------------------------------------------------
    # Image-only colour transforms
    # ------------------------------------------------------------------

    def _colour_jitter(self, image: Image.Image) -> Image.Image:
        if self.hsv_h > 0.0:
            image = TF.adjust_hue(image, random.uniform(-self.hsv_h, self.hsv_h))
        if self.hsv_s > 0.0:
            s = max(1.0 + random.uniform(-self.hsv_s, self.hsv_s), 0.0)
            image = TF.adjust_saturation(image, s)
        if self.hsv_v > 0.0:
            v = max(1.0 + random.uniform(-self.hsv_v, self.hsv_v), 0.0)
            image = TF.adjust_brightness(image, v)
        return image

    # ------------------------------------------------------------------
    # CutOut on tensor (applied after ToTensor, before normalise)
    # ------------------------------------------------------------------

    def _cutout(
        self,
        img_t: torch.Tensor,
        msk_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Erase a random rectangle from both image and mask."""
        _, H, W = img_t.shape
        scale  = random.uniform(*self.cutout_scale)
        aspect = random.uniform(0.5, 2.0)
        cut_h  = int(H * math.sqrt(scale / aspect))
        cut_w  = int(W * math.sqrt(scale * aspect))
        cut_h  = max(1, min(cut_h, H))
        cut_w  = max(1, min(cut_w, W))
        y0 = random.randint(0, H - cut_h)
        x0 = random.randint(0, W - cut_w)
        img_t[:, y0:y0 + cut_h, x0:x0 + cut_w] = 0.0
        fill_val = self.ignore_index if 0 <= self.ignore_index <= 32767 else 0
        msk_t[y0:y0 + cut_h, x0:x0 + cut_w] = fill_val
        return img_t, msk_t

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def __call__(
        self,
        image: Image.Image,
        mask: Image.Image,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply augmentations and return (image_tensor, mask_tensor)."""
        if not self.active:
            return _to_tensor_pair(image, mask, self.image_size)

        # --- spatial ---
        image, mask = self._random_crop_resize(image, mask)
        if self.fliplr > 0.0 and random.random() < self.fliplr:
            image = TF.hflip(image)
            mask  = TF.hflip(mask)
        if self.flipud > 0.0 and random.random() < self.flipud:
            image = TF.vflip(image)
            mask  = TF.vflip(mask)
        if self.rotate_deg > 0.0 and random.random() < 0.5:
            image, mask = self._random_rotate(image, mask)

        # --- colour (image only) ---
        image = self._colour_jitter(image)
        if self.blur_prob > 0.0 and random.random() < self.blur_prob:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
        if self.grayscale_prob > 0.0 and random.random() < self.grayscale_prob:
            image = ImageOps.grayscale(image).convert("RGB")
        if self.equalize_prob > 0.0 and random.random() < self.equalize_prob:
            image = ImageOps.equalize(image)

        # --- to tensors ---
        img_t = TF.to_tensor(image)
        msk_t = torch.from_numpy(np.array(mask)).long()

        # --- CutOut (on tensor, after resize, before normalise) ---
        if self.cutout_prob > 0.0 and random.random() < self.cutout_prob:
            img_t, msk_t = self._cutout(img_t, msk_t)

        img_t = _normalise_image(img_t)
        return img_t, msk_t


# ---------------------------------------------------------------------------
# Segmentation dataset
# ---------------------------------------------------------------------------

class SegmentationDataset(Dataset):
    """Image + integer-mask segmentation dataset.

    Accepts:
    • PNG masks with pixel values = class index  (most common)
    • YOLO polygon .txt files auto-rasterised at load time

    Parameters
    ----------
    images_dir   : directory of RGB images
    masks_dir    : directory of single-channel mask PNGs (or YOLO .txt files)
    image_size   : spatial size used for loading (before augmentation)
    num_classes  : total number of semantic classes
    ignore_index : pixel value to exclude from loss and metrics
    class_names  : optional list for display / stats
    is_train     : if True and augmenter is set, applies augmentation
    augmenter    : SegmentationAugmenter instance (or None)
    yolo_polygons: if True, expects YOLO polygon .txt masks instead of PNGs
    """

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_size: int = 512,
        num_classes: int = 0,
        ignore_index: int = -1,
        class_names: list[str] | None = None,
        is_train: bool = True,
        augmenter: SegmentationAugmenter | None = None,
        yolo_polygons: bool = False,
    ) -> None:
        self.images_dir   = images_dir
        self.masks_dir    = masks_dir
        self.image_size   = int(image_size)
        self.num_classes  = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_names  = class_names or []
        self.is_train     = bool(is_train)
        self.augmenter    = augmenter
        self.yolo_polygons = bool(yolo_polygons)

        self._val_transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        # Build index
        self.records: list[dict[str, object]] = []
        self.sample_class_pixel_counts: list[Counter] = []
        self.missing_mask_count = 0

        for image_path in _list_image_files(images_dir):
            image_id = os.path.relpath(image_path, images_dir)
            if yolo_polygons:
                stem     = os.path.splitext(os.path.relpath(image_path, images_dir))[0]
                mask_path = os.path.join(masks_dir, stem + ".txt")
            else:
                mask_path = _mask_path_for_image(image_path, images_dir, masks_dir)
            self.records.append({
                "image_path": image_path,
                "mask_path":  mask_path,
                "image_id":   image_id,
            })
            # Lightweight class frequency scan for sampler
            pixel_counts: Counter = Counter()
            if os.path.exists(str(mask_path)):
                mask_arr = np.array(Image.open(str(mask_path)).convert("L"))
                for cls_id in np.unique(mask_arr):
                    if int(cls_id) != ignore_index:
                        pixel_counts[int(cls_id)] += int((mask_arr == cls_id).sum())
            else:
                self.missing_mask_count += 1
            self.sample_class_pixel_counts.append(pixel_counts)

        print(f"Loaded {len(self.records)} images from {images_dir}")
        if self.records and self.missing_mask_count == len(self.records):
            raise FileNotFoundError(
                f"No mask files were found in '{masks_dir}' for any of the "
                f"{len(self.records)} images from '{images_dir}'. "
                "Check whether your annotation folder is named 'masks' or "
                "'labels', and whether the mask filenames match the image stems."
            )
        if 0 < self.missing_mask_count < len(self.records):
            print(
                f"  Warning: {self.missing_mask_count}/{len(self.records)} mask files "
                f"are missing under {masks_dir}. Missing masks will be filled "
                "with background/ignore."
            )
        self._print_class_stats()

    def _class_name(self, cls_id: int) -> str:
        if 0 <= cls_id < len(self.class_names):
            return self.class_names[cls_id]
        return f"class_{cls_id}"

    def _print_class_stats(self) -> None:
        total: Counter = Counter()
        for counts in self.sample_class_pixel_counts:
            total.update(counts)
        if not total:
            return
        print("  Class pixel distribution (top 10):")
        for cls_id, count in sorted(total.items(), key=lambda x: -x[1])[:10]:
            print(f"    {self._class_name(cls_id):<20}: {count:,} px")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], str]:
        record = self.records[index]
        image = Image.open(str(record["image_path"])).convert("RGB")
        W, H  = image.size

        # Load mask
        mask_path = str(record["mask_path"])
        if self.yolo_polygons:
            mask = _rasterise_yolo_polygons(mask_path, W, H, self.ignore_index)
        elif os.path.exists(mask_path):
            mask = _load_mask_png(mask_path, W, H, self.ignore_index)
        else:
            # No mask file: treat entire image as ignore
            fill = int(self.ignore_index) if 0 <= self.ignore_index <= 255 else 0
            mask = Image.new("L", (W, H), color=fill)

        if self.is_train and self.augmenter is not None:
            img_tensor, msk_tensor = self.augmenter(image, mask)
        else:
            img_tensor = self._val_transform(image)
            mask       = mask.resize((self.image_size, self.image_size), Image.NEAREST)
            msk_tensor = torch.from_numpy(np.array(mask)).long()

        target = {"mask": msk_tensor}
        return img_tensor, target, str(record["image_id"])


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------

def seg_collate_fn(batch):
    images, targets, image_ids = [], [], []
    for image, target, image_id in batch:
        images.append(image)
        targets.append(target)
        image_ids.append(image_id)
    return torch.stack(images, dim=0), targets, image_ids


# ---------------------------------------------------------------------------
# Class-frequency balanced sampler
# ---------------------------------------------------------------------------

class ClassFrequencyBalancedSampler(torch.utils.data.Sampler):
    """Oversample images containing rare classes (by pixel count).

    The weight for each image is the inverse square-root of the pixel
    frequency of the rarest class it contains.  Images with no labelled
    pixels receive a small baseline weight so they are still occasionally
    sampled.
    """

    def __init__(
        self,
        dataset: SegmentationDataset,
        num_samples: int | None = None,
        rarity_power: float = 0.5,
        background_weight: float | None = None,
    ) -> None:
        self.num_samples = num_samples or len(dataset)

        pixel_counts: Counter = Counter()
        for counts in dataset.sample_class_pixel_counts:
            pixel_counts.update(counts)

        if not pixel_counts:
            self.weights = torch.ones(len(dataset.sample_class_pixel_counts))
            return

        raw_w = {
            cls: 1.0 / max(float(count), 1) ** rarity_power
            for cls, count in pixel_counts.items()
        }
        max_w = max(raw_w.values())
        cls_weight = {cls: w / max_w for cls, w in raw_w.items()}
        min_w = min(cls_weight.values())
        bg_w  = (background_weight if background_weight is not None
                 else max(min_w * 0.5, 0.01))

        sample_weights = []
        for counts in dataset.sample_class_pixel_counts:
            if not counts:
                sample_weights.append(bg_w)
                continue
            rarest = max(cls_weight.get(cls, min_w) for cls in counts)
            sample_weights.append(rarest)

        self.weights = torch.tensor(sample_weights, dtype=torch.float32)
        print(f"  ClassFrequencyBalancedSampler: {len(pixel_counts)} classes, "
              f"weight range [{self.weights.min():.3f}, {self.weights.max():.3f}]")

    def __iter__(self):
        return iter(torch.multinomial(self.weights, self.num_samples, replacement=True).tolist())

    def __len__(self) -> int:
        return self.num_samples


# ---------------------------------------------------------------------------
# DataLoader builders
# ---------------------------------------------------------------------------

def build_seg_train_loader(
    images_dir: str,
    masks_dir: str,
    batch_size: int = 8,
    image_size: int = 512,
    num_workers: int = 4,
    num_classes: int = 0,
    ignore_index: int = -1,
    class_names: list[str] | None = None,
    augmenter: SegmentationAugmenter | None = None,
    balanced: bool = True,
    yolo_polygons: bool = False,
) -> DataLoader:
    dataset = SegmentationDataset(
        images_dir=images_dir,
        masks_dir=masks_dir,
        image_size=image_size,
        num_classes=num_classes,
        ignore_index=ignore_index,
        class_names=class_names,
        is_train=True,
        augmenter=augmenter,
        yolo_polygons=yolo_polygons,
    )
    if len(dataset) == 0:
        raise ValueError(f"No training images found in '{images_dir}'.")

    sampler = ClassFrequencyBalancedSampler(dataset) if balanced else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        collate_fn=seg_collate_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
        drop_last=(len(dataset) > batch_size),
    )


def build_seg_val_loader(
    images_dir: str,
    masks_dir: str,
    batch_size: int = 8,
    image_size: int = 512,
    num_workers: int = 4,
    num_classes: int = 0,
    ignore_index: int = -1,
    class_names: list[str] | None = None,
    yolo_polygons: bool = False,
) -> DataLoader:
    dataset = SegmentationDataset(
        images_dir=images_dir,
        masks_dir=masks_dir,
        image_size=image_size,
        num_classes=num_classes,
        ignore_index=ignore_index,
        class_names=class_names,
        is_train=False,
        yolo_polygons=yolo_polygons,
    )
    if len(dataset) == 0:
        raise ValueError(f"No validation images found in '{images_dir}'.")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=seg_collate_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
