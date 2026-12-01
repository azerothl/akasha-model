"""Train the demo capture profile, then evaluate on generated held-out screens."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, TensorDataset

from akasha_model.captures import FORMAT, SECTIONS, CaptureModel, CaptureScorer, image_tensor
from akasha_model.model import select_device
from akasha_model.offline import measure_rss_mb
from akasha_model.primitives import ChoiceQuestion, NoulQuestion, OptionSpec

QUESTIONS = (
    ChoiceQuestion("active_section", "Which section is active?", tuple(map(OptionSpec, SECTIONS))),
    NoulQuestion("confirmation_dialog", "Is a confirmation dialog displayed?"),
)
LABELS = {
    "en": ("Overview", "Activity", "Settings"),
    "fr": ("Accueil", "Activite", "Options"),
}
THEMES = (
    ("#f0f3f6", "#ffffff", "#172438", "#3355aa"),
    ("#243146", "#303e55", "#f7f8fb", "#9dbeff"),
    ("#32292c", "#453434", "#fff5e0", "#ffcb75"),
)


def ui_image(section, confirmation, language, flavor, rng):
    width = rng.choice((480, 640, 800) if flavor < 2 else (520, 720, 880))
    height = width * rng.choice((5, 6, 7)) // 10
    dark = rng.randrange(2)
    colors = THEMES[2 if dark and flavor == 2 else dark]
    ground, panel, ink, accent = colors
    image = Image.new("RGB", (width, height), ground)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(15, width // 29))
    title = ImageFont.load_default(size=max(20, width // 23))
    labels = LABELS[language]
    top = int(height * rng.uniform(.04, .09))
    for index, label in enumerate(labels):
        x = int(width * (.06 + .29 * index))
        draw.rounded_rectangle((x, top, x + width // 4, top + height // 8),
                               radius=7, fill=accent if section == index else panel)
        draw.text((x + width // 45, top + height // 34), label,
                  font=font, fill=ground if section == index else ink)
    header = "Section active" if language == "fr" else "Active section"
    draw.text((width // 12, height // 4), f"{header}: {labels[section]}",
              font=title, fill=ink)
    if flavor == 2:
        boxes = ((.08, .42, .62, .83), (.66, .40, .9, .92))
    elif flavor == 1:
        boxes = ((.08, .39, .9, .58), (.08, .62, .9, .82))
    else:
        boxes = ((.08, .42, .46, .87), (.51, .42, .91, .87))
    for x1, y1, x2, y2 in boxes:
        draw.rectangle((int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height)),
                       fill=panel)
    if confirmation:
        image = Image.blend(image, Image.new("RGB", image.size, "#121721"), .44)
        draw = ImageDraw.Draw(image)
        x, y = int(width * rng.uniform(.18, .24)), int(height * rng.uniform(.43, .49))
        draw.rounded_rectangle((x, y, x + width * 3 // 5, y + height * 3 // 10),
                               radius=9, fill="#ffffff", outline="#177777", width=4)
        prompt = "Confirmer l action" if language == "fr" else "Confirm action"
        draw.text((x + width // 23, y + height // 14), prompt, fill="#172438", font=title)
    return image


def examples(count, *, held_out):
    rng = random.Random(29 if held_out else 7)
    for index in range(count):
        section = index % len(SECTIONS)
        dialog = index // len(SECTIONS) % 2
        language = ("en", "fr")[index // (2 * len(SECTIONS)) % 2]
        flavor = 2 if held_out else rng.randrange(2)
        yield ui_image(section, dialog, language, flavor, rng), section, dialog, language


def train(path, device):
    torch.manual_seed(7)
    rows = list(examples(360, held_out=False))
    data = TensorDataset(
        torch.stack([image_tensor(row[0]) for row in rows]),
        torch.tensor([row[1] for row in rows]), torch.tensor([row[2] for row in rows]),
    )
    model = CaptureModel().to(device)
    loader = DataLoader(data, batch_size=24, shuffle=True, generator=torch.Generator().manual_seed(7))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for _ in range(20):
        for images, sections, dialogs in loader:
            section_logits, dialog_logits = model(images.to(device))
            loss = (torch.nn.functional.cross_entropy(section_logits, sections.to(device)) +
                    torch.nn.functional.cross_entropy(dialog_logits, dialogs.to(device)))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    torch.save({"kind": FORMAT, "state_dict": model.cpu().state_dict()}, path)


def glyphs(image):
    values = np.asarray(image.convert("L"), dtype=np.float32)
    background = np.median(values)
    ink = np.abs(values - background)
    yy, xx = np.where(ink > max(18, ink.max() * .5))
    if not len(xx):
        return None
    bounds = ink[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
    normalized = (bounds * (255 / ink.max())).clip(0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(normalized).resize((160, 24), Image.Resampling.BILINEAR),
                      dtype=np.float32) / 255


@lru_cache(maxsize=48)
def template(text, size):
    image = Image.new("L", (size * (len(text) + 2), size * 2), 255)
    ImageDraw.Draw(image).text((5, 5), text, font=ImageFont.load_default(size=size), fill=0)
    return glyphs(image)


def decode_text(image, font_size, vocabulary):
    image_text = glyphs(image)
    if image_text is None:
        return None
    distances = {text: float(np.abs(image_text - template(text, font_size)).mean())
                 for text in vocabulary}
    best = min(distances, key=distances.__getitem__)
    return best if distances[best] < .22 else None


def ocr_text_baseline(path):
    """Closed-vocabulary template OCR followed by rules on the decoded text."""
    captions = {f"{header}: {label}": section
                for lang, header in (("en", "Active section"), ("fr", "Section active"))
                for label, section in zip(LABELS[lang], SECTIONS, strict=True)}
    with Image.open(path) as image:
        w, h = image.size
        font_size = max(20, w // 23)
        caption = image.crop((w // 12, h // 4, w * 9 // 10, h // 4 + font_size + 4))
        section = captions.get(decode_text(caption, font_size, captions))
        # Candidate modal panels are bright regions. The OCR text must match.
        pixels = np.asarray(image.convert("L"))
        bottom = pixels[int(.42 * h):int(.79 * h)]
        rows = np.flatnonzero((bottom > 248).sum(1) > w * .56)
        dialog = False
        if len(rows):
            top = int(.42 * h) + int(rows[0])
            rect = image.crop((w // 5, top + h // 19, w * 3 // 4, top + h // 9 + font_size))
            dialog = decode_text(rect, font_size, ("Confirm action", "Confirmer l action")) is not None
    return section, dialog


def summarize(results):
    return {
        "screens": len(results),
        "choice_accuracy": statistics.mean(row[0] for row in results),
        "noul_accuracy": statistics.mean(row[1] for row in results),
        "p95_ms": float(np.percentile([row[2] for row in results], 95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    checkpoint = args.out / "capture.pt"
    train(checkpoint, select_device(args.device))
    scorer = CaptureScorer(checkpoint, device=args.device)
    rows, results, blank_results = [], [], []
    for index, (image, section, dialog, language) in enumerate(examples(72, held_out=True)):
        file = args.out / f"capture-{index:03d}.png"
        image.save(file)
        rows.append({"path": str(file.resolve()), "lang": language,
                     "section": SECTIONS[section], "dialog": bool(dialog)})
    scorer.predict(rows[0]["path"], QUESTIONS)
    report = {"device": args.device, "peak_rss_after_training_mib": measure_rss_mb()}
    if scorer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(scorer.device)
    blank = args.out / "blank.png"
    Image.new("RGB", (480, 320), "#888888").save(blank)
    for row in rows:
        for path, target in ((row["path"], results), (blank, blank_results)):
            started = perf_counter()
            answer = scorer.predict(path, QUESTIONS)
            target.append((answer["active_section"]["value"] == row["section"],
                           answer["confirmation_dialog"]["value"] == row["dialog"],
                           (perf_counter() - started) * 1000))
    report["model"] = summarize(results)
    report["blank"] = summarize(blank_results)
    report["peak_rss_with_inference_mib"] = measure_rss_mb()
    if scorer.device.type == "cuda":
        report["inference_cuda_peak_bytes"] = torch.cuda.max_memory_allocated(scorer.device)
    ocr_text_baseline(rows[0]["path"])
    scores = []
    for row in rows:
        started = perf_counter()
        section, dialog = ocr_text_baseline(row["path"])
        scores.append((section == row["section"], dialog == row["dialog"],
                       (perf_counter() - started) * 1000))
    report["template_ocr_text"] = summarize(scores)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
