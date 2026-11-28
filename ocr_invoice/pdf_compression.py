"""Size-aware compression of scan images without rasterizing PDF pages."""

from io import BytesIO
import sys

from PIL import Image
from pypdf import PdfReader, PdfWriter


def compress_pdf_images(data: bytes, *, filename: str, max_bytes: int) -> bytes:
    """Recompress embedded images progressively, retaining the smallest PDF.

    Parameters
    ----------
    data : bytes
        PDF whose lossless compression was insufficient.
    filename : str
        Identifier used in diagnostics for unsupported images.
    max_bytes : int
        Desired maximum PDF size in bytes.

    Returns
    -------
    bytes
        Smallest candidate, even if the requested limit cannot be reached.
        Pages, text, forms, and metadata are retained. Transparent, inline,
        and monochrome images are left unchanged.
    """
    best = data
    warned = set()
    for max_dimension, quality in ((2400, 85), (2000, 75), (1600, 65)):
        writer = PdfWriter()
        writer.clone_document_from_reader(PdfReader(BytesIO(data)))
        seen = set()
        for page in writer.pages:
            for image_id in page.images.keys():
                try:
                    image = page.images[image_id]
                    ref = image.indirect_reference
                    if ref is None or ref.idnum in seen:
                        continue
                    seen.add(ref.idnum)
                    obj = ref.get_object()
                    if "/SMask" in obj or "/Mask" in obj or image.image.mode not in ("RGB", "L", "CMYK"):
                        continue
                    resized = image.image.convert("RGB")
                    resized.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
                    preview = BytesIO()
                    resized.save(preview, format="JPEG", quality=quality, optimize=True)
                    if len(preview.getvalue()) < len(obj._data):
                        image.replace(resized, quality=quality, optimize=True)
                except Exception as exc:
                    # One unsupported image must not prevent optimizing other pages.
                    key = str(image_id)
                    if key not in warned:
                        print(f"Unable to recompress image {key} in {filename}: {exc}", file=sys.stderr)
                        warned.add(key)
        output = BytesIO()
        writer.write(output)
        candidate = output.getvalue()
        if len(candidate) < len(best):
            best = candidate
        if len(best) <= max_bytes:
            break
    return best
