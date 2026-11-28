from __future__ import annotations

import os
from urllib.parse import urlencode, urljoin
from io import BytesIO
from typing import Dict, Optional, Tuple

try:
    from spire.pdf import (
        PdfDocument,
        PdfFont,
        PdfImage,
        PdfSolidBrush,
        PdfTextBoxField,
    )
    from spire.pdf.common import (
        PdfFontStyle,
        PdfFontFamily,
        PdfRGBColor,
        RectangleF,
    )
    _SPIRE_AVAILABLE = True
except (ImportError, OSError):  # pragma: no cover - optional dependency at runtime
    PdfDocument = None  # type: ignore[assignment]
    PdfFont = None  # type: ignore[assignment]
    PdfSolidBrush = None  # type: ignore[assignment]
    PdfImage = None  # type: ignore[assignment]
    PdfTextBoxField = None  # type: ignore[assignment]
    PdfFontStyle = None  # type: ignore[assignment]
    PdfFontFamily = None  # type: ignore[assignment]
    PdfRGBColor = None  # type: ignore[assignment]
    RectangleF = None  # type: ignore[assignment]
    _SPIRE_AVAILABLE = False

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    _REPORTLAB_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency at runtime
    colors = None  # type: ignore[assignment]
    A4 = None  # type: ignore[assignment]
    ImageReader = None  # type: ignore[assignment]
    canvas = None  # type: ignore[assignment]
    _REPORTLAB_AVAILABLE = False

try:
    from pypdf import PdfReader, PdfWriter
    from pypdf.annotations import Link
    from pypdf.generic import (
        ArrayObject,
        DecodedStreamObject,
        DictionaryObject,
        FloatObject,
        NameObject,
        NumberObject,
        TextStringObject,
    )
except ImportError:  # pragma: no cover - optional dependency at runtime
    PdfReader = None  # type: ignore[assignment]
    PdfWriter = None  # type: ignore[assignment]
    Link = None  # type: ignore[assignment]
    ArrayObject = None  # type: ignore[assignment]
    DecodedStreamObject = None  # type: ignore[assignment]
    DictionaryObject = None  # type: ignore[assignment]
    FloatObject = None  # type: ignore[assignment]
    NameObject = None  # type: ignore[assignment]
    NumberObject = None  # type: ignore[assignment]
    TextStringObject = None  # type: ignore[assignment]


ButtonRect = Tuple[float, float, float, float]

LABEL_FONT_SIZE = 11
TEXTBOX_HEIGHT = 20
TEXTBOX_WIDTH = 280
LABEL_WIDTH = 200
ROW_SPACING = 8
PAGE_MARGIN_LEFT = 40
SPIRE_PAGE_MARGIN_TOP = 40
REPORTLAB_TOP_MARGIN = 60
QR_SIZE = 200
MIN_BOTTOM_MARGIN = 60
QR_CAPTION_TEXT = "Scan to pay"

def create_editable_invoice_pdf(
    table_data: Dict[str, object],
    qr_png_bytes: Optional[bytes],
    warning: Optional[str] = None,
    form_submit_url: Optional[str] = None,
    form_redirect_url: Optional[str] = None,
    form_token: Optional[str] = None,
) -> bytes:
    submit_url, redirect_url = _resolve_form_urls(form_submit_url, form_redirect_url)
    button_rect: Optional[ButtonRect] = None
    if _SPIRE_AVAILABLE:
        pdf_bytes, button_rect = _create_pdf_with_spire(
            table_data, qr_png_bytes, warning, form_token
        )
    elif _REPORTLAB_AVAILABLE:
        pdf_bytes, button_rect = _create_pdf_with_reportlab(
            table_data, qr_png_bytes, warning, form_token
        )
    else:
        raise RuntimeError(
            "spire.pdf is required to generate editable PDFs. "
            "Install spire.pdf or reportlab to enable PDF generation."
        )
    if submit_url or redirect_url:
        return _append_submit_button(
            pdf_bytes,
            submit_url,
            redirect_url,
            button_rect,
            form_token,
        )
    return pdf_bytes


def _resolve_form_urls(
    explicit_submit: Optional[str],
    explicit_redirect: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    submit = explicit_submit or os.environ.get("PDF_FORM_SUBMIT_URL")
    redirect = explicit_redirect or os.environ.get("PDF_FORM_REDIRECT_URL")
    base = os.getenv("PDF_FORM_URL")
    if base:
        if not submit:
            submit = urljoin(base.rstrip("/" ) + "/", "submit")
        if not redirect:
            redirect = urljoin(base.rstrip("/" ) + "/", "redirect")
    return submit, redirect


def _create_pdf_with_spire(
    table_data: Dict[str, object],
    qr_png_bytes: Optional[bytes],
    warning: Optional[str],
    form_token: Optional[str],
) -> Tuple[bytes, Optional[ButtonRect]]:
    dependencies = (
        PdfDocument,
        PdfFont,
        PdfFontFamily,
        PdfSolidBrush,
        PdfTextBoxField,
        PdfImage,
        RectangleF,
    )
    if any(component is None for component in dependencies):
        raise RuntimeError("spire.pdf import failed; cannot generate PDF.")

    document = PdfDocument()
    page = document.pages.add()
    page_size = page.getActualSize()
    page_width = getattr(page_size, "width", None)
    page_height = getattr(page_size, "height", None)
    if page_width is None and hasattr(page_size, "getWidth"):
        page_width = page_size.getWidth()
    if page_height is None and hasattr(page_size, "getHeight"):
        page_height = page_size.getHeight()
    if page_width is None:
        page_width = QR_SIZE + (2 * PAGE_MARGIN_LEFT)
    if page_height is None:
        page_height = QR_SIZE + (2 * PAGE_MARGIN_LEFT)

    label_font = PdfFont(PdfFontFamily.Helvetica, LABEL_FONT_SIZE, PdfFontStyle.Regular)
    warning_font = PdfFont(PdfFontFamily.Helvetica, LABEL_FONT_SIZE, PdfFontStyle.Bold)
    brush = PdfSolidBrush(PdfRGBColor(0, 0, 0))
    warning_brush = PdfSolidBrush(PdfRGBColor(180, 0, 0))

    margin_left = PAGE_MARGIN_LEFT
    row_top = SPIRE_PAGE_MARGIN_TOP
    row_height = TEXTBOX_HEIGHT + ROW_SPACING

    for index, (field_name, field_value) in enumerate(table_data.items()):
        label_text = f"{field_name}:"
        label_baseline = row_top + LABEL_FONT_SIZE
        page.canvas.drawString(label_text, label_font, brush, margin_left, label_baseline)

        textbox = PdfTextBoxField(page, f"field_{index}")
        textbox.bounds = RectangleF(
            margin_left + LABEL_WIDTH,
            row_top,
            TEXTBOX_WIDTH,
            TEXTBOX_HEIGHT,
        )
        textbox.text = "" if field_value is None else str(field_value)
        textbox.font = label_font
        document.form.fields.add(textbox)

        row_top += row_height

    if warning:
        warning_baseline = row_top + LABEL_FONT_SIZE
        page.canvas.drawString(warning, warning_font, warning_brush, margin_left, warning_baseline)
        row_top += LABEL_FONT_SIZE + ROW_SPACING

    if form_token:
        token_field = PdfTextBoxField(page, "regenerate_token")
        token_field.bounds = RectangleF(-500, -500, 1, 1)
        token_field.text = form_token
        token_field.font = label_font
        document.form.fields.add(token_field)

    button_rect: Optional[ButtonRect] = None
    if qr_png_bytes:
        image_stream = BytesIO(qr_png_bytes)
        image = PdfImage.fromStream(image_stream)
        qr_x = (page_width - QR_SIZE) / 2
        page.canvas.drawImage(
            image,
            RectangleF(qr_x, row_top, QR_SIZE, QR_SIZE),
        )
        caption_y = row_top + QR_SIZE + LABEL_FONT_SIZE + 2
        page.canvas.drawString(
            QR_CAPTION_TEXT,
            label_font,
            brush,
            qr_x,
            caption_y,
        )
        qr_bottom = max(page_height - (row_top + QR_SIZE), 0)
        qr_center_y = qr_bottom + (QR_SIZE / 2)
        button_width = 150.0
        button_height = 28.0
        button_x1 = min(qr_x + QR_SIZE + 12.0, page_width - button_width - 12.0)
        button_y1 = max(qr_center_y - (button_height / 2), 24.0)
        button_rect = (
            button_x1,
            button_y1,
            button_x1 + button_width,
            button_y1 + button_height,
        )
        text_baseline = button_y1 + (button_height / 2) - (LABEL_FONT_SIZE / 2)
        page.canvas.drawString(
            "Regenerate GiroCode",
            label_font,
            brush,
            button_x1 + 6,
            max(text_baseline, button_y1 + 2),
        )
        row_top += QR_SIZE + ROW_SPACING

    buffer = BytesIO()
    document.saveToStream(buffer)
    document.close()
    return buffer.getvalue(), button_rect


def _create_pdf_with_reportlab(
    table_data: Dict[str, object],
    qr_png_bytes: Optional[bytes],
    warning: Optional[str],
    form_token: Optional[str],
) -> Tuple[bytes, Optional[ButtonRect]]:
    if not _REPORTLAB_AVAILABLE or canvas is None or colors is None or A4 is None:
        raise RuntimeError("reportlab import failed; cannot generate PDF.")

    buffer = BytesIO()
    pdf_canvas = canvas.Canvas(buffer, pagesize=A4)
    page_width, page_height = A4

    margin_left = PAGE_MARGIN_LEFT
    row_top = page_height - REPORTLAB_TOP_MARGIN
    pdf_canvas.setFont("Helvetica", LABEL_FONT_SIZE)
    form = pdf_canvas.acroForm

    for index, (field_name, field_value) in enumerate(table_data.items()):
        if row_top - TEXTBOX_HEIGHT < 60:
            pdf_canvas.showPage()
            pdf_canvas.setFont("Helvetica", LABEL_FONT_SIZE)
            row_top = page_height - REPORTLAB_TOP_MARGIN
        label_text = f"{field_name}:"
        pdf_canvas.setFillColor(colors.black)
        pdf_canvas.drawString(margin_left, row_top - LABEL_FONT_SIZE, label_text)

        form.textfield(
            name=f"field_{index}",
            tooltip=field_name,
            x=margin_left + LABEL_WIDTH,
            y=row_top - TEXTBOX_HEIGHT,
            width=TEXTBOX_WIDTH,
            height=TEXTBOX_HEIGHT,
            value="" if field_value is None else str(field_value),
            textColor=colors.black,
            borderColor=colors.HexColor("#555555"),
            fillColor=colors.white,
            borderWidth=1,
            fontName="Helvetica",
            fontSize=LABEL_FONT_SIZE,
        )
        row_top -= (TEXTBOX_HEIGHT + ROW_SPACING)

    if form_token:
        form.textfield(
            name="regenerate_token",
            tooltip="regenerate_token",
            x=-100,
            y=-100,
            width=1,
            height=1,
            value=form_token,
            textColor=colors.white,
            borderWidth=0,
            fontName="Helvetica",
            fontSize=LABEL_FONT_SIZE,
        )

    if warning:
        if row_top - LABEL_FONT_SIZE < 60:
            pdf_canvas.showPage()
            pdf_canvas.setFont("Helvetica", LABEL_FONT_SIZE)
            row_top = page_height - REPORTLAB_TOP_MARGIN
        pdf_canvas.setFillColor(colors.red)
        pdf_canvas.drawString(margin_left, row_top - LABEL_FONT_SIZE, warning)
        row_top -= (LABEL_FONT_SIZE + ROW_SPACING)

    button_rect: Optional[ButtonRect] = None
    if qr_png_bytes:
        if row_top - QR_SIZE < MIN_BOTTOM_MARGIN:
            pdf_canvas.showPage()
            pdf_canvas.setFont("Helvetica", LABEL_FONT_SIZE)
            row_top = page_height - REPORTLAB_TOP_MARGIN
        qr_stream = BytesIO(qr_png_bytes)
        qr_image = ImageReader(qr_stream)
        qr_x = (page_width - QR_SIZE) / 2
        qr_bottom = row_top - QR_SIZE
        pdf_canvas.drawImage(
            qr_image,
            qr_x,
            qr_bottom,
            width=QR_SIZE,
            height=QR_SIZE,
            preserveAspectRatio=True,
            mask="auto",
        )
        pdf_canvas.setFillColor(colors.black)
        pdf_canvas.drawCentredString(
            qr_x + (QR_SIZE / 2),
            qr_bottom - LABEL_FONT_SIZE - 4,
            QR_CAPTION_TEXT,
        )
        qr_center_y = qr_bottom + (QR_SIZE / 2)
        button_width = 150.0
        button_height = 28.0
        button_x1 = min(qr_x + QR_SIZE + 12.0, page_width - button_width - 12.0)
        button_y1 = max(qr_center_y - (button_height / 2), 24.0)
        button_rect = (
            button_x1,
            button_y1,
            button_x1 + button_width,
            button_y1 + button_height,
        )
        text_baseline = button_y1 + (button_height / 2) - (LABEL_FONT_SIZE / 2)
        pdf_canvas.setFillColor(colors.black)
        pdf_canvas.drawString(
            button_x1 + 6,
            max(text_baseline, button_y1 + 2),
            "Regenerate GiroCode",
        )
        row_top -= (QR_SIZE + ROW_SPACING)

    pdf_canvas.save()
    return buffer.getvalue(), button_rect


def _append_submit_button(
    pdf_bytes: bytes,
    submit_url: Optional[str],
    redirect_url: Optional[str],
    button_rect: Optional[ButtonRect],
    form_token: Optional[str],
) -> bytes:
    if (not submit_url and not redirect_url) or PdfReader is None or PdfWriter is None:
        return pdf_bytes
    submit_target = _append_token_to_url(submit_url, form_token)
    redirect_target = _append_token_to_url(redirect_url, form_token)
    if not submit_target and not redirect_target:
        return pdf_bytes

    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        if not reader.pages:
            return pdf_bytes
        writer = PdfWriter()
        for original_page in reader.pages:
            writer.add_page(original_page)
        page = writer.pages[0]
        rect = _resolve_button_rect(page, button_rect)
        if submit_target:
            _add_submit_widget(writer, page, rect, submit_target, redirect_target)
        elif redirect_target:
            _add_redirect_link(writer, page, rect, redirect_target)
        else:
            return pdf_bytes
        output = BytesIO()
        writer.write(output)
        return output.getvalue()
    except Exception:
        return pdf_bytes


def _resolve_button_rect(page, button_rect: Optional[ButtonRect]) -> ButtonRect:
    lower_x = float(page.mediabox.lower_left[0])
    lower_y = float(page.mediabox.lower_left[1])
    upper_x = float(page.mediabox.upper_right[0])
    upper_y = float(page.mediabox.upper_right[1])
    if button_rect:
        x1, y1, x2, y2 = button_rect
    else:
        width = 160.0
        height = 26.0
        margin = 36.0
        x1 = lower_x + margin
        y1 = lower_y + margin
        x2 = x1 + width
        y2 = y1 + height
    x1 = max(lower_x, min(x1, upper_x))
    y1 = max(lower_y, min(y1, upper_y))
    x2 = max(lower_x, min(x2, upper_x))
    y2 = max(lower_y, min(y2, upper_y))
    if x2 <= x1:
        x2 = min(x1 + 150.0, upper_x - 12.0)
    if y2 <= y1:
        y2 = min(y1 + 28.0, upper_y - 12.0)
    if x2 <= x1:
        x2 = x1 + 10.0
    if y2 <= y1:
        y2 = y1 + 10.0
    return (x1, y1, x2, y2)


def _add_submit_widget(writer, page, rect: ButtonRect, submit_target: str, redirect_target: Optional[str]) -> None:
    deps = (ArrayObject, DictionaryObject, FloatObject, NameObject, NumberObject, TextStringObject)
    if any(component is None for component in deps):  # pragma: no cover
        return
    x1, y1, x2, y2 = rect
    width = max(x2 - x1, 10.0)
    height = max(y2 - y1, 10.0)
    button = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Annot"),
            NameObject("/Subtype"): NameObject("/Widget"),
            NameObject("/FT"): NameObject("/Btn"),
            NameObject("/T"): TextStringObject("Regenerate GiroCode"),
            NameObject("/Rect"): ArrayObject(
                [FloatObject(x1), FloatObject(y1), FloatObject(x2), FloatObject(y2)]
            ),
            NameObject("/MK"): DictionaryObject({NameObject("/CA"): TextStringObject("Regenerate GiroCode")}),
            NameObject("/DA"): TextStringObject("/Helv 12 Tf 0 g"),
            NameObject("/Ff"): NumberObject(65536),
            NameObject("/BS"): DictionaryObject({NameObject("/W"): NumberObject(1)}),
            NameObject("/H"): NameObject("/P"),
        }
    )
    file_spec = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Filespec"),
            NameObject("/FS"): NameObject("/URL"),
            NameObject("/F"): TextStringObject(submit_target),
        }
    )
    action = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Action"),
            NameObject("/S"): NameObject("/SubmitForm"),
            NameObject("/F"): file_spec,
            NameObject("/Flags"): NumberObject(4),
        }
    )
    if redirect_target:
        action[NameObject("/Next")] = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Action"),
                NameObject("/S"): NameObject("/URI"),
                NameObject("/URI"): TextStringObject(redirect_target),
            }
        )
    button[NameObject("/A")] = action
    if hasattr(page, "indirect_reference") and page.indirect_reference is not None:
        button[NameObject("/P")] = page.indirect_reference

    appearance_stream = _build_button_appearance(width, height)
    if appearance_stream is not None:
        appearance_ref = writer._add_object(appearance_stream)
        normal_state = DictionaryObject({NameObject("/Normal"): appearance_ref})
        button[NameObject("/AP")] = DictionaryObject({NameObject("/N"): normal_state})
        button[NameObject("/AS")] = NameObject("/Normal")

    button_ref = writer._add_object(button)
    annots = page.get(NameObject("/Annots"))
    if annots is None:
        page[NameObject("/Annots")] = ArrayObject([button_ref])
    else:
        annots_obj = annots.get_object() if hasattr(annots, "get_object") else annots
        annots_obj.append(button_ref)

    acro_form = writer._root_object.get(NameObject("/AcroForm"))
    if acro_form is None:
        acro_form = writer._add_object(DictionaryObject({NameObject("/Fields"): ArrayObject()}))
        writer._root_object[NameObject("/AcroForm")] = acro_form
    acro_form_obj = acro_form.get_object() if hasattr(acro_form, "get_object") else acro_form
    fields = acro_form_obj.get(NameObject("/Fields"))
    if fields is None:
        fields = ArrayObject()
        acro_form_obj[NameObject("/Fields")] = fields
    fields.append(button_ref)
    if NameObject("/DA") not in acro_form_obj:
        acro_form_obj[NameObject("/DA")] = TextStringObject("/Helv 12 Tf 0 g")
    resources = acro_form_obj.get(NameObject("/DR"))
    if resources is None:
        resources = DictionaryObject()
        acro_form_obj[NameObject("/DR")] = resources
    else:
        resources = resources.get_object() if hasattr(resources, "get_object") else resources
    fonts = resources.get(NameObject("/Font"))
    if fonts is None:
        fonts = DictionaryObject()
        resources[NameObject("/Font")] = fonts
    if NameObject("/Helv") not in fonts:
        fonts[NameObject("/Helv")] = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )


def _add_redirect_link(writer, page, rect: ButtonRect, redirect_target: str) -> None:
    deps = (ArrayObject, DictionaryObject, FloatObject, NameObject, NumberObject, TextStringObject)
    if any(component is None for component in deps):  # pragma: no cover
        return
    x1, y1, x2, y2 = rect
    link = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Annot"),
            NameObject("/Subtype"): NameObject("/Link"),
            NameObject("/Rect"): ArrayObject(
                [FloatObject(x1), FloatObject(y1), FloatObject(x2), FloatObject(y2)]
            ),
            NameObject("/Border"): ArrayObject([NumberObject(0), NumberObject(0), NumberObject(0)]),
            NameObject("/A"): DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Action"),
                    NameObject("/S"): NameObject("/URI"),
                    NameObject("/URI"): TextStringObject(redirect_target),
                }
            ),
        }
    )
    if hasattr(page, "indirect_reference") and page.indirect_reference is not None:
        link[NameObject("/P")] = page.indirect_reference

    link_ref = writer._add_object(link)
    annots = page.get(NameObject("/Annots"))
    if annots is None:
        page[NameObject("/Annots")] = ArrayObject([link_ref])
    else:
        annots_obj = annots.get_object() if hasattr(annots, "get_object") else annots
        annots_obj.append(link_ref)


def _build_button_appearance(width: float, height: float) -> Optional[DecodedStreamObject]:
    if DecodedStreamObject is None or ArrayObject is None or DictionaryObject is None:
        return None
    stream = DecodedStreamObject()
    caption = "Regenerate GiroCode"
    caption_width = min(max(len(caption) * 6, 40), width - 8)
    caption_x = max((width - caption_width) / 2, 4)
    caption_y = max((height - 12) / 2, 3)
    commands = f"""
q
0.9 0.9 0.9 rg
0 0 {width:.2f} {height:.2f} re f
0 0 0 RG
0 0 0 rg
0 0 {width:.2f} {height:.2f} re S
BT
/Helv 12 Tf
{caption_x:.2f} {caption_y:.2f} Td
({caption}) Tj
ET
Q
""".strip()
    command_bytes = commands.encode("utf-8")
    stream.set_data(command_bytes)
    stream[NameObject("/Length")] = NumberObject(len(command_bytes))
    stream[NameObject("/Type")] = NameObject("/XObject")
    stream[NameObject("/Subtype")] = NameObject("/Form")
    stream[NameObject("/BBox")] = ArrayObject(
        [FloatObject(0), FloatObject(0), FloatObject(width), FloatObject(height)]
    )
    stream[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {
                    NameObject("/Helv"): DictionaryObject(
                        {
                            NameObject("/Type"): NameObject("/Font"),
                            NameObject("/Subtype"): NameObject("/Type1"),
                            NameObject("/BaseFont"): NameObject("/Helvetica"),
                        }
                    )
                }
            )
        }
    )
    stream[NameObject("/Matrix")] = ArrayObject(
        [FloatObject(1), FloatObject(0), FloatObject(0), FloatObject(1), FloatObject(0), FloatObject(0)]
    )
    return stream


def _append_token_to_url(url: Optional[str], token: Optional[str]) -> Optional[str]:
    if not url:
        return None
    if not token:
        return url
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}{urlencode({'token': token})}"


def embed_ocr_metadata(
    pdf_bytes: bytes,
    ocr_markdown: str,
    extra_metadata: Optional[Dict[str, object]] = None,
) -> bytes:
    if (not ocr_markdown and not extra_metadata) or PdfReader is None or PdfWriter is None:
        return pdf_bytes

    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        writer = PdfWriter()
        for page in reader.pages:
            writer.add_page(page)

        current_meta = {}
        if reader.metadata:
            current_meta = {k: str(v) for k, v in reader.metadata.items()}
        if ocr_markdown:
            current_meta["/OCRMarkdown"] = ocr_markdown
        if extra_metadata:
            for key, value in extra_metadata.items():
                if value is None:
                    continue
                meta_key = key if key.startswith("/") else f"/{key}"
                current_meta[meta_key] = str(value)
        writer.add_metadata(current_meta)
        buf = BytesIO()
        writer.write(buf)
        return buf.getvalue()
    except Exception:
        return pdf_bytes
